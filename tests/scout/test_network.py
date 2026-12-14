"""Transport bounds and public destination invariants with injected sockets."""

import gzip
import io
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from email.utils import format_datetime
from threading import Event, Lock

import pytest

from chaos_observatory.scout.config import Config
from chaos_observatory.scout.deduplication import canonical_url
from chaos_observatory.scout.fetcher import (
    Fetcher,
    _read_body,
    pinned_request,
    public_addresses,
)
from chaos_observatory.scout.models import Response, ScoutError


def resolver(host, port, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def fetcher(config, clock, transport, **kwargs):
    return Fetcher(
        config,
        allow_live=True,
        approved_domains={"public.example", "other.example"},
        resolver=resolver,
        transport=transport,
        clock=clock.monotonic,
        pause=clock.pause,
        now=clock.now,
        **kwargs,
    )


def test_no_live_access_without_opt_in(config):
    with pytest.raises(ScoutError, match="live_access_requires_allow_live"):
        Fetcher(config).fetch("https://public.example/feed")


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/feed",
        "ftp://public.example/f",
        "http://localhost/f",
        "http://a.localhost/",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/",
        "http://192.0.2.1/",
        "http://192.0.0.8/",
        "http://192.88.99.1/",
        "http://[2002:7f00:1::]/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://224.0.0.1/",
        "http://0.0.0.0/",
        "https://user:secret@public.example/",
        "https://public.example:0/",
        "https://public.example/\nsecret",
    ],
)
def test_unsafe_urls_rejected_without_dns(url):
    with pytest.raises(ScoutError, match="invalid_public_url"):
        canonical_url(url)


@pytest.mark.parametrize(
    "addresses",
    [
        ["10.0.0.1"],
        ["93.184.216.34", "127.0.0.1"],
        ["169.254.169.254"],
        ["100.64.0.1"],
        ["192.0.0.8"],
        ["192.88.99.1"],
    ],
)
def test_every_dns_answer_must_be_public(addresses):
    def unsafe(host, port, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in addresses
        ]

    with pytest.raises(ScoutError, match="unsafe_destination"):
        public_addresses("https://public.example/", unsafe)


def test_redirects_revalidate_destinations(config, clock):
    calls = []

    def transport(url, headers, addresses, cfg):
        calls.append(url)
        return Response(
            url, 302, {"location": "http://127.0.0.1/private?secret=value"}, b""
        )

    with pytest.raises(ScoutError) as error:
        fetcher(config, clock, transport).fetch("https://public.example/feed")
    assert len(calls) == 1
    assert "secret" not in str(error.value)


def test_redirect_hostname_dns_is_checked(config, clock):
    def resolving(host, port, **kwargs):
        address = "127.0.0.1" if host == "other.example" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    calls = []

    def transport(url, headers, addresses, cfg):
        calls.append(url)
        return Response(url, 302, {"location": "https://other.example/feed"}, b"")

    worker = fetcher(config, clock, transport)
    worker.resolver = resolving
    with pytest.raises(ScoutError, match="unsafe_destination"):
        worker.fetch("https://public.example/feed")
    assert len(calls) == 1


def test_redirect_and_request_limits(config, clock):
    worker = fetcher(
        config,
        clock,
        lambda url, *args: Response(url, 302, {"location": "/again"}, b""),
    )
    with pytest.raises(ScoutError, match="redirect_limit"):
        worker.fetch("https://public.example/feed")
    assert worker.requests == config["max_redirects"] + 1
    small = Config({"max_requests_per_campaign": 1}, workspace=config.workspace)
    worker = fetcher(small, clock, lambda url, *args: Response(url, 200, {}, b"ok"))
    worker.fetch("https://public.example/one")
    with pytest.raises(ScoutError, match="request_budget_exhausted"):
        worker.fetch("https://public.example/two")
    assert worker.requests == 1


def test_timeout_retry_backoff_is_bounded(config, clock):
    def timeout(*args):
        raise TimeoutError("sensitive network endpoint")

    worker = fetcher(config, clock, timeout)
    with pytest.raises(ScoutError, match="retrieval_failure") as error:
        worker.fetch("https://public.example/feed")
    assert worker.requests == 3
    assert clock.seconds >= 6
    assert "sensitive" not in str(error.value)


def test_authentication_failures_are_not_retried(config, clock):
    worker = fetcher(
        config, clock, lambda url, *args: Response(url, 403, {}, b"denied")
    )
    assert worker.fetch("https://public.example/feed").status == 403
    assert worker.requests == 1


@pytest.mark.parametrize("retry_after", ["3600", "date", "invalid"])
def test_429_blocks_host_without_retry_or_shortening_delay(config, clock, retry_after):
    value = (
        format_datetime(clock.now() + timedelta(hours=1))
        if retry_after == "date"
        else retry_after
    )
    worker = fetcher(
        config,
        clock,
        lambda url, *args: Response(url, 429, {"retry-after": value}, b""),
    )
    assert worker.fetch("https://public.example/feed").status == 429
    with pytest.raises(ScoutError, match="host_rate_limited"):
        worker.fetch("https://public.example/other")
    assert worker.requests == 1
    assert clock.seconds == 0


def test_503_retry_after_is_respected_without_early_retry(config, clock):
    worker = fetcher(
        config,
        clock,
        lambda url, *args: Response(url, 503, {"retry-after": "3600"}, b""),
    )
    assert worker.fetch("https://public.example/feed").status == 503
    with pytest.raises(ScoutError, match="host_rate_limited"):
        worker.fetch("https://public.example/other")
    assert worker.requests == 1 and clock.seconds == 0


def test_host_cooldown_and_conditional_headers(config, clock):
    config = Config({"per_host_cooldown_seconds": 2}, workspace=config.workspace)
    calls = []

    def transport(url, headers, addresses, cfg):
        calls.append((clock.seconds, headers))
        return Response(url, 304, {}, b"")

    worker = fetcher(config, clock, transport)
    worker.fetch(
        "https://public.example/a",
        headers={
            "If-None-Match": "abc",
            "If-Modified-Since": "date",
            "Authorization": "never forward",
        },
    )
    worker.fetch("https://public.example/b")
    assert calls[1][0] - calls[0][0] >= 2
    assert calls[0][1]["If-None-Match"] == "abc"
    assert calls[0][1]["If-Modified-Since"] == "date"
    assert "Authorization" not in calls[0][1]


def test_budget_is_atomic_with_multiple_workers(config, clock):
    config = Config(
        {"max_requests_per_campaign": 3, "per_host_cooldown_seconds": 0},
        workspace=config.workspace,
    )
    worker = fetcher(config, clock, lambda url, *args: Response(url, 200, {}, b""))

    def run(index):
        try:
            worker.fetch(f"https://public.example/{index}")
            return True
        except ScoutError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(run, range(20))) == 3
    assert worker.requests == 3


@pytest.mark.parametrize("same_host,expected_peak", [(False, 4), (True, 1)])
def test_global_and_per_host_concurrency(config, clock, same_host, expected_peak):
    active = peak = 0
    entered, release = Event(), Event()
    lock = Lock()

    def transport(url, *args):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == expected_peak:
                entered.set()
        assert release.wait(5)
        with lock:
            active -= 1
        return Response(url, 200, {}, b"")

    worker = fetcher(config, clock, transport)
    worker.approved.update(f"h{n}.example" for n in range(8))
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                worker.fetch,
                f"https://{'public.example' if same_host else f'h{n}.example'}/feed",
            )
            for n in range(8)
        ]
        try:
            assert entered.wait(5)
        finally:
            release.set()
        assert all(future.result().status == 200 for future in futures)
    assert peak == expected_peak


def test_robots_disallow_and_crawl_delay(config, clock):
    calls = []

    def transport(url, headers, addresses, cfg):
        calls.append((url, clock.seconds))
        body = (
            b"User-agent: *\nDisallow: /private\nCrawl-delay: 5\n"
            if url.endswith("robots.txt")
            else b"page"
        )
        return Response(url, 200, {}, body)

    worker = fetcher(config, clock, transport)
    with pytest.raises(ScoutError, match="robots_disallowed"):
        worker.fetch("https://public.example/private", purpose="page")
    worker.fetch("https://public.example/public", purpose="page")
    assert len(calls) == 2
    assert calls[1][1] - calls[0][1] >= 5


@pytest.mark.parametrize("status,allowed", [(404, True), (403, False), (503, False)])
def test_robots_http_failure_policy(config, clock, status, allowed):
    worker = fetcher(config, clock, lambda url, *args: Response(url, status, {}, b""))
    assert worker.robots_allowed("https://public.example/page") is allowed


class HTTPBody:
    def __init__(self, body, **headers):
        self.stream = io.BytesIO(body)
        self.headers = headers

    def read(self, size):
        return self.stream.read(size)

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


@pytest.mark.parametrize(
    "body,headers,code",
    [
        (b"x" * 101, {}, "decompressed_response_limit"),
        (b"", {"Content-Length": "1000"}, "compressed_response_limit"),
        (
            gzip.compress(b"x" * 10000),
            {"Content-Encoding": "gzip"},
            "decompressed_response_limit",
        ),
        (b"invalid", {"Content-Encoding": "gzip"}, "invalid_compressed_response"),
        (b"", {"Content-Encoding": "br"}, "unsupported_content_encoding"),
        (b"", {"Content-Length": "bad"}, "invalid_content_length"),
    ],
)
def test_compressed_and_decompressed_size_limits(config, body, headers, code):
    config = Config(
        {"max_response_bytes": 100, "max_compressed_bytes": 200},
        workspace=config.workspace,
    )
    with pytest.raises(ScoutError, match=code):
        _read_body(HTTPBody(body, **headers), config)


def test_valid_gzip_roundtrip(config):
    assert (
        _read_body(
            HTTPBody(gzip.compress(b"readable"), **{"Content-Encoding": "gzip"}), config
        )
        == b"readable"
    )


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_actual_socket_is_pinned_and_tls_uses_original_hostname(
    monkeypatch, config, scheme
):
    connected = []
    sni = []

    class Sock:
        def settimeout(self, value):
            assert value == config["request_timeout_seconds"]

        def connect(self, address):
            connected.append(address)

        def getpeername(self):
            return connected[-1]

        def sendall(self, data):
            assert b"Host: public.example" in data or data == b""

        def makefile(self, *args):
            return io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")

        def close(self):
            pass

    context = ssl.create_default_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

    class Context:
        def wrap_socket(self, sock, server_hostname):
            sni.append(server_hostname)
            return sock

    monkeypatch.setattr(socket, "socket", lambda *args: Sock())
    monkeypatch.setattr(ssl, "create_default_context", lambda: Context())
    port = 443 if scheme == "https" else 80
    addresses = resolver("public.example", port)
    response = pinned_request(
        f"{scheme}://public.example/feed", {"User-Agent": "fixture"}, addresses, config
    )
    assert response.body == b"ok"
    assert connected == [("93.184.216.34", port)]
    assert sni == (["public.example"] if scheme == "https" else [])


def test_connection_peer_mismatch_rejected(monkeypatch, config):
    class Sock:
        def settimeout(self, value):
            pass

        def connect(self, address):
            pass

        def getpeername(self):
            return ("127.0.0.1", 443)

        def close(self):
            pass

    monkeypatch.setattr(socket, "socket", lambda *args: Sock())
    with pytest.raises(ScoutError, match="connection_destination_mismatch"):
        pinned_request(
            "https://public.example/feed", {}, resolver("public.example", 443), config
        )
