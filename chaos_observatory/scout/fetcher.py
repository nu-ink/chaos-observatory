"""Opt-in public-only HTTP, pinned DNS, bounded bodies and campaign throttling."""

import http.client
import ipaddress
import socket
import ssl
import threading
import time
import zlib
from datetime import timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from .deduplication import canonical_url, is_public_ip
from .models import Response, ScoutError, utc_now


def public_addresses(url: str, resolver=socket.getaddrinfo) -> list:
    parts = urlsplit(canonical_url(url))
    try:
        records = resolver(
            parts.hostname,
            parts.port or (443 if parts.scheme == "https" else 80),
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
    except OSError:
        raise ScoutError("dns_failure") from None
    if not records:
        raise ScoutError("dns_failure")
    for family, _, _, _, destination in records:
        try:
            address = ipaddress.ip_address(destination[0])
        except ValueError:
            raise ScoutError("unsafe_destination") from None
        if family not in (socket.AF_INET, socket.AF_INET6) or not is_public_ip(address):
            raise ScoutError("unsafe_destination")
    return records


def _read_body(response, config) -> bytes:
    length = response.getheader("Content-Length")
    if length:
        try:
            if int(length) < 0 or int(length) > config["max_compressed_bytes"]:
                raise ScoutError("compressed_response_limit")
        except ValueError:
            raise ScoutError("invalid_content_length") from None
    encoding = response.getheader("Content-Encoding", "identity").lower().strip()
    if encoding not in {"identity", "gzip", "deflate"}:
        raise ScoutError("unsupported_content_encoding")
    decoder = (
        None
        if encoding == "identity"
        else zlib.decompressobj(31 if encoding == "gzip" else 15)
    )
    parts = []
    compressed = decompressed = 0
    while True:
        chunk = response.read(
            min(65536, config["max_compressed_bytes"] - compressed + 1)
        )
        if not chunk:
            break
        compressed += len(chunk)
        if compressed > config["max_compressed_bytes"]:
            raise ScoutError("compressed_response_limit")
        try:
            decoded = (
                decoder.decompress(
                    chunk, config["max_response_bytes"] - decompressed + 1
                )
                if decoder
                else chunk
            )
        except zlib.error:
            raise ScoutError("invalid_compressed_response") from None
        decompressed += len(decoded)
        if decompressed > config["max_response_bytes"] or (
            decoder and decoder.unconsumed_tail
        ):
            raise ScoutError("decompressed_response_limit")
        parts.append(decoded)
    if decoder and (not decoder.eof or decoder.unused_data):
        raise ScoutError("invalid_compressed_response")
    return b"".join(parts)


def pinned_request(url: str, headers: dict, addresses: list, config) -> Response:
    """Connect only to a validated numeric sockaddr; TLS SNI stays the real host."""
    parts = urlsplit(url)
    family, socktype, protocol, _, address = addresses[0]
    connection = http.client.HTTPConnection(
        parts.hostname,
        parts.port or (443 if parts.scheme == "https" else 80),
        timeout=config["request_timeout_seconds"],
    )
    sock = socket.socket(family, socktype, protocol)
    try:
        sock.settimeout(config["request_timeout_seconds"])
        sock.connect(address)
        if ipaddress.ip_address(sock.getpeername()[0]) != ipaddress.ip_address(
            address[0]
        ):
            raise ScoutError("connection_destination_mismatch")
        if parts.scheme == "https":
            sock = ssl.create_default_context().wrap_socket(
                sock, server_hostname=parts.hostname
            )
        connection.sock = sock
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="%=&?/:;+@!$'()*,-._~")
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        # Error/redirect/cache status and headers suffice; do not consume an
        # oversized error body before honoring Retry-After or a safe redirect.
        body = _read_body(response, config) if response.status == 200 else b""
        return Response(
            url,
            response.status,
            {key.lower(): value for key, value in response.getheaders()},
            body,
        )
    finally:
        connection.close()
        sock.close()


class Fetcher:
    def __init__(
        self,
        config,
        *,
        allow_live=False,
        approved_domains=(),
        resolver=socket.getaddrinfo,
        transport=pinned_request,
        clock=time.monotonic,
        pause=time.sleep,
        now=utc_now,
    ):
        self.config = config
        self.allow_live = allow_live
        self.approved = set(config["approved_domains"]) | {
            value.lower().rstrip(".") for value in approved_domains
        }
        self.resolver = resolver
        self.transport = transport
        self.clock, self.pause, self.now = clock, pause, now
        self.requests = 0
        self._lock = threading.Lock()
        self._global_slots = threading.BoundedSemaphore(config["workers"])
        self._host = {}
        self._robots = {}

    def _destination(self, url):
        url = canonical_url(url)
        if urlsplit(url).hostname not in self.approved:
            raise ScoutError("unapproved_domain")
        return url

    def _one(self, url, headers):
        url = self._destination(url)
        host = urlsplit(url).hostname
        with self._lock:
            state = self._host.setdefault(
                host,
                {
                    "slots": threading.BoundedSemaphore(
                        self.config["per_host_concurrency"]
                    ),
                    "gate": threading.Lock(),
                    "completed": None,
                    "blocked": 0.0,
                },
            )
        with state["slots"], self._global_slots:
            with state["gate"]:
                if self.clock() < state["blocked"]:
                    raise ScoutError("host_rate_limited")
                if state["completed"] is not None:
                    wait = max(
                        self.config["per_host_cooldown_seconds"],
                        state.get("robots_delay", 0),
                    ) - (self.clock() - state["completed"])
                    if wait > self.config["max_retry_after_seconds"]:
                        state["blocked"] = self.clock() + wait
                        raise ScoutError("publisher_cooldown_deferred")
                    if wait > 0:
                        self.pause(wait)
                with self._lock:
                    if self.requests >= self.config["max_requests_per_campaign"]:
                        raise ScoutError("request_budget_exhausted")
                    self.requests += 1
            try:
                addresses = public_addresses(url, self.resolver)
                response = self.transport(url, headers, addresses, self.config)
                if len(response.body) > self.config["max_response_bytes"]:
                    raise ScoutError("decompressed_response_limit")
                if response.status == 429 or (
                    response.status == 503 and response.headers.get("retry-after")
                ):
                    # Mark the host before releasing its concurrency slot.
                    self._rate_limit(url, response.headers.get("retry-after"))
                return response
            except (OSError, UnicodeError, http.client.HTTPException):
                raise ScoutError("retrieval_failure") from None
            finally:
                with state["gate"]:
                    state["completed"] = self.clock()

    def fetch(self, url: str, *, headers=None, purpose="feed") -> Response:
        if not self.allow_live:
            raise ScoutError("live_access_requires_allow_live")
        current = self._destination(url)
        request_headers = {
            "User-Agent": self.config["user_agent"],
            "Accept-Encoding": "gzip, deflate",
        }
        request_headers.update(
            {
                key: value
                for key, value in (headers or {}).items()
                if key in {"If-None-Match", "If-Modified-Since"}
            }
        )
        for redirect in range(self.config["max_redirects"] + 1):
            if purpose == "page" and not self.robots_allowed(current):
                raise ScoutError("robots_disallowed")
            response = None
            for attempt in range(self.config["max_retries"] + 1):
                try:
                    response = self._one(current, request_headers)
                except ScoutError as error:
                    if (
                        error.code not in {"retrieval_failure", "dns_failure"}
                        or attempt == self.config["max_retries"]
                    ):
                        raise
                else:
                    if response.status == 429 or (
                        response.status == 503 and response.headers.get("retry-after")
                    ):
                        return response
                    if (
                        response.status not in {500, 502, 503, 504}
                        or attempt == self.config["max_retries"]
                    ):
                        break
                self.pause(self.config["retry_backoff_seconds"] * (2**attempt))
            if response is None:
                raise ScoutError("retrieval_failure")
            if response.status in {301, 302, 303, 307, 308}:
                if redirect == self.config["max_redirects"] or not response.headers.get(
                    "location"
                ):
                    raise ScoutError("redirect_limit")
                target = self._destination(
                    urljoin(current, response.headers["location"])
                )
                if urlsplit(target).netloc != urlsplit(current).netloc:
                    request_headers = {
                        key: value
                        for key, value in request_headers.items()
                        if key not in {"If-None-Match", "If-Modified-Since"}
                    }
                current = target
                continue
            return response
        raise ScoutError("redirect_limit")

    def _rate_limit(self, url, value):
        seconds = self.config["max_retry_after_seconds"]
        if value:
            try:
                seconds = max(0, int(value))
            except ValueError:
                try:
                    when = parsedate_to_datetime(value)
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    seconds = max(0, (when - self.now()).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
        with self._host[urlsplit(url).hostname]["gate"]:
            self._host[urlsplit(url).hostname]["blocked"] = self.clock() + max(
                seconds, self.config["per_host_cooldown_seconds"]
            )

    def robots_allowed(self, url):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            response = self.fetch(origin + "/robots.txt", purpose="robots")
            if response.status == 404:
                self._robots[origin] = None
            elif response.status == 200:
                parser = RobotFileParser()
                parser.parse(
                    response.body.decode("utf-8", errors="replace").splitlines()
                )
                self._robots[origin] = parser
                delay = parser.crawl_delay(self.config["user_agent"]) or 0
                rate = parser.request_rate(self.config["user_agent"])
                if rate and rate.requests:
                    delay = max(delay, rate.seconds / rate.requests)
                self._host[parts.hostname]["robots_delay"] = delay
            else:
                self._robots[origin] = False
        policy = self._robots[origin]
        return policy is None or (
            policy is not False and policy.can_fetch(self.config["user_agent"], url)
        )
