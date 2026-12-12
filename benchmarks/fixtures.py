"""Bounded local HTTP workloads with distinct loopback IP hostnames."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from threading import Condition, Thread
from urllib.parse import urlsplit

MAX_RESPONSE_BYTES = 256 * 1024


@dataclass(frozen=True)
class Feed:
    host: int
    delay: float
    kind: str = "rss"
    items: int = 3
    summary_size: int = 40


def workload(name: str) -> list[Feed]:
    if name == "smoke":
        return [
            Feed(1, 0.005, items=2),
            Feed(2, 0.005, "atom", 1),
            Feed(1, 0.001, "empty", 0),
            Feed(3, 0.001, "invalid", 0),
            Feed(4, 0.001, "http-error", 0),
        ]
    if name != "standard":
        raise ValueError("unknown fixture workload")
    return [
        Feed(1, 0.25, items=30),
        Feed(1, 0.02),
        Feed(1, 0.02, "atom"),
        Feed(1, 0.02, "empty", 0),
        Feed(1, 0.02, "invalid", 0),
        Feed(2, 0.15, items=5),
        Feed(3, 0.15, "atom", 5),
        Feed(4, 0.15, items=5),
        Feed(5, 0.01, "invalid", 0),
        Feed(6, 0.01, "http-error", 0),
        Feed(7, 1.2, "timeout", 0),
        Feed(8, 0.01),
        Feed(9, 0.08, "atom"),
        Feed(10, 0.01, items=20, summary_size=4096),
        Feed(6, 0.01, items=2),
        Feed(3, 0.01, "bozo", 1),
    ]


def response_body(index: int, feed: Feed) -> bytes:
    if feed.kind in ("invalid", "http-error", "timeout"):
        return b"<html><title>Controlled unavailable response</title></html>"
    entries = []
    for item in range(feed.items):
        title = f"Feed {index} item {item}: café 東京"
        url = f"https://articles.fixture.invalid/{index}/{item}"
        summary = escape("Deterministic content " + "x" * feed.summary_size)
        if feed.kind == "atom":
            entries.append(
                f'<entry><id>{url}</id><title>{title}</title><link href="{url}"/>'
                "<updated>2026-12-11T12:00:00Z</updated>"
                f"<summary>{summary}</summary></entry>"
            )
        else:
            entries.append(
                f"<item><guid>{url}</guid><title>{title}</title><link>{url}</link>"
                "<pubDate>Fri, 11 Dec 2026 12:00:00 GMT</pubDate>"
                f"<description>{summary}</description></item>"
            )
    if feed.kind == "atom":
        xml = (
            '<feed xmlns="http://www.w3.org/2005/Atom"><title>Fixture</title>'
            + "".join(entries)
            + "</feed>"
        )
    else:
        prefix = '<rss version="2.0"><channel><title>Fixture</title>'
        prefix += "<link>https://articles.fixture.invalid/</link><description>Offline</description>"
        xml = (
            prefix
            + "".join(entries)
            + ("" if feed.kind == "bozo" else "</channel></rss>")
        )
    body = ('<?xml version="1.0" encoding="utf-8"?>' + xml).encode()
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("fixture response exceeds the documented size limit")
    return body


class FixtureServer:
    """Bind only loopback addresses; no DNS edits, proxy routing, or public server."""

    def __init__(self, name="standard"):
        self.feeds = workload(name)
        self.servers = []
        self.threads = []
        self.urls = []
        self.trace = []
        self.active = 0
        self.condition = Condition()

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                index = int(urlsplit(self.path).path.split("/")[-1].split(".")[0])
                feed = owner.feeds[index]
                event = {
                    "feed_index": index,
                    "host": feed.host,
                    "start": time.perf_counter(),
                }
                with owner.condition:
                    owner.active += 1
                try:
                    time.sleep(feed.delay)
                    body = response_body(index, feed)
                    self.send_response(503 if feed.kind == "http-error" else 200)
                    self.send_header(
                        "Content-Type",
                        (
                            "application/atom+xml"
                            if feed.kind == "atom"
                            else "application/rss+xml"
                        ),
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # Expected when the controlled client timeout expires.
                    pass
                finally:
                    event["end"] = time.perf_counter()
                    with owner.condition:
                        owner.trace.append(event)
                        owner.active -= 1
                        owner.condition.notify_all()

            def log_message(self, *_args):
                pass

        try:
            ports = {}
            for host in sorted({feed.host for feed in self.feeds}):
                server = ThreadingHTTPServer((f"127.0.0.{host}", 0), Handler)
                self.servers.append(server)
                ports[host] = server.server_port
                thread = Thread(target=server.serve_forever, daemon=True)
                self.threads.append(thread)
                thread.start()
            self.urls = [
                f"http://127.0.0.{feed.host}:{ports[feed.host]}/feed/{i}.xml"
                for i, feed in enumerate(self.feeds)
            ]
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_args):
        self.drain()
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join()

    def drain(self):
        with self.condition:
            if not self.condition.wait_for(lambda: self.active == 0, timeout=10):
                raise RuntimeError("fixture requests did not finish")

    def registry(self):
        sources = []
        for index, url in enumerate(self.urls):
            if index < 5:
                if not sources:
                    sources.append({"id": "shared", "feeds": []})
                sources[0]["feeds"].append({"url": url})
            else:
                sources.append({"id": f"fixture_{index:02}", "feeds": [{"url": url}]})
        return {
            "defaults": {
                "workers": 1,
                "fetch_timeout_sec": 1,
                "max_items_per_feed": 25,
                "user_agent": "Chaos-Controlled-Benchmark/1.0",
            },
            "sources": sources,
        }

    def audit(self, cooldown):
        self.drain()
        by_host = {}
        for event in sorted(self.trace, key=lambda value: value["start"]):
            by_host.setdefault(event["host"], []).append(event)
        overlaps = violations = 0
        for events in by_host.values():
            for first, second in pairwise(events):
                overlaps += second["start"] < first["end"]
                # HTTP observation tolerance; scheduler deadlines are separately tested with virtual clocks.
                violations += second["start"] - first["end"] < cooldown - 0.002
        # Timed-out handlers can outlive the client; they do not prove client parallelism.
        completed_requests = [
            event
            for event in self.trace
            if self.feeds[event["feed_index"]].kind != "timeout"
        ]
        parallel = any(
            first["host"] != second["host"]
            and max(first["start"], second["start"]) < min(first["end"], second["end"])
            for index, first in enumerate(completed_requests)
            for second in completed_requests[index + 1 :]
        )
        return {
            "same_host_overlaps": overlaps,
            "cooldown_violations": violations,
            "independent_host_overlap_observed": parallel,
            "request_count": len(self.trace),
            "clock_tolerance_seconds": 0.002,
            "clock": "perf_counter",
            "clock_resolution_seconds": time.get_clock_info("perf_counter").resolution,
        }

    def manifest(self):
        return [asdict(feed) for feed in self.feeds]

    def expected_summary(self):
        failed = sum(
            feed.kind in ("invalid", "http-error", "timeout") for feed in self.feeds
        )
        return {
            "status": "partial",
            "attempted": len(self.feeds),
            "succeeded": len(self.feeds) - failed,
            "failed": failed,
            "total_written": sum(
                min(feed.items, 25)
                for feed in self.feeds
                if feed.kind not in ("invalid", "http-error", "timeout")
            ),
        }
