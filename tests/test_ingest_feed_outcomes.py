"""Offline coverage for terminal per-feed diagnostics."""

import json
from datetime import datetime, timezone

import feedparser
import pytest
import requests

from ingest import rss_collector


@pytest.mark.parametrize("workers", [1, 4])
def test_terminal_feed_events_distinguish_outcomes(tmp_path, monkeypatch, capsys, workers):
    prefixes = ("healthy", "empty", "warning", "invalid", "timeout")
    urls = {key: f"https://{key}.example.test/rss" for key in prefixes}
    registry = tmp_path / "sources.yaml"
    registry.write_text(
        json.dumps(
            {"sources": [{"id": "regional", "feeds": [{"url": url} for url in urls.values()]}]}
        ),
        encoding="utf-8",
    )
    article = {"title": "Example", "link": "https://example.test/article"}
    parsed = {
        urls["healthy"]: feedparser.FeedParserDict(version="rss20", entries=[article]),
        urls["empty"]: feedparser.FeedParserDict(version="rss20", entries=[]),
        urls["warning"]: feedparser.FeedParserDict(
            version="rss20", entries=[article], bozo=True, bozo_exception=ValueError("warning")
        ),
        urls["invalid"]: feedparser.FeedParserDict(
            entries=[], bozo=True, bozo_exception=ValueError("invalid")
        ),
    }

    def fetch(url, **kwargs):
        if url == urls["timeout"]:
            raise requests.Timeout("synthetic timeout")
        return parsed[url]

    monkeypatch.setattr(rss_collector, "fetch_feed", fetch)
    summary = rss_collector.collect(
        [
            "--sources", str(registry), "--outdir", str(tmp_path / "raw"),
            "--workers", str(workers), "--sleep", "0", "--max-items", "0",
        ]
    )
    captured = capsys.readouterr()
    events = [
        json.loads(line)
        for stream in (captured.out, captured.err)
        for line in stream.splitlines()
    ]
    terminal = [e for e in events if e["event"] in {"feed_fetched", "feed_fetch_error"}]
    assert len(terminal) == len(prefixes)
    assert all(e["source_id"] == "regional" for e in terminal)
    by_url = {e["feed_url"]: (e["event"], e["outcome"], e["parse_warning"]) for e in terminal}
    assert by_url == {
        urls["healthy"]: ("feed_fetched", "entries_present", False),
        urls["empty"]: ("feed_fetched", "valid_empty", False),
        urls["warning"]: ("feed_fetched", "entries_present", True),
        urls["invalid"]: ("feed_fetch_error", "invalid_feed", True),
        urls["timeout"]: ("feed_fetch_error", "fetch_error", False),
    }
    assert all(e["latest_published_utc"] is None for e in terminal)
    assert all(e.get("written", 0) == 0 for e in terminal)
    assert (summary.status, summary.attempted, summary.succeeded, summary.failed) == (
        "partial", 5, 3, 2,
    )
    assert summary.exit_code == 0


def test_terminal_event_separates_write_error(tmp_path, monkeypatch, capsys):
    registry = tmp_path / "sources.yaml"
    registry.write_text(
        '{"sources":[{"id":"test","feeds":[{"url":"https://example.test/rss"}]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rss_collector, "fetch_feed",
        lambda *args, **kwargs: feedparser.FeedParserDict(version="rss20", entries=[]),
    )

    def fail_write(*args):
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(rss_collector, "write_jsonl", fail_write)
    summary = rss_collector.collect(
        ["--sources", str(registry), "--outdir", str(tmp_path / "raw"), "--sleep", "0"]
    )
    event, = map(json.loads, capsys.readouterr().err.splitlines())
    assert (event["event"], event["outcome"], event["parse_warning"]) == (
        "feed_fetch_error", "processing_error", False,
    )
    assert (summary.status, summary.exit_code) == ("failed", 1)


@pytest.mark.parametrize("workers", [1, 4])
def test_freshness_uses_valid_publications_before_cap(
    tmp_path, monkeypatch, capsys, workers
):
    registry = tmp_path / "sources.yaml"
    registry.write_text(
        '{"sources":[{"id":"test","feeds":[{"url":"https://example.test/rss"}]}]}',
        encoding="utf-8",
    )
    parsed = feedparser.parse("""
<rss version="2.0"><channel><title>Synthetic</title>
<item><title>Older</title><pubDate>Mon, 01 Jan 2024 06:00:00 GMT</pubDate></item>
<item><title>Newest</title><pubDate>Mon, 01 Jan 2024 10:00:00 +0200</pubDate></item>
<item><title>Future</title><pubDate>Fri, 01 Jan 2100 10:00:00 GMT</pubDate></item>
<item><title>Invalid date</title><pubDate>not a date</pubDate></item>
</channel></rss>
""".strip())
    monkeypatch.setattr(rss_collector, "fetch_feed", lambda *a, **kw: parsed)
    summary = rss_collector.collect(
        [
            "--sources", str(registry), "--outdir", str(tmp_path / "raw"),
            "--workers", str(workers), "--sleep", "0", "--max-items", "1",
        ]
    )
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    event, = [event for event in events if event["event"] == "feed_fetched"]
    assert event["latest_published_utc"] == "2024-01-01T08:00:00+00:00"
    assert summary.total_written == 1 and event["items"] == 1


def test_freshness_does_not_treat_an_atom_update_as_publication():
    parsed = feedparser.parse("""
<feed xmlns="http://www.w3.org/2005/Atom"><title>Synthetic</title>
<entry><title>Update only</title><updated>2024-01-01T05:00:00Z</updated></entry>
</feed>
""".strip())
    assert parsed.entries[0].get("updated_parsed") is not None
    assert rss_collector.latest_published_utc(
        parsed.entries, datetime(2024, 1, 2, tzinfo=timezone.utc)
    ) is None
