"""Physical JSONL integrity, including real merged stdout/stderr pipes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ingest import rss_collector

ROOT = Path(__file__).resolve().parents[1]


def run_child(code):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("PYTHONUNBUFFERED", None)
    return subprocess.run(  # nosec B603 -- fixed interpreter and repository-owned test code.
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=30,
    ).stdout.decode(
        "utf-8"
    )


def test_legacy_print_reproduces_merged_stream_corruption():
    output = run_child("""
import json, sys
sys.stdout.reconfigure(line_buffering=False, write_through=False)
print(json.dumps({"event": "feed_fetched", "padding": "x" * 20000}))
print(json.dumps({"event": "feed_fetch_error"}), file=sys.stderr)
""")
    invalid = 0
    for line in output.splitlines():
        try:
            json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
    assert invalid > 0


@pytest.mark.parametrize("error", [False, True])
def test_emit_event_serializes_one_complete_unicode_line(capsys, error):
    event = {
        "event": "feed_parse_warning" if error else "feed_fetched",
        "source_id": "café",
        "message": "東京\nsecond line",
    }
    rss_collector.emit_event(event, error=error)
    captured = capsys.readouterr()
    output = captured.err if error else captured.out
    assert len(output.splitlines()) == 1
    assert json.loads(output) == event


def test_event_urls_redact_credentials_and_query_values(capsys):
    rss_collector.emit_event(
        {
            "event": "feed_fetch_error",
            "feed_url": "https://user:password@example.com/feed?token=secret#private",
            "error": "HTTP error at https://user:password@example.com/feed?key=secret",
        },
        error=True,
    )
    output = capsys.readouterr().err
    assert "password" not in output
    assert "secret" not in output
    assert "private" not in output
    assert "example.com/feed" in json.loads(output)["feed_url"]


@pytest.mark.parametrize("workers", [1, 4])
def test_collector_events_remain_jsonl_in_merged_subprocess(workers):
    output = run_child("""
import json, sys, tempfile
from pathlib import Path
import feedparser, requests, yaml
from ingest import rss_collector as collector
sys.stdout.reconfigure(line_buffering=False, write_through=False)
def fetch(url, **kwargs):
    if url.endswith("failure"):
        raise requests.Timeout("offline failure")
    return feedparser.FeedParserDict(
        entries=[{"title": "café 東京"}] if url.endswith("warning") else [],
        version="rss20", bozo=url.endswith("warning"),
        bozo_exception=ValueError("Unicode warning café 東京"),
    )
collector.fetch_feed = fetch
collector.time.sleep = lambda seconds: None
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    registry = root / "sources.yaml"
    registry.write_text(yaml.safe_dump({"sources": [{"id": "fixture", "feeds": [
        {"url": "https://a.example/" + "x" * 20000},
        {"url": "https://b.example/failure"},
        {"url": "https://c.example/warning"},
    ]}]}), encoding="utf-8")
    result = collector.collect(["--sources", str(registry), "--outdir", str(root / "raw"),
                                "--sleep", "0", "--workers", "WORKERS"])
    assert result.status == "partial"
""".replace("WORKERS", str(workers)))
    events = [json.loads(line) for line in output.splitlines()]
    assert [event["event"] for event in events] == [
        "collector_start",
        "feed_fetched",
        "feed_fetch_error",
        "feed_parse_warning",
        "feed_fetched",
        "collector_done",
    ]
    summary = events[-1]
    assert {
        key: summary[key]
        for key in ("status", "attempted", "succeeded", "failed", "total_written")
    } == {
        "status": "partial",
        "attempted": 3,
        "succeeded": 2,
        "failed": 1,
        "total_written": 1,
    }
    assert "café 東京" in output
