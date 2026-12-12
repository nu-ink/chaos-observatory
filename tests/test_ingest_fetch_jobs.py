"""Deterministic retrieval isolation, timing, and sequential output regressions."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import feedparser
import pytest
import requests
import yaml

from ingest import rss_collector

STAMP = "2026-12-11T12:00:00+00:00"
EMPTY_RSS = b"""<rss version="2.0"><channel><title>Fixture</title>
<link>https://fixture.invalid/</link><description>Offline</description>
</channel></rss>"""


@pytest.fixture
def job():
    feed = rss_collector.FeedConfig("https://fixture.invalid/feed.xml")
    source = rss_collector.SourceConfig(
        "fixture", "Fixture", "rss", "global", "news", True, [feed]
    )
    return rss_collector.FeedJob(index=7, source=source, feed=feed)


def test_fetch_job_retrieves_without_processing_or_persistence(job, monkeypatch):
    original_agent = feedparser.USER_AGENT
    response = SimpleNamespace(content=EMPTY_RSS, raise_for_status=Mock())
    request = Mock(return_value=response)
    clock = Mock(side_effect=[10.0, 10.125])
    forbidden = Mock(side_effect=AssertionError("retrieval must not process or write"))
    original_open = open

    def read_only_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            forbidden()
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(rss_collector.requests, "get", request)
    monkeypatch.setattr(rss_collector.time, "perf_counter", clock)
    monkeypatch.setattr(rss_collector.time, "sleep", forbidden)
    monkeypatch.setattr(rss_collector, "write_jsonl", forbidden)
    monkeypatch.setattr(rss_collector, "normalize_entry_minimal", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr("builtins.open", read_only_open)

    result = rss_collector.fetch_job(job, timeout_sec=9, user_agent="Job-Test/1.0")

    assert result.job is job
    assert result.job.index == 7
    assert result.job.source is job.source
    assert result.job.feed is job.source.feeds[0]
    assert result.error is None
    assert result.parsed.version == "rss20"
    assert result.parsed.entries == []
    assert result.fetch_seconds == 0.125
    assert clock.call_count == 2
    request.assert_called_once_with(
        job.feed.url, headers={"User-Agent": "Job-Test/1.0"}, timeout=9
    )
    response.raise_for_status.assert_called_once_with()
    assert feedparser.USER_AGENT == original_agent
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        requests.Timeout("timeout"),
        requests.ConnectionError("connection"),
        requests.HTTPError("503"),
        requests.TooManyRedirects("redirects"),
        UnicodeError("bad encoding"),
        feedparser.CharacterEncodingUnknown("unknown encoding"),
        feedparser.UndeclaredNamespace("unknown namespace"),
    ],
)
def test_fetch_job_returns_expected_failures_with_duration(job, monkeypatch, error):
    fetch = Mock(side_effect=error)
    clock = Mock(side_effect=[20.0, 22.5])
    monkeypatch.setattr(rss_collector, "fetch_feed", fetch)
    monkeypatch.setattr(rss_collector.time, "perf_counter", clock)

    result = rss_collector.fetch_job(job, timeout_sec=3, user_agent="Failure-Test")

    assert result.job is job
    assert result.parsed is None
    assert result.error is error
    assert result.fetch_seconds == 2.5
    fetch.assert_called_once_with(
        job.feed.url, timeout_sec=3, user_agent="Failure-Test"
    )


@pytest.mark.parametrize(
    "error", [RuntimeError("bug"), TypeError("bug"), KeyError("bug")]
)
def test_fetch_job_propagates_programming_errors(job, monkeypatch, error):
    monkeypatch.setattr(rss_collector, "fetch_feed", Mock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        rss_collector.fetch_job(job, timeout_sec=3, user_agent="Test")
    assert caught.value is error


@pytest.fixture
def collection(tmp_path, monkeypatch):
    urls = [f"https://fixture.invalid/{index}.xml" for index in range(3)]
    registry = tmp_path / "sources.yaml"
    outdir = tmp_path / "raw"
    registry.write_text(
        yaml.safe_dump(
            {
                "defaults": {"workers": 1, "max_items_per_feed": 1},
                "sources": [
                    {"id": "disabled", "enabled": False, "feeds": [{"url": "unused"}]},
                    {"id": "other", "kind": "api", "feeds": [{"url": "unused"}]},
                    {
                        "id": "first",
                        "label": "First",
                        "feeds": [{"url": url} for url in urls[:2]],
                    },
                    {"id": "second", "feeds": [{"url": urls[2]}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(rss_collector, "_utc_now_iso", lambda: STAMP)
    return urls, outdir, ["--sources", str(registry), "--outdir", str(outdir)]


@pytest.mark.parametrize(
    ("outcomes", "status", "counts"),
    [
        (["ok", "ok", "ok"], "ok", (3, 0, 3)),
        (["timeout", "ok", "ok"], "partial", (2, 1, 2)),
        (["timeout", "timeout", "timeout"], "failed", (0, 3, 0)),
        (["empty", "empty", "empty"], "empty", (3, 0, 0)),
        (["invalid", "invalid", "invalid"], "failed", (0, 3, 0)),
        (["bozo", "ok", "empty"], "ok", (3, 0, 2)),
        (["bozo-empty", "ok", "empty"], "partial", (2, 1, 1)),
        (["parse-error", "ok", "empty"], "partial", (2, 1, 1)),
    ],
)
def test_collection_preserves_records_order_health_and_timing(
    collection, monkeypatch, capsys, outcomes, status, counts
):
    urls, outdir, args = collection
    trace = []
    jobs = []
    expected_rows = {"first": [], "second": []}
    original_fetch_job = rss_collector.fetch_job
    original_write = rss_collector.write_jsonl
    original_normalize = rss_collector.normalize_entry_minimal
    clock = Mock(side_effect=[10.0, 10.1236, 20.0, 20.2346, 30.0, 30.3456])
    monkeypatch.setattr(rss_collector.time, "perf_counter", clock)

    def retrieve(job, **config):
        jobs.append(job)
        return original_fetch_job(job, **config)

    def fetch(url, *, timeout_sec, user_agent):
        index = urls.index(url)
        trace.append(("fetch", index))
        assert timeout_sec == 20
        assert user_agent == "Chaos-Observatory/0.1"
        outcome = outcomes[index]
        if outcome == "timeout":
            raise requests.Timeout("offline timeout")
        if outcome == "parse-error":
            raise feedparser.UndeclaredNamespace("offline parse error")
        entries = []
        if outcome in ("ok", "bozo"):
            entries = [{"title": url, "link": url}, {"title": "limited out"}]
            source_id, label = ("first", "First") if index < 2 else ("second", "second")
            expected_rows[source_id].append(
                {
                    "ingested_at_utc": STAMP,
                    "source": {
                        "id": source_id,
                        "label": label,
                        "region": "unknown",
                        "category": "unknown",
                        "feed_url": url,
                    },
                    "item": {
                        "title": url,
                        "link": url,
                        "published": None,
                        "summary": None,
                        "raw": {"title": url, "link": url},
                    },
                }
            )
        return feedparser.FeedParserDict(
            entries=entries,
            version="" if outcome == "invalid" else "rss20",
            bozo=outcome.startswith("bozo"),
            bozo_exception=ValueError("fixture warning"),
        )

    def normalize(entry):
        trace.append(("normalize", urls.index(entry["link"])))
        return original_normalize(entry)

    def write(path, rows):
        trace.append(("write", path.stem))
        return original_write(path, rows)

    def sleep(seconds):
        trace.append(("sleep", seconds))

    monkeypatch.setattr(rss_collector, "fetch_job", retrieve)
    monkeypatch.setattr(rss_collector, "fetch_feed", fetch)
    monkeypatch.setattr(rss_collector, "normalize_entry_minimal", normalize)
    monkeypatch.setattr(rss_collector, "write_jsonl", write)
    monkeypatch.setattr(rss_collector.time, "sleep", sleep)

    result = rss_collector.collect(args)

    assert result.status == status
    assert result.attempted == 3
    assert (result.succeeded, result.failed, result.total_written) == counts
    assert result.exit_code == (0 if counts[0] else 1)
    assert [job.index for job in jobs] == [0, 1, 2]
    assert [job.feed.url for job in jobs] == urls
    assert jobs[0].source is jobs[1].source
    assert [job.source.id for job in jobs] == ["first", "first", "second"]
    expected_trace = []
    for index, outcome in enumerate(outcomes):
        expected_trace.append(("fetch", index))
        if outcome in ("ok", "bozo"):
            expected_trace.append(("normalize", index))
        if outcome in ("ok", "bozo", "empty"):
            expected_trace.append(("write", "first" if index < 2 else "second"))
        expected_trace.append(("sleep", 0.5))
    assert trace == expected_trace
    assert clock.call_count == 6
    for source_id, rows in expected_rows.items():
        path = outdir / result.day / f"{source_id}.jsonl"
        if path.exists():
            # Compare complete serialized records, including append order and limits.
            assert path.read_text(encoding="utf-8") == "".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            )
        else:
            assert not rows
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines()]
    errors = [json.loads(line) for line in captured.err.splitlines()]
    assert events[0]["workers_configured"] == 1
    assert events[0]["workers_effective"] == 1
    assert events[0]["execution_mode"] == "sequential"
    feed_events = {
        event["feed_url"]: event
        for event in events + errors
        if event["event"] in ("feed_fetched", "feed_fetch_error")
    }
    assert [feed_events[url]["fetch_seconds"] for url in urls] == [0.124, 0.235, 0.346]
    assert sum(event["event"] == "feed_parse_warning" for event in errors) == sum(
        outcome.startswith("bozo") for outcome in outcomes
    )


def test_collection_does_not_classify_retrieval_bugs_as_outages(
    collection, monkeypatch, capsys
):
    _urls, outdir, args = collection
    write = Mock()
    sleep = Mock()
    monkeypatch.setattr(
        rss_collector, "fetch_feed", Mock(side_effect=RuntimeError("bug"))
    )
    monkeypatch.setattr(rss_collector, "write_jsonl", write)
    monkeypatch.setattr(rss_collector.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="bug"):
        rss_collector.collect(args)

    assert not outdir.exists()
    write.assert_not_called()
    sleep.assert_not_called()
    assert "feed_fetch_error" not in capsys.readouterr().err
