"""Offline regression tests for source availability at the pipeline boundary."""

import json
from datetime import datetime as RealDateTime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

import run_pipeline
from ingest import rss_collector

DAY = "2026-12-07"
SOURCE_A = "https://fixture.invalid/a.xml"
SOURCE_B = "https://fixture.invalid/b.xml"
ARTICLE = "https://fixture.invalid/article"
EMPTY = b"""<rss version="2.0"><channel>
<title>Fixture feed</title><link>https://fixture.invalid/</link>
<description>Local test feed</description>
</channel></rss>"""
HEALTHY = EMPTY.replace(
    b"</channel>",
    b"<item><title>Fixture article</title>"
    b"<link>https://fixture.invalid/article</link>"
    b"<description>Offline observation</description>"
    b"<pubDate>Mon, 07 Dec 2026 12:00:00 GMT</pubDate></item></channel>",
)
INVALID = b"<html><title>Provider unavailable</title></html>"
RAW = Path("data/raw") / DAY
NORMALIZED = Path("data/normalized") / DAY
REPORT = Path("reports") / DAY / "weekly_report.md"


class FixedDateTime(RealDateTime):
    @classmethod
    def now(cls, tz=None):
        value = cls(2026, 12, 7, 12, tzinfo=timezone.utc)
        return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)


@pytest.fixture
def offline_pipeline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_pipeline, "utc_day", lambda: DAY)
    monkeypatch.setattr(rss_collector, "datetime", FixedDateTime)
    monkeypatch.setattr(rss_collector.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        rss_collector.feedparser, "USER_AGENT", rss_collector.feedparser.USER_AGENT
    )
    Path("ingest").mkdir()

    def configure(responses):
        sources = [
            {"id": f"fixture_{index}", "feeds": [{"url": url}]}
            for index, url in enumerate(responses)
        ]
        Path("ingest/sources.yaml").write_text(
            yaml.safe_dump({"sources": sources}), encoding="utf-8"
        )

        def fake_get(url, **_kwargs):
            response = responses[url]
            if response is None:
                raise requests.exceptions.Timeout("synthetic fetch timeout")
            return SimpleNamespace(content=response, raise_for_status=lambda: None)

        monkeypatch.setattr(rss_collector.requests, "get", fake_get)

    return configure


def summary(capsys):
    return next(
        data
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
        for data in [json.loads(line)]
        if data.get("event") == "collector_done"
    )


@pytest.mark.parametrize(
    ("responses", "status", "counts"),
    [
        ({SOURCE_A: HEALTHY}, "ok", (1, 1, 0, 1)),
        ({SOURCE_A: EMPTY}, "empty", (1, 1, 0, 0)),
        ({SOURCE_A: HEALTHY, SOURCE_B: None}, "partial", (2, 1, 1, 1)),
        ({SOURCE_A: EMPTY, SOURCE_B: None}, "partial", (2, 1, 1, 0)),
    ],
)
def test_pipeline_keeps_valid_feed_results(offline_pipeline, capsys, responses, status, counts):
    offline_pipeline(responses)

    assert run_pipeline.main() == 0
    assert REPORT.is_file()
    rows = (NORMALIZED / "fixture_0.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == counts[-1]
    if rows:
        assert json.loads(rows[0])["url"] == ARTICLE
    result = summary(capsys)
    assert result["status"] == status
    assert tuple(result[k] for k in ("attempted", "succeeded", "failed", "total_written")) == counts


@pytest.mark.parametrize(
    ("responses", "preexisting", "status"),
    [
        ({SOURCE_A: None, SOURCE_B: None}, False, "failed"),
        ({SOURCE_A: None, SOURCE_B: None}, True, "failed"),
        ({SOURCE_A: INVALID}, False, "failed"),
        ({}, False, "no_sources"),
    ],
)
def test_pipeline_stops_before_publishing_without_a_valid_feed(
    offline_pipeline, capsys, responses, preexisting, status
):
    before = {}
    if preexisting:
        offline_pipeline({SOURCE_A: HEALTHY})
        assert run_pipeline.main() == 0
        before = {path: path.read_bytes() for path in (RAW / "fixture_0.jsonl", NORMALIZED / "fixture_0.jsonl", REPORT)}
        capsys.readouterr()
    offline_pipeline(responses)

    assert run_pipeline.main() == 1
    result = summary(capsys)
    assert (result["status"], result["attempted"], result["succeeded"], result["failed"]) == (
        status, len(responses), 0, len(responses)
    )
    assert result["total_written"] == 0
    if preexisting:
        assert {path: path.read_bytes() for path in before} == before
    else:
        assert not RAW.exists()
        assert not NORMALIZED.exists()
        assert not REPORT.exists()
