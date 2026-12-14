"""Offline pipeline regressions for source health and deterministic outputs."""

import json
from datetime import datetime as RealDateTime
from datetime import timezone
from email.utils import parsedate_to_datetime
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


@pytest.fixture(params=[1, 4], ids=["sequential", "concurrent"])
def offline_pipeline(monkeypatch, tmp_path, request):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_pipeline, "utc_day", lambda: DAY)
    monkeypatch.setattr(rss_collector, "datetime", FixedDateTime)
    monkeypatch.setattr(rss_collector.time, "sleep", lambda _: None)
    original_schedule = rss_collector.schedule_fetches
    virtual_time = 0.0

    def pause(seconds):
        nonlocal virtual_time
        virtual_time += seconds

    def offline_schedule(jobs, fetch, workers, cooldown, stats):
        # All fixture URLs share one host: advance its cooldown without real sleeps.
        return original_schedule(
            jobs,
            fetch,
            workers,
            cooldown,
            stats,
            clock=lambda: virtual_time,
            pause=pause,
        )

    monkeypatch.setattr(rss_collector, "schedule_fetches", offline_schedule)
    monkeypatch.setattr(
        rss_collector.feedparser, "USER_AGENT", rss_collector.feedparser.USER_AGENT
    )
    Path("ingest").mkdir()

    def configure(responses, regions=None):
        sources = [
            {
                "id": f"fixture_{index}",
                "region": (regions or {}).get(url, "unknown"),
                "feeds": [{"url": url}],
            }
            for index, url in enumerate(responses)
        ]
        Path("ingest/sources.yaml").write_text(
            yaml.safe_dump(
                {"defaults": {"workers": request.param}, "sources": sources}
            ),
            encoding="utf-8",
        )

        def fake_get(url, **_kwargs):
            response = responses[url]
            if response is None:
                raise requests.exceptions.Timeout("synthetic fetch timeout")
            return SimpleNamespace(content=response, raise_for_status=lambda: None)

        monkeypatch.setattr(rss_collector.requests, "get", fake_get)

    return configure


def pipeline_events(capsys):
    return [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]


def event_named(events, name):
    matches = [item for item in events if item.get("event") == name]
    assert len(matches) == 1, (name, matches)
    return matches[0]


def summary(capsys):
    return event_named(pipeline_events(capsys), "collector_done")


@pytest.mark.parametrize(
    ("responses", "status", "counts"),
    [
        ({SOURCE_A: HEALTHY}, "ok", (1, 1, 0, 1)),
        ({SOURCE_A: EMPTY}, "empty", (1, 1, 0, 0)),
        ({SOURCE_A: HEALTHY, SOURCE_B: None}, "partial", (2, 1, 1, 1)),
        ({SOURCE_A: EMPTY, SOURCE_B: None}, "partial", (2, 1, 1, 0)),
    ],
)
def test_pipeline_keeps_valid_feed_results(
    offline_pipeline, capsys, responses, status, counts
):
    offline_pipeline(responses)

    assert run_pipeline.main() == 0
    assert REPORT.is_file()
    rows = (NORMALIZED / "fixture_0.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == counts[-1]
    if rows:
        assert json.loads(rows[0])["url"] == ARTICLE
    events = pipeline_events(capsys)
    result = event_named(events, "collector_done")
    assert result["status"] == status
    assert (
        tuple(result[k] for k in ("attempted", "succeeded", "failed", "total_written"))
        == counts
    )

    if status == "ok":
        for name in ("frequency_drift", "silence_detection", "sentiment_shift"):
            event = event_named(events, name)
            assert event.get("error") == "insufficient_docs", event
            assert (event["docs_current"], event["docs_baseline"]) == (1, 0)
        convergence = event_named(events, "topic_convergence")
        assert convergence.get("error") == "insufficient_groups", convergence
        assert (convergence["groups_found"], convergence["groups_kept"]) == (1, 0)
        markdown = REPORT.read_text(encoding="utf-8")
        assert "| Documents (current) | 1 |" in markdown
        assert "| Documents (baseline) | n/a |" in markdown
        assert "| fixture_0 | 1 |" in markdown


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
        before = {
            path: path.read_bytes()
            for path in (
                RAW / "fixture_0.jsonl",
                NORMALIZED / "fixture_0.jsonl",
                REPORT,
            )
        }
        capsys.readouterr()
    offline_pipeline(responses)

    assert run_pipeline.main() == 1
    result = summary(capsys)
    assert (
        result["status"],
        result["attempted"],
        result["succeeded"],
        result["failed"],
    ) == (status, len(responses), 0, len(responses))
    assert result["total_written"] == 0
    if preexisting:
        assert {path: path.read_bytes() for path in before} == before
    else:
        assert not RAW.exists()
        assert not NORMALIZED.exists()
        assert not REPORT.exists()


def populated_rss(region, count):
    regional_terms = {
        "north": ("railway junction", "river crossing"),
        "south": ("harbor pier", "coastal ferry"),
    }
    entries = []
    for number in range(count):
        shared = "recovery restored" if number % 2 else "dispatch review"
        entries.append(
            f"<item><title>{region} bulletin {number}</title>"
            f"<link>https://fixture.invalid/{region}/{number}</link>"
            f"<description>{shared} {regional_terms[region][number % 2]}</description>"
            "<pubDate>Mon, 07 Dec 2026 06:00:00 -0600</pubDate></item>"
        )
    return EMPTY.replace(
        b"</channel>", ("".join(entries) + "</channel>").encode("utf-8")
    )


def seed_baseline(regions=None):
    if regions is None:
        regions = {
            "north": (10, "breakwater outage disruption"),
            "south": (10, "breakwater outage disruption"),
        }
    partition = NORMALIZED.parent / "2026-11-30"
    partition.mkdir(parents=True)
    for index, region in enumerate(("north", "south")):
        if region not in regions:
            continue
        count, body = regions[region]
        source = f"fixture_{index}"
        rows = [
            {
                "source_id": source,
                "source_label": source,
                "region": region,
                "title": f"{region} baseline bulletin {number}",
                "url": f"https://fixture.invalid/{region}/baseline/{number}",
                "body_text": body,
                "published_at_utc": "2026-11-30T12:00:00+00:00",
            }
            for number in range(count)
        ]
        (partition / f"{source}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


def test_pipeline_produces_analysis_and_report_with_a_populated_baseline(
    offline_pipeline, capsys
):
    counts = {"north": 12, "south": 11}
    seed_baseline()
    offline_pipeline(
        {SOURCE_A: populated_rss("north", 12), SOURCE_B: populated_rss("south", 11)},
        regions={SOURCE_A: "north", SOURCE_B: "south"},
    )

    assert run_pipeline.main() == 0
    events = pipeline_events(capsys)
    collector = event_named(events, "collector_done")
    assert (collector["status"], collector["total_written"]) == ("ok", 23)
    for index, (region, count) in enumerate(counts.items()):
        source = f"fixture_{index}"
        raw_lines = (RAW / f"{source}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(raw_lines) == count
        rows = [
            json.loads(line)
            for line in (NORMALIZED / f"{source}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(rows) == count
        assert {(row["source_id"], row["region"]) for row in rows} == {(source, region)}
        assert {row["url"] for row in rows} == {
            f"https://fixture.invalid/{region}/{number}" for number in range(count)
        }
        assert {parsedate_to_datetime(row["published_at_utc"]) for row in rows} == {
            RealDateTime(2026, 12, 7, 12, tzinfo=timezone.utc)
        }

    # The report recomputes its own summaries; check analyzer output separately.
    drift, silence, sentiment = [
        event_named(events, name)
        for name in ("frequency_drift", "silence_detection", "sentiment_shift")
    ]
    for result in (drift, silence, sentiment):
        assert "error" not in result, result
        meta = result["meta"]
        assert (meta["docs_current"], meta["docs_baseline"]) == (23, 20)
        assert (meta["current_start"], meta["current_end"]) == ("2026-12-01", DAY)
        assert (meta["baseline_start"], meta["baseline_end"]) == (
            "2026-11-24",
            "2026-11-30",
        )

    assert "restored" in {row["term"] for row in drift["top_risers"]}
    assert "breakwater" in {row["term"] for row in silence["global_silence"]}
    assert sentiment["current"]["pos_rate"] > sentiment["baseline"]["pos_rate"]
    convergence = event_named(events, "topic_convergence")
    assert "error" not in convergence, convergence
    assert convergence["meta"]["docs_analyzed"] == 23
    assert {row["group"]: row["docs"] for row in convergence["group_stats"]} == counts
    assert len(convergence["pair_rank"]) == 1

    report = event_named(events, "weekly_report_written")
    assert (report["docs_current"], report["docs_baseline"]) == (23, 20)
    markdown = REPORT.read_text(encoding="utf-8")
    for expected in (
        "**Report window (UTC):** 2026-12-01 → 2026-12-07",
        "**Baseline window (UTC):** 2026-11-24 → 2026-11-30",
        "| Documents (current) | 23 |",
        "| Documents (baseline) | 20 |",
        "| fixture_0 | 12 |",
        "| fixture_1 | 11 |",
    ):
        assert expected in markdown


@pytest.mark.parametrize(
    ("south_response", "failed"),
    [(None, 1), (EMPTY, 0)],
    ids=["south-unavailable", "south-valid-empty"],
)
def test_report_distinguishes_partial_collection_from_valid_empty(
    offline_pipeline, capsys, south_response, failed
):
    seed_baseline({"south": (13, "breakwater outage disruption")})
    offline_pipeline(
        {SOURCE_A: HEALTHY, SOURCE_B: south_response},
        regions={SOURCE_A: "north", SOURCE_B: "south"},
    )

    assert run_pipeline.main() == 0
    events = pipeline_events(capsys)
    collector = event_named(events, "collector_done")
    assert (collector["attempted"], collector["succeeded"], collector["failed"]) == (
        2,
        2 - failed,
        failed,
    )
    report = event_named(events, "weekly_report_written")
    assert (report["docs_current"], report["docs_baseline"]) == (1, 13)

    markdown = REPORT.read_text(encoding="utf-8")
    # Both runs have the same observed silence candidate; only one has a known outage.
    assert "| breakwater | 13 |" in markdown
    if failed:
        assert "**Partial feed coverage (2026-12-07 UTC):**" in markdown
        assert "1 of 2 feed attempts failed (1 succeeded)" in markdown
        assert "missing coverage rather than a signal going quiet" in markdown
    else:
        assert "Partial feed coverage" not in markdown


def test_collector_cli_keeps_missing_registry_exit_code(tmp_path, capsys):
    missing = str(tmp_path / "missing.yaml")
    assert rss_collector.main(["--sources", missing]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "sources file not found" in captured.err


@pytest.mark.parametrize("partial", [True, False], ids=["partial", "total-outage"])
def test_oneshot_uses_runner_and_preview_retention(
    offline_pipeline, capsys, monkeypatch, partial
):
    """Exercise the template's configured stage commands without starting systemd."""
    import shlex
    import sys

    from hold import retention

    unit = (
        Path(__file__).resolve().parents[1]
        / "systemd"
        / "chaos-observatory.service.ini"
    ).read_text(encoding="utf-8")
    commands = [
        shlex.split(line.partition("=")[2])
        for line in unit.splitlines()
        if line.startswith("ExecStart=")
    ]
    assert "Type=oneshot" in unit.splitlines()
    assert [command[:2] for command in commands] == [
        ["/opt/chaos-observatory/.venv/bin/python", "run_pipeline.py"],
        ["/opt/chaos-observatory/.venv/bin/python", "hold/retention.py"],
    ]
    assert commands[0][2:] == []
    assert commands[1][2:] == [
        "--raw-dir", "data/raw", "--normalized-dir", "data/normalized",
        "--hold-days", "7", "--keep-days", "30",
    ]

    old = Path("data/raw/2020-01-01/old.jsonl")
    old.parent.mkdir(parents=True)
    old.write_text("{}\n", encoding="utf-8")
    offline_pipeline({SOURCE_A: HEALTHY if partial else None, SOURCE_B: None})
    entrypoints = {
        "run_pipeline.py": run_pipeline.main,
        "hold/retention.py": retention.main,
    }
    for _, script, *args in commands:
        monkeypatch.setattr(sys, "argv", [script, *args])
        code = entrypoints[script]()
        if code:
            break
    events = pipeline_events(capsys)
    assert code == (0 if partial else 1)
    assert old.read_text(encoding="utf-8") == "{}\n"
    if partial:
        assert "Partial feed coverage" in REPORT.read_text(encoding="utf-8")
        assert event_named(events, "retention_done")["mode"] == "dry_run"
    else:
        assert not REPORT.exists()
        assert not any(e.get("event") == "retention_start" for e in events)
