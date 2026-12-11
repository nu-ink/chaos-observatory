"""Same-day feed replay regressions for the deterministic pipeline."""

import json

from test_pipeline_source_health import (
    NORMALIZED,
    RAW,
    REPORT,
    SOURCE_A,
    SOURCE_B,
    event_named,
    offline_pipeline,
    pipeline_events,
    populated_rss,
    seed_baseline,
)

import run_pipeline
from ingest.normalize import normalize_file


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_same_day_replay_keeps_source_counts_and_admits_new_articles(
    offline_pipeline, capsys
):
    seed_baseline()
    regions = {SOURCE_A: "north", SOURCE_B: "south"}
    for run, north_count in enumerate((12, 12, 13), start=1):
        offline_pipeline(
            {
                SOURCE_A: populated_rss("north", north_count),
                SOURCE_B: populated_rss("south", 11),
            },
            regions=regions,
        )

        assert run_pipeline.main() == 0
        events = pipeline_events(capsys)
        collector = event_named(events, "collector_done")
        assert (collector["status"], collector["total_written"]) == (
            "ok",
            north_count + 11,
        )
        total = north_count + 11
        report = event_named(events, "weekly_report_written")
        assert (report["docs_current"], report["docs_baseline"]) == (total, 20)
        expected_counts = {"north": north_count, "south": 11}
        for index, (region, count) in enumerate(expected_counts.items()):
            source = f"fixture_{index}"
            # Raw records remain append-only, including repeated observations.
            raw_count = run * (12 if index == 0 else 11)
            if run == 3 and index == 0:
                raw_count += 1
            assert len(read_rows(RAW / f"{source}.jsonl")) == raw_count
            rows = read_rows(NORMALIZED / f"{source}.jsonl")
            assert [(row["source_id"], row["url"]) for row in rows] == [
                (source, f"https://fixture.invalid/{region}/{number}")
                for number in range(count)
            ]

        for name in ("frequency_drift", "silence_detection", "sentiment_shift"):
            result = event_named(events, name)["meta"]
            assert (result["docs_current"], result["docs_baseline"]) == (total, 20)
        convergence = event_named(events, "topic_convergence")
        assert {
            item["group"]: item["docs"] for item in convergence["group_stats"]
        } == expected_counts
        markdown = REPORT.read_text(encoding="utf-8")
        assert f"| Documents (current) | {total} |" in markdown
        assert f"| fixture_0 | {north_count} |" in markdown
        assert "| fixture_1 | 11 |" in markdown


def test_normalize_keeps_first_observation_and_does_not_guess_identity(tmp_path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "normalized.jsonl"
    url = "https://fixture.invalid/story"
    rows = [
        {
            "source_id": "north",
            "url": url,
            "title": "first",
            "ingested_at_utc": "earlier",
        },
        {
            "source_id": "north",
            "url": url,
            "title": "edited",
            "ingested_at_utc": "later",
        },
        {"source_id": "south", "url": url, "title": "other source"},
        {"source_id": "north", "url": url + "?edition=2", "title": "distinct URL"},
        {"source_id": "north", "title": "no URL"},
        {"source_id": "north", "title": "no URL"},
        {"url": url, "title": "no source"},
        {"url": url, "title": "no source"},
    ]
    blob = "".join(json.dumps(row) + "\n" for row in rows)
    raw.write_text(blob, encoding="utf-8")

    assert normalize_file(raw, out) == 7
    normalized = read_rows(out)
    assert [row["title"] for row in normalized] == [
        "first",
        "other source",
        "distinct URL",
        "no URL",
        "no URL",
        "no source",
        "no source",
    ]
    assert normalized[0]["ingested_at_utc"] == "earlier"
    assert raw.read_text(encoding="utf-8") == blob
