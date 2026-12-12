"""Benchmark contracts; public feeds are never requested by these tests."""

import copy
import json

import pytest

from benchmarks import analyze_ingestion_benchmark as analysis
from benchmarks import fixtures
from benchmarks import run_ingestion_benchmark as runner
from benchmarks.resources import process_resources


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    output = tmp_path_factory.mktemp("bench-parent") / "campaign"
    original = runner.sha256((runner.ROOT / "ingest/sources.yaml").read_bytes())
    assert (
        runner.main(
            [
                "--output",
                str(output),
                "--workload",
                "smoke",
                "--workers",
                "1",
                "2",
                "--repetitions",
                "1",
                "--warmups",
                "0",
                "--sleep",
                "0.01",
            ]
        )
        == 0
    )
    assert runner.sha256((runner.ROOT / "ingest/sources.yaml").read_bytes()) == original
    return json.loads((output / "campaign.json").read_text(encoding="utf-8"))


def test_real_http_smoke_campaign_preserves_data_and_logs(campaign):
    schema = json.loads(
        (runner.ROOT / "benchmarks/campaign.schema.json").read_text(encoding="utf-8")
    )
    assert set(schema["required"]) <= campaign.keys()
    for run in campaign["runs"]:
        assert set(schema["properties"]["runs"]["items"]["required"]) <= run.keys()
    assert len(campaign["runs"]) == 2
    assert campaign["feeds"] == 5
    assert campaign["distinct_configured_hostnames"] == 4
    integrity = campaign["integrity"]
    assert integrity["controlled_equivalence"] is True
    assert integrity["mismatches"] == []
    assert all(
        integrity[key] == 0
        for key in (
            "invalid_log_records",
            "worker_capacity_violations",
            "outstanding_limit_violations",
            "same_host_overlaps",
            "cooldown_violations",
            "expected_summary_discrepancies",
        )
    )
    for run in campaign["runs"]:
        assert run["collection"]["total_written"] == 3
        assert run["collection"]["failed"] == 2
        assert run["valid_empty_feeds"] == 1
        assert run["raw_canonical"]["files"][0]["rows"] == 3
        assert run["normalized_canonical"]["files"][0]["rows"] == 3
        assert run["http_audit"]["request_count"] == 5
        assert run["resource_method"]
        assert run["swap_count"] is None or run["swap_count"] >= 0


def test_canonical_hash_detects_order_and_content_changes(tmp_path):
    partition = tmp_path / "2026-12-11"
    partition.mkdir()
    path = partition / "source.jsonl"
    first = {
        "title": "first",
        "url": "https://example.invalid/first",
        "ingested_at_utc": "one",
    }
    second = {"title": "second", "url": "https://example.invalid/second"}
    path.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
    )
    reference = runner.canonical_files(tmp_path)
    first["ingested_at_utc"] = "two"
    path.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
    )
    assert runner.canonical_files(tmp_path) == reference
    path.write_text(
        json.dumps(second) + "\n" + json.dumps(first) + "\n", encoding="utf-8"
    )
    assert runner.canonical_files(tmp_path) != reference
    second["title"] = "changed"
    path.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
    )
    assert runner.canonical_files(tmp_path) != reference


def test_rotated_order_is_seeded_and_warmups_are_separate():
    order = runner.execution_order([1, 2, 4, 8], 5, 1, 42)
    assert order == runner.execution_order([1, 2, 4, 8], 5, 1, 42)
    assert len(order) == 24
    assert sum(run["warmup"] for run in order) == 4
    for worker in (1, 2, 4, 8):
        assert sum(run["workers"] == worker and not run["warmup"] for run in order) == 5
    assert len({order[index]["workers"] for index in (4, 8, 12, 16)}) == 4


def test_live_requires_explicit_opt_in(tmp_path):
    with pytest.raises(SystemExit) as error:
        runner.main(["--mode", "live", "--output", str(tmp_path / "live")])
    assert error.value.code == 2
    assert not (tmp_path / "live").exists()


@pytest.mark.parametrize(
    "url",
    [
        "https://user:secret@example.com/feed",
        "https://example.com/feed?password=secret",
    ],
)
def test_live_credentials_are_rejected_before_artifact_copy(tmp_path, url):
    registry = tmp_path / "private.yaml"
    registry.write_text(
        "sources:\n  - id: private\n    feeds:\n      - url: " + url + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "live"
    with pytest.raises(ValueError, match="credentials"):
        runner.main(
            [
                "--mode",
                "live",
                "--allow-live",
                "--sources",
                str(registry),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_live_access_denial_stops_without_retry(campaign, tmp_path, monkeypatch):
    calls = []

    def blocked(spec, directory, *_args):
        calls.append(spec)
        directory.mkdir()
        result = copy.deepcopy(campaign["runs"][0])
        result.update(spec)
        result["access_blocked"] = True
        return result

    monkeypatch.setattr(runner, "measure_run", blocked)
    output = tmp_path / "live"
    assert (
        runner.main(
            [
                "--mode",
                "live",
                "--allow-live",
                "--output",
                str(output),
                "--workers",
                "1",
                "2",
                "--repetitions",
                "3",
                "--warmups",
                "0",
            ]
        )
        == 1
    )
    assert len(calls) == 1
    recorded = json.loads((output / "campaign.json").read_text(encoding="utf-8"))
    assert "throttling" in recorded["stop_reason"]
    assert recorded["integrity"]["controlled_equivalence"] is None


def test_statistics_use_measured_runs_only(campaign):
    runs = copy.deepcopy(campaign["runs"])
    runs[0].update(workers=1, wall_seconds=10)
    runs[1].update(workers=2, wall_seconds=4)
    warmup = copy.deepcopy(runs[0])
    warmup.update(warmup=True, wall_seconds=1000)
    rows = analysis.summarize(runs + [warmup])
    assert rows[0]["median_seconds"] == 10
    assert rows[1]["runtime_reduction_percent"] == 60
    assert rows[1]["speedup"] == 2.5
    assert rows[0]["stdev_seconds"] is None


def test_invalid_log_lines_are_counted_not_repaired(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_text(
        '{"event":"one"}{"event":"two"}\n{"event":"three"}\n', encoding="utf-8"
    )
    events, invalid = runner.read_events(log)
    assert events == [{"event": "three"}]
    assert invalid == 1
    log.write_bytes(b'\xff\n{"event":"three"}\n')
    assert runner.read_events(log) == ([{"event": "three"}], 1)


def test_output_cannot_overwrite_existing_or_operational_data(tmp_path):
    with pytest.raises(FileExistsError):
        runner.prepare_output(tmp_path)
    with pytest.raises(ValueError, match="isolated"):
        runner.prepare_output(runner.ROOT / "data" / "benchmark")


def test_standard_fixture_limits_and_expected_health():
    feeds = fixtures.workload("standard")
    assert len(feeds) == 16
    assert len({feed.host for feed in feeds}) == 10
    assert all(
        len(fixtures.response_body(index, feed)) <= fixtures.MAX_RESPONSE_BYTES
        for index, feed in enumerate(feeds)
    )
    fixture = fixtures.FixtureServer()
    assert fixture.expected_summary() == {
        "status": "partial",
        "attempted": 16,
        "succeeded": 12,
        "failed": 4,
        "total_written": 75,
    }


def test_resource_metrics_have_provenance_and_explicit_unavailable_values():
    result = process_resources()
    assert result["resource_method"]
    for key in ("peak_rss_kib", "user_cpu_seconds", "system_cpu_seconds", "swap_count"):
        assert result[key] is None or result[key] >= 0


def test_equivalence_rejects_different_failures_or_records(campaign):
    runs = copy.deepcopy(campaign["runs"])
    runs[1]["raw_canonical"]["sha256"] = "changed"
    runs[1]["failed_feeds"] = []
    result = runner.integrity_check(runs, "controlled")
    assert result["controlled_equivalence"] is False
    assert {entry["field"] for entry in result["mismatches"]} == {
        "raw_canonical",
        "failed_feeds",
    }
