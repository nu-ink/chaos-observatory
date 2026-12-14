"""Durable history, interrupted campaigns, isolated CLI and human review exports."""

import hashlib
import json
import sqlite3
from datetime import timedelta

import pytest

from chaos_observatory.scout.cli import main
from chaos_observatory.scout.discovery import candidate, load_seeds
from chaos_observatory.scout.engine import Engine, FixtureFetcher
from chaos_observatory.scout.models import ScoutError
from chaos_observatory.scout.registry import Registry
from chaos_observatory.scout.reporting import (
    build_report,
    export_candidates,
    markdown,
    protect_output,
    write_report,
)
from chaos_observatory.scout.validation import inspect_feed


def test_transaction_rollback_including_nested_public_calls(registry, clock):
    value = candidate(
        "https://public.example/feed", "test", "https://public.example/", clock.now()
    )
    with pytest.raises(RuntimeError):
        with registry.transaction():
            registry.discover(value)
            raise RuntimeError("rollback")
    assert registry.candidates() == []
    assert (
        registry.connection.execute("SELECT count(*) FROM publishers").fetchone()[0]
        == 0
    )


def test_candidate_and_observation_idempotence_preserve_history(
    registry, discovered, response, config, clock
):
    registry.discover(
        candidate(discovered.feed_url, "opml", discovered.feed_url, clock.now())
    )
    assert len(registry.candidates()) == 1
    measured = inspect_feed(response, config, clock.now())
    assert registry.record_observation(
        discovered.candidate_id, "one", clock.now(), measured, origin="offline_fixture"
    )
    assert not registry.record_observation(
        discovered.candidate_id, "one", clock.now(), measured, origin="offline_fixture"
    )
    registry.record_observation(
        discovered.candidate_id,
        "two",
        clock.now() + timedelta(days=1),
        measured,
        origin="offline_fixture",
    )
    assert len(registry.history(discovered.candidate_id)) == 2
    assert registry.get(discovered.candidate_id).successful_checks == 2
    assert len(registry.documents()) == 3
    assert (
        registry.connection.execute("SELECT count(*) FROM provenance").fetchone()[0]
        == 2
    )


def test_schema_version_guard_and_non_scout_database_protection(tmp_path):
    path = tmp_path / "future.db"
    value = Registry(path)
    value.connection.execute("PRAGMA user_version=99")
    value.close()
    before = path.read_bytes()
    with pytest.raises(ScoutError, match="unsupported_database_version"):
        Registry(path)
    assert path.read_bytes() == before
    production = tmp_path / "production.db"
    with sqlite3.connect(production) as connection:
        connection.execute("CREATE TABLE production(value TEXT)")
        connection.execute("INSERT INTO production VALUES('preserve')")
    before = production.read_bytes()
    with pytest.raises(ScoutError, match="not_a_scout_database"):
        Registry(production)
    assert production.read_bytes() == before


def test_nonoverlap_and_interrupted_campaign_recovery(config, clock):
    first, second = Registry(config.path("database")), Registry(config.path("database"))
    try:
        with first.campaign_lock():
            first.start_campaign("interrupted", clock.now(), config)
            with pytest.raises(ScoutError, match="campaign_already_running"):
                with second.campaign_lock():
                    raise AssertionError("overlap admitted")
        with second.campaign_lock():
            assert second.start_campaign("new", clock.now(), config)
        campaigns = {row["campaign_id"]: row for row in second.campaigns()}
        assert campaigns["interrupted"]["status"] == "INTERRUPTED"
        assert campaigns["new"]["status"] == "RUNNING"
    finally:
        second.close()
        first.close()


def test_discovery_cannot_bypass_approval(registry, discovered):
    discovered.lifecycle_status = "APPROVED"
    with pytest.raises(ScoutError, match="discovery_cannot_set_lifecycle"):
        registry.discover(discovered)


def test_complete_offline_campaign_repeat_and_readonly_reporting(
    config, demo_path, clock
):
    before = hashlib.sha256(config.path("source_registry").read_bytes()).hexdigest()
    fetcher = FixtureFetcher(demo_path, config)
    engine = Engine(config, fetcher=fetcher, now=clock.now)
    seeds = load_seeds(demo_path / "seeds.json")
    campaign = engine.campaign("run", seeds=seeds, campaign_id="offline-fixed")
    requests = fetcher.requests
    registry = Registry(config.path("database"), readonly=True)
    try:
        report = build_report(registry, config, campaign_id=campaign)
        paths = write_report(report, config)
        rendered = [path.read_bytes() for path in paths]
        assert report["registry_totals"]["candidates"] == 4
        assert report["registry_totals"]["valid"] == 3
        assert report["registry_totals"]["unscored"] == 4
        assert report["campaign"]["status"] == "PARTIAL"
        assert all(
            row["origin"] == "offline_fixture"
            for candidate_row in registry.candidates()
            for row in registry.history(candidate_row.candidate_id)
        )
        assert all("boilerplate" not in document for document in registry.documents())
    finally:
        registry.close()
    assert engine.campaign("run", seeds=seeds, campaign_id="offline-fixed") == campaign
    assert fetcher.requests == requests
    registry = Registry(config.path("database"), readonly=True)
    try:
        assert [
            path.read_bytes()
            for path in write_report(
                build_report(registry, config, campaign_id=campaign), config
            )
        ] == rendered
    finally:
        registry.close()
    assert (
        hashlib.sha256(config.path("source_registry").read_bytes()).hexdigest()
        == before
    )


def test_conditional_cache_validators_survive_304_cycles(
    config, discovered, registry, response, clock
):
    registry.close()
    calls = []

    class Source:
        requests = 0

        def fetch(self, url, *, headers=None, **kwargs):
            self.requests += 1
            calls.append(headers)
            if self.requests == 1:
                return type(response)(
                    url,
                    200,
                    {**response.headers, "etag": "tag", "last-modified": "date"},
                    response.body,
                )
            return type(response)(url, 304, {}, b"")

    engine = Engine(config, fetcher=Source(), now=clock.now)
    for index in range(3):
        engine.campaign("validate", campaign_id=f"condition-{index}")
        clock.pause(86400)
    assert calls[1] == calls[2] == {"If-None-Match": "tag", "If-Modified-Since": "date"}
    reopened = Registry(config.path("database"), readonly=True)
    try:
        assert reopened.get(discovered.candidate_id).successful_checks == 3
        assert len(reopened.documents()) == 3
    finally:
        reopened.close()


def test_reports_redact_query_values_and_escape_untrusted_titles(
    registry, discovered, config, clock
):
    discovered.feed_url += "?secret=do-not-print"
    discovered.discovery_provenance = [{"method": "test", "seed": discovered.feed_url}]
    discovered.feed_title = "![external image](https://example.invalid/pixel) <script>"
    with registry.transaction():
        registry._save(discovered)
    report = build_report(registry, config)
    assert "do-not-print" not in json.dumps(report)
    exported = export_candidates(registry.candidates())
    assert "do-not-print" not in exported
    assert "![external image]" not in markdown(report)


def test_csv_formula_injection_is_escaped(discovered):
    discovered.publisher_name = "=1+1"
    body = export_candidates([discovered], "csv")
    assert "'=1+1" in body


def test_output_guard_protects_production_paths(config):
    for path in (
        config.path("source_registry"),
        config.workspace / "data/raw/input.jsonl",
        config.workspace / "reports/day/weekly_report.md",
    ):
        with pytest.raises(ScoutError):
            protect_output(path, config)


def test_cli_network_refusal_is_nonfatal_to_existing_pipeline(tmp_path, capsys):
    assert main(["validate", "--workspace", str(tmp_path)]) == 1
    assert "live_access_requires_allow_live" in capsys.readouterr().err
    assert not (tmp_path / "data/scout/scout.db").exists()


def test_cli_demo_status_exports_reports_and_no_false_approval(tmp_path, capsys):
    base = ["--workspace", str(tmp_path)]
    assert main([*base, "demo", "--campaign-id", "demo-cli"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["registry_totals"]["candidates"] == 4
    assert main(["status", *base]) == 0
    capsys.readouterr()
    assert main(["recommend", *base]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["export", *base, "--format", "csv"]) == 0
    assert "candidate_id" in capsys.readouterr().out
    registry = Registry(tmp_path / "data/scout/scout.db", readonly=True)
    try:
        identifier = next(
            row.candidate_id
            for row in registry.candidates()
            if row.lifecycle_status == "PROBATION"
        )
    finally:
        registry.close()
    assert (
        main(
            [
                "review",
                *base,
                "--candidate-id",
                identifier,
                "--decision",
                "APPROVED",
                "--reviewer",
                "human",
                "--reason",
                "cannot approve fixture evidence",
                "--exception",
                "still not live",
            ]
        )
        == 1
    )
    assert "mandatory_approval_gate_failed" in capsys.readouterr().err
    assert main(["report", *base, "--campaign-id", "demo-cli"]) == 0
    assert len(json.loads(capsys.readouterr().out)["reports"]) == 2


def test_cli_offline_import_and_classification_provenance(tmp_path, capsys):
    assert (
        main(
            [
                "discover",
                "--workspace",
                str(tmp_path),
                "--url",
                "https://public.example/feed",
                "--campaign-id",
                "import",
            ]
        )
        == 0
    )
    capsys.readouterr()
    registry = Registry(tmp_path / "data/scout/scout.db", readonly=True)
    try:
        identifier = registry.candidates()[0].candidate_id
    finally:
        registry.close()
    assert (
        main(
            [
                "classify",
                "--workspace",
                str(tmp_path),
                "--candidate-id",
                identifier,
                "--field",
                "region",
                "--value",
                "documented-region",
                "--provenance",
                "human-supplied evidence",
                "--reviewer",
                "human",
                "--reason",
                "research classification",
            ]
        )
        == 0
    )
    classified = json.loads(capsys.readouterr().out)
    assert classified["region"] == "documented-region"
    assert classified["classifications"]["region"]["reviewer"] == "human"
    assert classified["recommendation"] == "UNSCORED"
