"""Autonomous campaigns reuse the Scout engine, locks and qualification gates."""

import configparser
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from chaos_observatory.scout.cli import main
from chaos_observatory.scout.config import Config
from chaos_observatory.scout.engine import Engine
from chaos_observatory.scout.models import Response, ScoutError
from chaos_observatory.scout.probation import assess_probation
from chaos_observatory.scout.registry import Registry

ROOT = Path(__file__).resolve().parents[2]


class TestScheduling:
    @pytest.mark.skipif(
        shutil.which("systemd-analyze") is None, reason="requires systemd host"
    )
    def test_systemd_verifies_inert_units(self, tmp_path):
        service = tmp_path / "scout.service"
        service.write_text(
            (ROOT / "systemd/scout.service")
            .read_text()
            .replace(
                "/opt/chaos-observatory/current/.venv/bin/python", "/usr/bin/true", 1
            ),
            encoding="utf-8",
        )
        timer = tmp_path / "scout.timer"
        timer.write_bytes((ROOT / "systemd/scout.timer").read_bytes())
        subprocess.run(
            ["systemd-analyze", "verify", "--man=no", str(service), str(timer)],
            check=True,
            capture_output=True,
        )

    def test_timer(self):
        unit = configparser.ConfigParser(interpolation=None)
        unit.read(ROOT / "systemd/scout.timer")
        assert unit["Timer"]["OnCalendar"] == "*-*-* 00/2:00:00 UTC"
        assert unit["Timer"].getboolean("Persistent")
        assert unit["Timer"]["AccuracySec"] == "1min"
        assert unit["Timer"]["RandomizedDelaySec"] == "0"
        assert unit["Timer"]["Unit"] == "scout.service"
        assert unit["Install"]["WantedBy"] == "timers.target"
        assert not any(
            key.startswith("on") and key != "oncalendar" for key in unit["Timer"]
        )

    def test_service_identity_paths_and_hardening(self):
        unit = configparser.ConfigParser(interpolation=None, strict=False)
        unit.read(ROOT / "systemd/scout.service")
        service = unit["Service"]
        assert service["Type"] == "oneshot"
        assert service["User"] == service["Group"] == "chaos-scout"
        assert service["WorkingDirectory"] == "/opt/chaos-observatory/current"
        command = service["ExecStart"]
        for value in (
            "/current/.venv/bin/python",
            "scout run",
            "--operational",
            "/etc/chaos/scout.yaml",
            "/var/lib/chaos-scout",
            "/etc/chaos/reviewed-scout-seeds.yaml",
            "--allow-live",
        ):
            assert value in command
        assert "--campaign-id" not in command
        assert service["TimeoutStartSec"] == "45min"
        assert service["TimeoutStopSec"] == "60s"
        assert service["Restart"] == "no"
        assert service["UMask"] == "0027"
        assert service["ProtectSystem"] == "strict"
        assert service["ReadWritePaths"] == "/var/lib/chaos-scout"
        assert service["CapabilityBoundingSet"] == ""
        for key in (
            "NoNewPrivileges",
            "PrivateTmp",
            "ProtectHome",
            "PrivateDevices",
            "ProtectKernelTunables",
            "ProtectKernelModules",
            "ProtectControlGroups",
            "RestrictSUIDSGID",
            "LockPersonality",
        ):
            assert service.getboolean(key)
        assert not unit.has_section("Install")

    @pytest.mark.skipif(
        shutil.which("systemd-analyze") is None, reason="requires systemd host"
    )
    def test_actual_calendar_has_thirteen_two_hour_triggers(self):
        import re
        from datetime import datetime

        output = subprocess.check_output(
            [
                "systemd-analyze",
                "calendar",
                "--base-time=2026-12-22 23:59:59 UTC",
                "--iterations=13",
                "*-*-* 00/2:00:00 UTC",
            ],
            text=True,
            env={**os.environ, "TZ": "UTC"},
        )
        stamps = re.findall(
            r"(?:Next elapse|Iteration #\d+):\s+\w+ (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) UTC",
            output,
        )
        times = [datetime.fromisoformat(value) for value in stamps]
        assert len(times) == 13
        assert [value.hour for value in times[:12]] == list(range(0, 24, 2))
        assert all((b - a).total_seconds() == 7200 for a, b in zip(times, times[1:]))


@pytest.fixture
def operational_files(tmp_path, demo_path):
    config = tmp_path / "scout.yaml"
    registry = tmp_path / "sources.yaml"
    registry.write_text("sources: []\n", encoding="utf-8")
    config.write_text(
        yaml.safe_dump(
            {
                "approved_domains": ["publisher.fixture.invalid"],
                "source_registry": str(registry),
            }
        ),
        encoding="utf-8",
    )
    seeds = tmp_path / "seeds.yaml"
    seeds.write_text(
        yaml.safe_dump(
            [
                {
                    "url": "https://publisher.fixture.invalid/",
                    "kind": "page",
                    "approved": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    return config, seeds, tmp_path / "workspace"


class TestConfiguration:
    def test_valid_preflight_does_not_initialize_database(self, operational_files):
        from chaos_observatory.scout.operations import check_inputs

        config, seeds, workspace = operational_files
        loaded, reviewed = check_inputs(config, seeds, workspace)
        assert len(reviewed) == 1 and loaded["workers"] == 4
        assert not loaded.path("database").exists()

    @pytest.mark.parametrize(
        "seed",
        [
            [],
            None,
            [{"url": "https://other.invalid/", "kind": "page", "approved": True}],
            [
                {
                    "url": "https://sub.publisher.fixture.invalid/",
                    "kind": "page",
                    "approved": True,
                }
            ],
            [
                {
                    "url": "https://publisher.fixture.invalid/feed",
                    "kind": "feed",
                    "approved": True,
                }
            ],
            [
                {
                    "url": "https://publisher.fixture.invalid/",
                    "kind": "page",
                    "approved": False,
                }
            ],
            [{"url": "file:///feed", "kind": "page", "approved": True}],
        ],
    )
    def test_invalid_or_unapproved_seeds(self, operational_files, seed):
        from chaos_observatory.scout.operations import check_inputs

        config, seeds, workspace = operational_files
        seeds.write_text(yaml.safe_dump(seed), encoding="utf-8")
        with pytest.raises(ScoutError):
            check_inputs(config, seeds, workspace)
        assert not workspace.exists()

    @pytest.mark.parametrize(
        "values",
        [
            {"workers": 0},
            {"invented_limit": 1},
            {"database": "storage/production.db"},
            {"reports": "/outside/scout"},
            {"probation": {"days": 1}},
            {"probation": {"minimum_interval_hours": 1}},
            {"probation": {"minimum_distinct_dates": 1}},
            {"probation": {"minimum_identity_coverage": 0.1}},
        ],
    )
    def test_bad_config(self, operational_files, values):
        from chaos_observatory.scout.operations import check_inputs

        config, seeds, workspace = operational_files
        current = yaml.safe_load(config.read_text(encoding="utf-8"))
        current.update(values)
        config.write_text(yaml.safe_dump(current), encoding="utf-8")
        with pytest.raises(ScoutError):
            check_inputs(config, seeds, workspace)

    @pytest.mark.parametrize("missing", ["config", "seeds"])
    def test_missing_files(self, operational_files, missing):
        from chaos_observatory.scout.operations import check_inputs

        config, seeds, workspace = operational_files
        (config if missing == "config" else seeds).unlink()
        with pytest.raises((ScoutError, OSError)):
            check_inputs(config, seeds, workspace)


class TestCampaigns:
    @pytest.mark.parametrize("decision", ["REJECTED", "SUSPENDED", "QUARANTINED"])
    def test_operational_campaign_preserves_human_hold(
        self, config, demo_path, clock, decision
    ):
        from chaos_observatory.scout.discovery import load_seeds
        from chaos_observatory.scout.engine import FixtureFetcher

        seeds = load_seeds(demo_path / "seeds.json")
        engine = Engine(
            config, fetcher=FixtureFetcher(demo_path, config), now=clock.now
        )
        engine.campaign("run", seeds=seeds, operational=True)
        store = Registry(config.path("database"))
        row = next(
            row for row in store.candidates() if row.latest_validation.get("valid")
        )
        store.review(row.candidate_id, decision, "human", "reviewed hold", clock.now())
        before = store.history(row.candidate_id)
        store.close()
        engine.campaign("run", seeds=seeds, operational=True)
        store = Registry(config.path("database"), readonly=True)
        try:
            assert store.get(row.candidate_id).lifecycle_status == decision
            assert store.history(row.candidate_id) == before
        finally:
            store.close()

    def test_operational_cli_persists_unique_campaigns_and_counts(
        self, operational_files, demo_path, capsys, monkeypatch
    ):
        config, seeds, workspace = operational_files
        monkeypatch.setenv("CHAOS_DEPLOYMENT_COMMIT", "a" * 40)
        registry_bytes = (config.parent / "sources.yaml").read_bytes()
        for index in range(2):
            code = main(
                [
                    "run",
                    "--operational",
                    "--config",
                    str(config),
                    "--workspace",
                    str(workspace),
                    "--seed-file",
                    str(seeds),
                    "--fixture-dir",
                    str(demo_path),
                ]
            )
            assert code == 2  # Demo has three valid feeds and one malformed candidate.
            output = json.loads(capsys.readouterr().out)
            campaign = output["campaign"]
            assert campaign["status"] == "PARTIAL"
            assert campaign["summary"]["new_candidates"] == (4 if index == 0 else 0)
            assert campaign["summary"]["validations_succeeded"] == 3
            assert campaign["summary"]["validation_failures"] == 1
            assert campaign["summary"]["deployment_commit"] == "a" * 40
            assert campaign["summary"]["hostname"]
            assert campaign["summary"]["duration_seconds"] >= 0
            assert output["registry_totals"]["candidates"] == 4
        store = Registry(Config(workspace=workspace).path("database"), readonly=True)
        try:
            assert len({row["campaign_id"] for row in store.campaigns()}) == 2
            assert len(store.candidates()) == 4
            assert all(
                len(store.history(row.candidate_id)) == 2 for row in store.candidates()
            )
            assert all(row.lifecycle_status != "APPROVED" for row in store.candidates())
            assert (
                store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            )
        finally:
            store.close()
        assert (config.parent / "sources.yaml").read_bytes() == registry_bytes

    @pytest.mark.parametrize(
        "reason,expected",
        [
            ("dns_failure", "FAILED"),
            ("retrieval_failure", "FAILED"),
            ("request_budget_exhausted", "DEFERRED"),
            ("host_rate_limited", "DEFERRED"),
        ],
    )
    def test_outage_outcome_and_recovery(self, config, clock, rss, reason, expected):
        class Source:
            requests = 0
            fail = True

            def fetch(self, url, **kwargs):
                self.requests += 1
                if self.fail:
                    raise ScoutError(reason)
                return Response(url, 200, {"content-type": "application/rss+xml"}, rss)

        source = Source()
        engine = Engine(config, fetcher=source, now=clock.now, fixture_mode=True)
        seeds = [
            {
                "url": "https://publisher.fixture.invalid/",
                "kind": "page",
                "approved": True,
            }
        ]
        first = engine.campaign("run", seeds=seeds, operational=True)
        source.fail = False
        second = engine.campaign("run", seeds=seeds, operational=True)
        store = Registry(config.path("database"), readonly=True)
        try:
            rows = {row["campaign_id"]: row for row in store.campaigns()}
            assert first != second
            assert rows[first]["status"] == expected
            assert rows[second]["status"] == "COMPLETE"
            assert rows[second]["summary"]["requests"] == 2
        finally:
            store.close()

    def test_zero_candidates_is_complete(self, config, clock):
        class EmptyPage:
            requests = 0

            def fetch(self, url, **kwargs):
                self.requests += 1
                return Response(
                    url, 200, {"content-type": "text/html"}, b"<html>No feeds</html>"
                )

        campaign = Engine(config, fetcher=EmptyPage(), now=clock.now).campaign(
            "run",
            seeds=[{"url": "https://publisher.fixture.invalid/", "approved": True}],
            operational=True,
        )
        store = Registry(config.path("database"), readonly=True)
        try:
            assert store.campaigns()[0]["campaign_id"] == campaign
            assert store.campaigns()[0]["status"] == "COMPLETE"
        finally:
            store.close()

    def test_lock_contention_is_logged(self, operational_files, demo_path, capsys):
        config, seeds, workspace = operational_files
        store = Registry(Config(workspace=workspace).path("database"))
        try:
            with store.campaign_lock():
                assert (
                    main(
                        [
                            "run",
                            "--operational",
                            "--config",
                            str(config),
                            "--workspace",
                            str(workspace),
                            "--seed-file",
                            str(seeds),
                            "--fixture-dir",
                            str(demo_path),
                        ]
                    )
                    == 75
                )
            assert "campaign_already_running" in capsys.readouterr().err
        finally:
            store.close()


class TestPersistence:
    def test_sqlite_backup_preserves_committed_wal_and_refuses_overwrite(
        self, registry, discovered, tmp_path
    ):
        from chaos_observatory.scout.operations import backup_database

        destination = tmp_path / "backup.db"
        backup_database(registry.path, destination)
        restored = Registry(destination, readonly=True)
        try:
            assert restored.get(discovered.candidate_id) == discovered
            assert (
                restored.connection.execute("PRAGMA integrity_check").fetchone()[0]
                == "ok"
            )
        finally:
            restored.close()
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        with pytest.raises((ScoutError, OSError)):
            backup_database(registry.path, destination)
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest

    def test_lock_releases_after_process_termination(self, config, tmp_path):
        ready = tmp_path / "ready"
        script = """import pathlib, sys, time
from chaos_observatory.scout.registry import Registry
from chaos_observatory.scout.config import Config
from chaos_observatory.scout.models import utc_now
store = Registry(pathlib.Path(sys.argv[1]))
with store.campaign_lock():
    store.start_campaign('killed', utc_now(), Config(workspace=pathlib.Path(sys.argv[3])))
    pathlib.Path(sys.argv[2]).write_text('ready')
    time.sleep(30)
"""
        import time

        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                str(config.path("database")),
                str(ready),
                str(config.workspace),
            ]
        )
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists()
        finally:
            process.kill()
            process.wait(timeout=10)
        store = Registry(config.path("database"))
        try:
            from chaos_observatory.scout.models import utc_now

            with store.campaign_lock():
                store.start_campaign("recovered", utc_now(), config)
            assert (
                next(r for r in store.campaigns() if r["campaign_id"] == "killed")[
                    "status"
                ]
                == "INTERRUPTED"
            )
            assert (
                store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            )
        finally:
            store.close()


class TestNetworkOperations:
    @pytest.mark.parametrize(
        "mode,status,requests",
        [
            ("dns", "FAILED", 3),
            ("timeout", "FAILED", 4),
            ("429", "DEFERRED", 2),
            ("500", "FAILED", 4),
            ("redirect", "COMPLETE", 4),
            ("off_policy_redirect", "FAILED", 2),
            ("request_budget", "DEFERRED", 2),
            ("candidate_budget", "DEFERRED", 3),
        ],
    )
    def test_real_transport_policy_and_campaign_outcome(
        self, config, clock, rss, mode, status, requests
    ):
        import socket

        from chaos_observatory.scout.fetcher import Fetcher

        values = {"per_host_cooldown_seconds": 0}
        if mode == "request_budget":
            values["max_requests_per_campaign"] = 2
        if mode == "candidate_budget":
            values["max_candidates_per_campaign"] = 1
        configured = Config(values, workspace=config.workspace)

        def resolver(host, port, **kwargs):
            if mode == "dns":
                raise OSError("synthetic DNS failure")
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
            ]

        def transport(url, headers, addresses, cfg):
            if url.endswith("robots.txt"):
                return Response(url, 404, {}, b"")
            if url.endswith("/directory"):
                if mode == "timeout":
                    raise TimeoutError("synthetic timeout")
                if mode in {"429", "500"}:
                    return Response(
                        url,
                        int(mode),
                        {"retry-after": "60"} if mode == "429" else {},
                        b"",
                    )
                if mode in {"redirect", "off_policy_redirect"}:
                    target = (
                        "https://sub.publisher.invalid/final"
                        if mode == "off_policy_redirect"
                        else "/final"
                    )
                    return Response(url, 301, {"location": target}, b"")
            if url.endswith(("/directory", "/final")):
                return Response(
                    url,
                    200,
                    {"content-type": "text/html"},
                    (
                        b'<link rel="alternate" type="application/rss+xml" href="/one"><a href="/two.rss">RSS</a>'
                        if mode == "candidate_budget"
                        else b'<a href="/one.rss">RSS</a>'
                    ),
                )
            return Response(url, 200, {"content-type": "application/rss+xml"}, rss)

        fetcher = Fetcher(
            configured,
            allow_live=True,
            approved_domains={"publisher.invalid"},
            resolver=resolver,
            transport=transport,
            clock=clock.monotonic,
            pause=clock.pause,
            now=clock.now,
        )
        identifier = Engine(
            configured, fetcher=fetcher, now=clock.now, fixture_mode=True
        ).campaign(
            "run",
            seeds=[{"url": "https://publisher.invalid/directory", "approved": True}],
            operational=True,
        )
        store = Registry(configured.path("database"), readonly=True)
        try:
            campaign = next(
                row for row in store.campaigns() if row["campaign_id"] == identifier
            )
            assert campaign["status"] == status
            assert campaign["summary"]["requests"] == requests
            assert all(row.lifecycle_status != "APPROVED" for row in store.candidates())
        finally:
            store.close()


class TestProbation:
    @pytest.mark.parametrize(
        "days,eligible", [(1, False), (10, False), (14, False), (15, True)]
    )
    def test_two_hour_cadence_retains_elapsed_day_gates(
        self, config, clock, days, eligible
    ):
        from datetime import timedelta

        history = [
            {
                "checked_at_utc": (clock.now() + timedelta(hours=2 * n)).isoformat(),
                "origin": "live",
                "success": True,
            }
            for n in range(days * 12)
        ]
        now = clock.now() + timedelta(hours=2 * (days * 12 - 1))
        result = assess_probation(
            history + history,
            {"identity_coverage": 1, "timestamp_coverage": 1},
            config,
            now,
        )
        assert result["eligible"] is eligible
        assert result["independent_observations"] == days
        assert result["distinct_observation_dates"] == days
        assert result["observed_span_days"] == days - 1
        if days == 1:
            assert "insufficient_independent_observations" in result["reason_codes"]

    def test_fixture_history_never_qualifies(self, config, clock):
        from datetime import timedelta

        history = [
            {
                "checked_at_utc": (clock.now() + timedelta(days=n)).isoformat(),
                "origin": "offline_fixture",
                "success": True,
            }
            for n in range(30)
        ]
        result = assess_probation(
            history,
            {"identity_coverage": 1, "timestamp_coverage": 1},
            config,
            clock.now() + timedelta(days=30),
        )
        assert not result["eligible"] and result["independent_observations"] == 0
