"""Deployment transactions operate on isolated trees and injected commands."""

import hashlib
import importlib.util
import io
import json
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def deployment():
    spec = importlib.util.spec_from_file_location(
        "scout_deployment", ROOT / "scripts/scout_deployment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact(tmp_path, members=None):
    members = members or {"application.py": b"print('scout')\n"}
    manifest = {
        "commit": "a" * 40,
        "files": {
            name: hashlib.sha256(body).hexdigest() for name, body in members.items()
        },
    }
    archive = tmp_path / "release.tar"
    with tarfile.open(archive, "w") as bundle:
        for name, body in {
            **members,
            "RELEASE-MANIFEST.json": json.dumps(manifest).encode(),
        }.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(body)
            bundle.addfile(entry, io.BytesIO(body))
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


class TestDeployment:
    @pytest.mark.parametrize(
        "name,included",
        [
            ("storage/chaos.db", False),
            ("storage/scout.db-wal", False),
            ("ingest/private.key", False),
            ("config/unreviewed.yaml", False),
            ("systemd/chaos-observatory.service.ini", False),
            ("storage/schema.sql", True),
            ("chaos_observatory/scout/engine.py", True),
            ("chaos_observatory/scout/demo/publisher.html", True),
            ("config/reviewed-scout-seeds.example.yaml", True),
        ],
    )
    def test_release_inventory_excludes_runtime_and_unrelated_configuration(
        self, name, included
    ):
        assert deployment().release_member(name) is included

    @pytest.mark.parametrize("conflict", ["timer", "cron", None])
    def test_competing_scheduler_fails_closed(self, tmp_path, monkeypatch, conflict):
        module = deployment()
        layout = module.Layout(tmp_path / "root")
        cron = layout.path("etc/cron.d/scout")
        cron.parent.mkdir(parents=True)
        cron.write_text(
            "0 * * * * chaos-scout python -m chaos_observatory.scout run\n"
            if conflict == "cron"
            else "# no Scout schedule\n"
        )
        units = (
            "other-scout.timer enabled\n"
            if conflict == "timer"
            else "scout.timer enabled\nscout.service static\n"
        )
        monkeypatch.setattr(
            module, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=units)
        )
        if conflict:
            with pytest.raises(ValueError):
                module.check_schedulers(layout)
        else:
            module.check_schedulers(layout)

    @pytest.mark.skipif(os.name == "nt", reason="requires Linux release symlinks")
    @pytest.mark.parametrize("running", [False, True])
    def test_full_rollback_preserves_database_and_restores_timer(
        self, tmp_path, monkeypatch, running
    ):
        module = deployment()
        layout = module.Layout(tmp_path / "root")
        releases = layout.path("opt/chaos-observatory/releases")
        old, new = releases / ("a" * 40), releases / ("b" * 40)
        old.mkdir(parents=True)
        new.mkdir()
        current = layout.path("opt/chaos-observatory/current")
        current.symlink_to(new)
        config = layout.path("etc/chaos/scout.yaml")
        config.parent.mkdir(parents=True)
        config.write_text("previous reviewed config")
        snapshot = tmp_path / "snapshot"
        module.save_files(layout, snapshot)
        (snapshot / "state.json").write_text(
            json.dumps({"previous": "a" * 40, "active": True, "enabled": True})
        )
        config.write_text("new config")
        database = layout.path("var/lib/chaos-scout/data/scout/scout.db")
        database.parent.mkdir(parents=True)
        database.write_bytes(b"newest evidence")
        calls = []

        def run(*args, **kwargs):
            calls.append(tuple(str(value) for value in args))
            return SimpleNamespace(
                returncode=0, stdout="activating\n" if running else "inactive\n"
            )

        monkeypatch.setattr(module, "run", run)
        if running:
            with pytest.raises(ValueError, match="active campaign"):
                module.rollback(layout, snapshot)
            assert current.resolve() == new
        module.rollback(layout, snapshot, stop_active=running)
        assert current.resolve() == old
        assert config.read_text() == "previous reviewed config"
        assert database.read_bytes() == b"newest evidence"
        assert calls[-2:] == [
            ("systemctl", "enable", "scout.timer"),
            ("systemctl", "start", "scout.timer"),
        ]
        assert (
            ("systemctl", "stop", "scout.service") in calls
            if running
            else ("systemctl", "stop", "scout.service") not in calls
        )
        assert any(call[0] == "runuser" and "status" in call for call in calls)

    @pytest.mark.parametrize(
        "state,expected",
        [
            ("activating", True),
            ("active", True),
            ("deactivating", True),
            ("inactive", False),
            ("failed", False),
        ],
    )
    def test_oneshot_starting_is_an_active_campaign(self, monkeypatch, state, expected):
        module = deployment()
        monkeypatch.setattr(
            module,
            "run",
            lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=state + "\n"),
        )
        assert module.active() is expected

    def test_parent_symlink_configuration_is_refused(self, tmp_path):
        module = deployment()
        layout = module.Layout(tmp_path / "root")
        parent = layout.path("etc/chaos")
        parent.parent.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "scout.yaml").write_text("protected")
        try:
            parent.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("symlink creation unavailable on this host")
        with pytest.raises(ValueError):
            module.save_files(layout, tmp_path / "snapshot")

    def test_verified_extraction_and_digest(self, tmp_path):
        module = deployment()
        archive, digest = artifact(tmp_path)
        target = tmp_path / "release"
        module.extract_release(archive, digest, "a" * 40, target)
        assert (target / "application.py").read_bytes() == b"print('scout')\n"
        with pytest.raises((ValueError, FileExistsError)):
            module.extract_release(archive, digest, "a" * 40, target)

    @pytest.mark.parametrize("problem", ["digest", "commit", "traversal", "absolute"])
    def test_artifact_failures_leave_no_release(self, tmp_path, problem):
        module = deployment()
        members = (
            {"../escape": b"bad"}
            if problem == "traversal"
            else {"/escape": b"bad"} if problem == "absolute" else None
        )
        archive, digest = artifact(tmp_path, members)
        target = tmp_path / "release"
        with pytest.raises(ValueError):
            module.extract_release(
                archive,
                "0" * 64 if problem == "digest" else digest,
                "b" * 40 if problem == "commit" else "a" * 40,
                target,
            )
        assert not target.exists()
        assert not (tmp_path / "escape").exists()

    def test_rollback_files_preserve_newer_database(self, tmp_path):
        module = deployment()
        layout = module.Layout(tmp_path / "root")
        config = layout.path("etc/chaos/scout.yaml")
        config.parent.mkdir(parents=True)
        config.write_text("old config")
        snapshot = tmp_path / "snapshot"
        module.save_files(layout, snapshot)
        config.write_text("new config")
        database = layout.path("var/lib/chaos-scout/data/scout/scout.db")
        database.parent.mkdir(parents=True)
        database.write_bytes(b"newer evidence must survive rollback")
        module.restore_files(layout, snapshot)
        assert config.read_text() == "old config"
        assert database.read_bytes() == b"newer evidence must survive rollback"
        assert not layout.path("etc/systemd/system/scout.timer").exists()

    def test_symlink_configuration_is_refused(self, tmp_path):
        module = deployment()
        layout = module.Layout(tmp_path / "root")
        config = layout.path("etc/chaos/scout.yaml")
        config.parent.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.write_text("protected")
        try:
            config.symlink_to(outside)
        except OSError:
            pytest.skip("symlink creation unavailable on this host")
        with pytest.raises(ValueError):
            module.save_files(layout, tmp_path / "snapshot")
        assert outside.read_text() == "protected"

    def test_target_guard_fails_before_mutation(self, monkeypatch):
        module = deployment()
        monkeypatch.setattr(module.platform, "node", lambda: "wrong-host")
        with pytest.raises(ValueError, match="behemoth"):
            module.verify_target()

    @pytest.mark.skipif(os.name == "nt", reason="requires Linux permission semantics")
    def test_actual_readonly_preflight_permission_failure(self, tmp_path):
        from chaos_observatory.scout.operations import check_inputs

        if os.geteuid() == 0:
            pytest.skip("must run as an unprivileged account")
        config = tmp_path / "unreadable.yaml"
        config.write_text("workers: 2")
        config.chmod(0)
        try:
            with pytest.raises(PermissionError):
                check_inputs(config, tmp_path / "seeds", tmp_path / "workspace")
        finally:
            config.chmod(0o600)
