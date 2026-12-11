from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

import pytest
import yaml

from chaos_observatory.health import run_healthcheck

ROOT = Path(__file__).resolve().parents[1]
ML_SCRIPTS = (
    "ml/ml_change_detection.py",
    "ml/ml_topic_convergence.py",
    "ml/ml_sentiment_shift.py",
)


@pytest.fixture
def health_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Keep the real config, registry and scripts, but never copy the runtime DB.
    for name in (
        "config/chaos.yaml",
        "ingest/sources.yaml",
        "storage/schema.sql",
        *ML_SCRIPTS,
    ):
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, destination)

    config = yaml.safe_load(
        (tmp_path / "config/chaos.yaml").read_text(encoding="utf-8")
    )
    runtime_dirs = [
        config["paths"][key] for key in ("data_raw", "data_normalized", "reports")
    ]
    for name in (*runtime_dirs, "logs"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_healthcheck, "project_root", lambda: tmp_path)
    return tmp_path


def test_healthcheck_passes(
    health_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = health_project / "storage/chaos.db"
    assert not db_path.exists()

    exit_code = run_healthcheck.main(["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0, payload
    assert payload["ok"] is True
    rows = payload["results"]
    assert all(row["ok"] for row in rows)
    assert {row["group"] for row in rows} == {
        "config",
        "database",
        "ingest",
        "ml",
        "reports",
    }
    names = {row["check"] for row in rows}
    assert {"logs writable", "database connects", "weekly report generates"} <= names
    assert {name for name in names if name.startswith("dry-run ml/")} == {
        f"dry-run {script}" for script in ML_SCRIPTS
    }
    assert db_path.is_file()
    assert not (health_project / "logs/.healthcheck.tmp").exists()


def test_healthcheck_fails_when_runtime_directory_is_missing(
    health_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = yaml.safe_load(
        (health_project / "config/chaos.yaml").read_text(encoding="utf-8")
    )
    missing_path = config["paths"]["data_raw"]
    (health_project / missing_path).rmdir()

    exit_code = run_healthcheck.main(["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert payload["ok"] is False
    assert [
        (row["group"], row["check"]) for row in payload["results"] if not row["ok"]
    ] == [("config", f"directory present: {missing_path}")]
    assert not (health_project / missing_path).exists()
