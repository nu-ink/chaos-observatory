"""Configuration invariants for the supported Python regression matrix."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pylint.yml"


def read_workflow():
    # BaseLoader preserves "on" and version strings as written in Actions YAML.
    # BaseLoader constructs basic data types, not arbitrary Python objects.
    return yaml.load(
        WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )  # nosec B506


def test_ci_matrix_and_regression_gate():
    config = read_workflow()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    minimum = re.match(r"^>=(\d+\.\d+)", project["project"]["requires-python"])
    assert minimum is not None
    assert {"push", "pull_request"} <= set(config["on"])

    job = config["jobs"]["build"]
    versions = job["strategy"]["matrix"]["python-version"]
    assert {minimum.group(1), "3.12"} <= set(versions)
    floor = tuple(map(int, minimum.group(1).split(".")))
    assert all(tuple(map(int, version.split("."))) >= floor for version in versions)

    regression_steps = [
        step for step in job["steps"] if "python -m pytest" in step.get("run", "")
    ]
    assert len(regression_steps) == 1
    step = regression_steps[0]
    assert "if" not in step
    assert step.get("continue-on-error", "false") == "false"
    assert step["run"].strip() == "python -m pytest -q"


def test_ci_requires_static_systemd_verification():
    job = read_workflow()["jobs"]["build"]
    steps = job["steps"]
    checks = [s for s in steps if "systemd-analyze" in s.get("run", "")]
    assert len(checks) == 1
    check = checks[0]
    assert "if" not in job and "if" not in check
    assert job.get("continue-on-error", "false") == "false"
    assert check.get("continue-on-error", "false") == "false"
    command = check["run"].splitlines()[-2:]
    assert "systemd-analyze --user verify --man=no" in command[0]
    assert command[1].strip() == '"$scratch/chaos-observatory.service"'
    assert "systemd/chaos-observatory.service.ini" in check["run"]
