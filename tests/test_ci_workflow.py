"""Configuration invariants for the supported Python regression matrix."""

from pathlib import Path
import re
import tomllib

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pylint.yml"


def test_ci_matrix_and_regression_gate():
    # BaseLoader preserves "on" and version strings as written in Actions YAML.
    config = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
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
    prepare, run_tests = step["run"].strip().splitlines()
    assert prepare == "mkdir -p data/raw data/normalized reports"
    assert run_tests == "python -m pytest -q"
