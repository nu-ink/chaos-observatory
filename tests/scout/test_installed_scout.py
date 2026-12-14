"""Installed-wheel execution from outside the checkout, without live retrieval."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_installed_wheel_cli_and_packaged_defaults(tmp_path):
    directory = os.environ.get("CHAOS_TEST_WHEEL_DIR")
    if directory is None:
        pytest.skip(
            "CHAOS_TEST_WHEEL_DIR is required for the explicit installed-wheel gate"
        )
    (wheel,) = Path(directory).glob("chaos_observatory-*.whl")
    target = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(target),
            str(wheel),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    workspace = tmp_path / "outside-checkout"
    workspace.mkdir()
    script = """import pathlib, socket, sys
sys.path.insert(0, sys.argv[1])
def forbidden(*args, **kwargs):
    raise AssertionError("installed CLI attempted network")
socket.getaddrinfo = forbidden
socket.socket.connect = forbidden
import chaos_observatory.scout.cli as cli
assert pathlib.Path(cli.__file__).is_relative_to(pathlib.Path(sys.argv[1]))
assert cli.main(["--help"]) is None
"""
    # --help deliberately exits zero via argparse; run actual demo in another call.
    help_run = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target)],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert help_run.returncode == 0 and "discover" in help_run.stdout
    script = script[: script.index("assert cli.main")]
    script += 'raise SystemExit(cli.main(["demo", "--workspace", sys.argv[2], "--campaign-id", "wheel-demo"]))\n'
    run = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target), str(workspace)],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    output = json.loads(run.stdout)
    assert output["registry_totals"]["candidates"] == 4
    assert output["registry_totals"]["unscored"] == 4
    assert all(Path(path).is_file() for path in output["reports"])
