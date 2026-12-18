"""Guard package discovery and check the wheel built by CI."""

import os
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"analyze", "chaos_observatory", "ingest", "ml", "report", "storage"}


def test_setuptools_limits_discovery_to_source_packages():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setuptools = config["tool"]["setuptools"]
    discovery = setuptools["packages"]["find"]
    assert set(discovery["include"]) == PACKAGES | {"chaos_observatory.*"}
    assert discovery["namespaces"] is False
    assert setuptools["include-package-data"] is False
    assert setuptools["package-data"] == {
        "ingest": ["sources.yaml", "sources_retry.yaml"],
        "storage": ["schema.sql"],
    }


def find_test_wheel() -> Path:
    directory = os.environ.get("CHAOS_TEST_WHEEL_DIR")
    if directory is None and os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip(
            "Set CHAOS_TEST_WHEEL_DIR to the directory containing a built wheel"
        )
    if not directory or not directory.strip():
        pytest.fail("CHAOS_TEST_WHEEL_DIR must name the built wheel directory")
    wheels = [
        path
        for path in Path(directory).glob("chaos_observatory-*.whl")
        if path.is_file()
    ]
    if len(wheels) != 1:
        pytest.fail(f"Expected exactly one Chaos Observatory wheel, found {len(wheels)}")
    return wheels[0]


def test_local_checkout_without_a_wheel_can_skip(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CHAOS_TEST_WHEEL_DIR", raising=False)
    with pytest.raises(pytest.skip.Exception, match="CHAOS_TEST_WHEEL_DIR"):
        find_test_wheel()


@pytest.mark.parametrize("directory", [None, "", " "])
def test_github_actions_requires_the_wheel_directory(monkeypatch, directory):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    if directory is None:
        monkeypatch.delenv("CHAOS_TEST_WHEEL_DIR", raising=False)
    else:
        monkeypatch.setenv("CHAOS_TEST_WHEEL_DIR", directory)
    with pytest.raises(pytest.fail.Exception, match="CHAOS_TEST_WHEEL_DIR must name"):
        find_test_wheel()


@pytest.mark.parametrize("count", [0, 1, 2])
def test_requires_exactly_one_distribution_wheel(monkeypatch, tmp_path, count):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("CHAOS_TEST_WHEEL_DIR", str(tmp_path))
    (tmp_path / "chaos_observatory-not-a-file.whl").mkdir()
    (tmp_path / "unrelated-1-py3-none-any.whl").touch()
    wheels = [
        tmp_path / f"chaos_observatory-{version}-py3-none-any.whl"
        for version in range(count)
    ]
    for wheel in wheels:
        wheel.touch()
    if count == 1:
        assert find_test_wheel() == wheels[0]
    else:
        with pytest.raises(pytest.fail.Exception, match=f"found {count}"):
            find_test_wheel()


def test_built_wheel_contains_code_and_static_resources_only():
    wheel = find_test_wheel()
    with ZipFile(wheel) as archive:
        contents = {name for name in archive.namelist() if not name.endswith("/")}

    roots = {name.split("/", 1)[0] for name in contents}
    distribution_metadata = {name for name in roots if name.endswith(".dist-info")}
    assert len(distribution_metadata) == 1
    assert roots - distribution_metadata == PACKAGES
    assert {f"{package}/__init__.py" for package in PACKAGES} <= contents
    assert {
        "chaos_observatory/health/run_healthcheck.py",
        "ingest/sources.yaml",
        "ingest/sources_retry.yaml",
        "ingest/events.py",
        "ingest/scheduler.py",
        "ingest/text_cleaning.py",
        "storage/schema.sql",
    } <= contents
    assert not any(
        {"data", "logs"} & set(Path(name).parts)
        or name.endswith((".db", ".sqlite", ".sqlite3", ".log", ".jsonl"))
        for name in contents
    )


def test_built_wheel_declares_collector_dependencies():
    with ZipFile(find_test_wheel()) as archive:
        (metadata_path,) = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        metadata = BytesParser().parsebytes(archive.read(metadata_path))

    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    mandatory = {
        canonicalize_name(requirement.name)
        for requirement in requirements
        if requirement.marker is None
    }
    missing = {"feedparser", "pyyaml", "requests"} - mandatory
    assert not missing, f"Wheel is missing collector dependencies: {sorted(missing)}"


def test_collector_help_uses_installed_wheel_from_outside_checkout(tmp_path):
    installed = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable, "-I", "-m", "pip", "--disable-pip-version-check",
            "install", "--no-index", "--no-deps", "--target", str(installed),
            str(find_test_wheel().resolve()),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    probe = """import runpy
import sys
from pathlib import Path

target = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(target))
import ingest
assert Path(ingest.__file__).resolve().is_relative_to(target)
sys.argv = ["rss_collector.py", "--help"]
runpy.run_module("ingest.rss_collector", run_name="__main__", alter_sys=True)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(installed)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--sources" in result.stdout and "--workers" in result.stdout
