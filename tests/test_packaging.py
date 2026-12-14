"""Guard package discovery and check the wheel built by CI."""

import os
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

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
        "chaos_observatory.scout": ["defaults.json", "demo/*"],
        "ingest": ["sources.yaml", "sources_retry.yaml"],
        "storage": ["schema.sql"],
    }


def test_built_wheel_contains_code_and_static_resources_only():
    directory = os.environ.get("CHAOS_TEST_WHEEL_DIR")
    if directory is None:
        pytest.skip(
            "Set CHAOS_TEST_WHEEL_DIR to the directory containing a built wheel"
        )

    (wheel,) = Path(directory).glob("chaos_observatory-*.whl")
    with ZipFile(wheel) as archive:
        contents = {name for name in archive.namelist() if not name.endswith("/")}

    roots = {name.split("/", 1)[0] for name in contents}
    distribution_metadata = {name for name in roots if name.endswith(".dist-info")}
    assert len(distribution_metadata) == 1
    assert roots - distribution_metadata == PACKAGES
    assert {f"{package}/__init__.py" for package in PACKAGES} <= contents
    expected_python = {
        path.relative_to(ROOT).as_posix()
        for package in PACKAGES
        for path in (ROOT / package).rglob("*.py")
    }
    assert {name for name in contents if name.endswith(".py")} == expected_python
    assert {
        "chaos_observatory/health/run_healthcheck.py",
        "ingest/sources.yaml",
        "ingest/sources_retry.yaml",
        "ingest/events.py",
        "ingest/scheduler.py",
        "chaos_observatory/scout/__main__.py",
        "chaos_observatory/scout/defaults.json",
        "chaos_observatory/scout/demo/manifest.json",
        "storage/schema.sql",
    } <= contents
    assert not any(
        {"data", "logs"} & set(Path(name).parts)
        or name.endswith((".db", ".sqlite", ".sqlite3", ".log", ".jsonl"))
        for name in contents
    )
