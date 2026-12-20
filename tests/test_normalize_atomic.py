"""A failed normalization must not publish a partial replacement."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import run_pipeline
from ingest import normalize

OLD = b'{"prior":true}\n'
GOOD = '{"source":{"id":"fixture"},"item":{"link":"https://example.test/1"}}\n'
BROKEN = GOOD + '{"incomplete":\n'


@pytest.mark.parametrize("has_prior", [False, True])
def test_normalize_cli_failure_leaves_destination_untouched(tmp_path, has_prior):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "normalized.jsonl"
    raw.write_text(BROKEN, encoding="utf-8")
    if has_prior:
        out.write_bytes(OLD)
    files_before = sorted(p.name for p in tmp_path.iterdir())

    result = subprocess.run(
        [
            sys.executable, str(Path(normalize.__file__).resolve()),
            "--in", str(raw), "--out", str(out),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "JSONDecodeError" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == files_before
    if has_prior:
        assert out.read_bytes() == OLD


def test_normalized_replacement_failure_leaves_no_residue(tmp_path, monkeypatch):
    out = tmp_path / "normalized.jsonl"
    out.write_bytes(OLD)

    def cannot_replace(src, dst):
        assert Path(src).read_text(encoding="utf-8") == '{"new": true}\n'
        raise PermissionError("simulated replace failure")

    monkeypatch.setattr(os, "replace", cannot_replace)
    with pytest.raises(PermissionError, match="simulated replace failure"):
        normalize.write_jsonl(out, [{"new": True}])
    assert out.read_bytes() == OLD
    assert list(tmp_path.iterdir()) == [out]


def test_successful_replacement_keeps_mode_and_is_repeatable(tmp_path):
    inp = tmp_path / "raw.jsonl"
    out = tmp_path / "normalized.jsonl"
    inp.write_text(GOOD + GOOD, encoding="utf-8")
    out.write_bytes(OLD)
    out.chmod(0o640)
    assert normalize.normalize_file(inp, out) == 1
    first = out.read_bytes()
    assert json.loads(first)["url"] == "https://example.test/1"
    assert normalize.normalize_file(inp, out) == 1
    assert out.read_bytes() == first
    if os.name == "posix":
        assert stat.S_IMODE(out.stat().st_mode) == 0o640
    assert set(tmp_path.iterdir()) == {inp, out}


def test_pipeline_stops_after_failed_file_without_rolling_back_earlier_file(
    tmp_path, monkeypatch
):
    day = "2026-12-20"
    raw = tmp_path / "data" / "raw" / day
    out = tmp_path / "data" / "normalized" / day
    raw.mkdir(parents=True)
    out.mkdir(parents=True)
    for name, text in (("03.jsonl", GOOD), ("02.jsonl", BROKEN), ("01.jsonl", GOOD)):
        (raw / name).write_text(text, encoding="utf-8")
        (out / name).write_bytes(OLD)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_pipeline, "utc_day", lambda: day)
    monkeypatch.setattr(run_pipeline, "run_ingest", lambda: None)
    downstream = []

    def unexpected(*args, **kwargs):
        downstream.append(True)

    monkeypatch.setattr(run_pipeline, "run_analysis", unexpected)
    monkeypatch.setattr(run_pipeline, "run_report", unexpected)

    assert run_pipeline.main() == 1
    assert downstream == []
    assert json.loads((out / "01.jsonl").read_bytes())["source_id"] == "fixture"
    assert (out / "02.jsonl").read_bytes() == OLD
    assert (out / "03.jsonl").read_bytes() == OLD
    assert sorted(p.name for p in out.iterdir()) == ["01.jsonl", "02.jsonl", "03.jsonl"]


def test_in_place_normalization_does_not_rewrite_raw_input(tmp_path):
    inp = tmp_path / "raw.jsonl"
    inp.write_bytes(GOOD.encode())
    with pytest.raises(ValueError, match="must be different files"):
        normalize.normalize_file(inp, inp)
    assert inp.read_bytes() == GOOD.encode()


def test_replacement_preserves_destination_symlink(tmp_path):
    out = tmp_path / "actual.jsonl"
    link = tmp_path / "alias.jsonl"
    out.write_bytes(OLD)
    try:
        link.symlink_to(out)
    except OSError:
        pytest.skip("Destination symlinks are unavailable")
    assert normalize.write_jsonl(link, [{"new": True}]) == 1
    assert link.is_symlink()
    assert json.loads(out.read_bytes()) == {"new": True}
