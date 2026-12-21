import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from report import weekly_report

DAY = "2026-12-01"


def report_args(tmp_path):
    return [
        "--normalized-dir", str(tmp_path / "normalized"),
        "--outdir", str(tmp_path / "reports"),
        "--end-date", DAY,
        "--baseline-days", "0",
    ]


@pytest.mark.parametrize("has_previous", [False, True])
def test_failed_write_does_not_publish(tmp_path, monkeypatch, capsys, has_previous):
    path = tmp_path / "reports" / DAY / "weekly_report.md"
    path.parent.mkdir(parents=True)
    if has_previous:
        path.write_bytes(b"last complete report\n")
    real_open = Path.open

    class PartialWrite:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *exc):
            return self.stream.__exit__(*exc)

        def write(self, value):
            self.stream.write(value[:12])
            raise OSError("simulated report write failure")

    def partial_open(file, mode="r", *args, **kwargs):
        stream = real_open(file, mode, *args, **kwargs)
        return PartialWrite(stream) if mode in {"x", "w"} else stream

    monkeypatch.setattr(Path, "open", partial_open)
    with pytest.raises(OSError, match="simulated report write failure"):
        weekly_report.main(report_args(tmp_path))

    assert not capsys.readouterr().out
    if has_previous:
        assert path.read_bytes() == b"last complete report\n"
        assert list(path.parent.iterdir()) == [path]
    else:
        assert list(path.parent.iterdir()) == []


def test_success_preserves_report_bytes_and_event(tmp_path, capsys):
    path = tmp_path / "reports" / DAY / "weekly_report.md"
    path.parent.mkdir(parents=True)
    path.write_text("last complete report", encoding="utf-8")
    path.chmod(0o640)

    assert weekly_report.main(report_args(tmp_path)) == 0
    expected = weekly_report.build_report(
        end_day=weekly_report.parse_ymd(DAY), window_days=7, baseline_days=0,
        docs_current=[], docs_baseline=[],
    )
    assert path.read_text(encoding="utf-8") == expected
    assert list(path.parent.iterdir()) == [path]
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert json.loads(capsys.readouterr().out) == {
        "event": "weekly_report_written", "out": str(path),
        "docs_current": 0, "docs_baseline": 0,
    }


@pytest.mark.parametrize("script", ["report/weekly_report.py", "ingest/normalize.py"])
def test_checkout_scripts_without_installed_package(tmp_path, script):
    checkout = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-E", "-S", str(checkout / script), "--help"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
