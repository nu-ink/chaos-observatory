"""Report cutoffs must not depend on document order or Python hash randomization."""

import json
import os
import string
from collections import Counter
import subprocess
import sys
from pathlib import Path

from report import weekly_report

DAY = "2026-12-07"
BASELINE = "2026-11-30"


def labels(prefix, count):
    return [
        f"{prefix}-{first}{second}"
        for first in string.ascii_lowercase
        for second in string.ascii_lowercase
    ][:count]


def documents(prefix, count):
    # All terms and source labels tie, with enough terms to exercise every cap.
    return [
        {"source_id": term, "source_label": term, "title": term,
         "body_text": " ".join([term] * 12)}
        for term in labels(prefix, count)
    ]


def stage(root, reverse):
    for day, prefix, count in [(DAY, "signal", 32), (BASELINE, "baseline", 17)]:
        partition = root / day
        partition.mkdir(parents=True)
        rows = documents(prefix, count)
        for row in reversed(rows) if reverse else rows:
            (partition / (row["source_id"] + ".jsonl")).write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )


def render(root, out, seed):
    # Freeze only the report clock; the separate process exercises real hash
    # randomization and the normal file-loading and Markdown publication path.
    code = """
import sys
from datetime import datetime
from report import weekly_report

class FixedDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 7, 12, tzinfo=tz)

weekly_report.datetime = FixedDateTime
raise SystemExit(weekly_report.main(sys.argv[1:]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, "--normalized-dir", str(root),
         "--outdir", str(out), "--end-date", DAY],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONHASHSEED": str(seed)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    return (out / DAY / "weekly_report.md").read_bytes()


def table_keys(markdown, section):
    block = markdown.split(section, 1)[1].split("\n---\n", 1)[0]
    # Ignore table headings and separator. Keep only data row keys.
    return [
        line.split("|")[1].strip() for line in block.splitlines()
        if line.startswith("| ") and not line.startswith(("| Term |", "| Source |"))
    ]


def test_report_is_reproducible_across_restore_order_and_hash_seed(tmp_path):
    original = tmp_path / "original"
    restored = tmp_path / "restored"
    stage(original, reverse=False)
    stage(restored, reverse=True)
    one = render(original, tmp_path / "report1", seed=1)
    two = render(restored, tmp_path / "report2", seed=1)
    three = render(restored, tmp_path / "report3", seed=2)
    assert one == two == three

    markdown = one.decode("utf-8")
    assert table_keys(markdown, "### Sources (Current Window)") == labels("signal", 25)
    assert table_keys(markdown, "## 2) Top Terms") == labels("signal", 30)
    assert table_keys(markdown, "## 3) Term Drift") == labels("signal", 25)
    assert table_keys(markdown, "## 5) Silence Indicators") == labels("baseline", 15)


def test_rankings_keep_primary_count_and_score_order():
    docs = [
        weekly_report.Doc(None, label, label, "", "")
        for label in ["zulu", "beta", "zulu", "alpha"]
    ]
    assert list(weekly_report.volume_by_source(docs)) == ["zulu", "alpha", "beta"]
    current = Counter({"zulu": 10, "beta": 9, "alpha": 9})
    assert [row[0] for row in weekly_report.drift_terms(current, Counter())] == [
        "zulu", "alpha", "beta"
    ]
    baseline = Counter({"zulu": 15, "beta": 12, "alpha": 12})
    assert weekly_report.silence_terms(Counter(), baseline) == [
        ("zulu", 15), ("alpha", 12), ("beta", 12)
    ]
