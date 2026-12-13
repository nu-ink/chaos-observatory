#!/usr/bin/env python3
"""
Chaos Observatory pipeline runner

Runs a single full cycle:
- ingest
- normalize
- analyze
- report

Designed to be executed by systemd timer every 15 minutes.
"""

import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ingest.rss_collector import CollectionSummary

# --- basic logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("chaos-pipeline")


@dataclass
class AnalysisSummary:
    """Analyzer outcomes; unattempted steps after a fatal failure are not skipped."""

    total_analyzers: int
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def status(self) -> str:
        if self.failed:
            return "FAILED"
        if self.skipped:
            return "PARTIAL" if self.completed else "SKIPPED"
        return "SUCCESS"


def _log_analysis_summary(
    summary: AnalysisSummary, *, pipeline_elapsed: float | None = None
) -> None:
    level = {
        "SUCCESS": logging.INFO,
        "PARTIAL": logging.WARNING,
        "SKIPPED": logging.WARNING,
        "FAILED": logging.ERROR,
    }[summary.status]
    context = "Analysis" if pipeline_elapsed is None else "Chaos Observatory run"
    duration = (
        ""
        if pipeline_elapsed is None
        else f"; pipeline_duration={pipeline_elapsed:.2f}s"
    )
    log.log(
        level,
        "%s status=%s: analyzers total=%d completed=%d skipped=%d failed=%d; "
        "completed_names=%s skipped_names=%s failed_names=%s; analysis_duration=%.2fs%s",
        context,
        summary.status,
        summary.total_analyzers,
        len(summary.completed),
        len(summary.skipped),
        len(summary.failed),
        summary.completed,
        summary.skipped,
        summary.failed,
        summary.elapsed_seconds,
        duration,
    )


def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def run_ingest() -> "CollectionSummary":
    """Run RSS collection step."""
    log.info("Starting ingest")
    from ingest.rss_collector import collect

    start_time = time.time()
    result = collect(["--sources", "ingest/sources.yaml", "--outdir", "data/raw"])
    elapsed = time.time() - start_time

    exit_code = 2 if result is None else result.exit_code
    if result is None or exit_code != 0:
        log.error(f"Ingest failed with exit code {exit_code} (took {elapsed:.2f}s)")
        raise RuntimeError(f"Ingest step failed with exit code {exit_code}")

    log.info(f"Ingest completed successfully (took {elapsed:.2f}s)")
    return result


def run_normalize(day: str):
    """Run normalization step."""
    log.info("Starting normalize")
    from ingest.normalize import main as normalize_main

    start_time = time.time()
    raw_dir = Path("data/raw") / day
    normalized_dir = Path("data/normalized") / day
    normalized_dir.mkdir(parents=True, exist_ok=True)
    exit_code = normalize_main(["--in", str(raw_dir), "--out", str(normalized_dir)])
    elapsed = time.time() - start_time

    if exit_code != 0:
        log.error(f"Normalize failed with exit code {exit_code} (took {elapsed:.2f}s)")
        raise RuntimeError(f"Normalize step failed with exit code {exit_code}")

    log.info(f"Normalize completed successfully (took {elapsed:.2f}s)")
    return exit_code


def run_analysis(day: str) -> AnalysisSummary:
    """Run all analysis steps."""
    log.info("Starting analysis")

    # Import all analysis modules
    from analyze.frequency_drift import main as freq_main
    from analyze.sentiment_shift import main as sentiment_main
    from analyze.silence_detection import main as silence_main
    from analyze.topic_convergence import main as conv_main

    analysis_steps = [
        (
            "frequency_drift",
            freq_main,
            ["--normalized-dir", "data/normalized", "--end-date", day],
        ),
        (
            "topic_convergence",
            conv_main,
            ["--normalized-dir", "data/normalized", "--end-date", day],
        ),
        (
            "silence_detection",
            silence_main,
            ["--normalized-dir", "data/normalized", "--end-date", day],
        ),
        (
            "sentiment_shift",
            sentiment_main,
            ["--normalized-dir", "data/normalized", "--end-date", day],
        ),
    ]

    summary = AnalysisSummary(total_analyzers=len(analysis_steps))
    start_time = time.perf_counter()
    for step_name, step_main, step_args in analysis_steps:
        step_start = time.perf_counter()
        try:
            exit_code = step_main(step_args)
        except Exception:
            summary.failed.append(step_name)
            summary.elapsed_seconds = time.perf_counter() - start_time
            log.exception(
                "Analysis step '%s' raised an unexpected exception", step_name
            )
            _log_analysis_summary(summary)
            raise
        step_elapsed = time.perf_counter() - step_start

        if exit_code != 0:
            if exit_code == 2:
                summary.skipped.append(step_name)
                log.warning(
                    f"Analysis step '{step_name}' skipped or incomplete with exit code {exit_code} "
                    f"(took {step_elapsed:.2f}s)"
                )
                continue
            summary.failed.append(step_name)
            summary.elapsed_seconds = time.perf_counter() - start_time
            log.error(
                f"Analysis step '{step_name}' failed with exit code {exit_code} (took {step_elapsed:.2f}s)"
            )
            _log_analysis_summary(summary)
            raise RuntimeError(
                f"Analysis step '{step_name}' failed with exit code {exit_code}"
            )

        summary.completed.append(step_name)
        log.info(f"Analysis step '{step_name}' completed (took {step_elapsed:.2f}s)")

    summary.elapsed_seconds = time.perf_counter() - start_time
    _log_analysis_summary(summary)
    return summary


def run_report(day: str, *, collection: "CollectionSummary | None" = None):
    """Run report generation step."""
    log.info("Starting report")
    from report.weekly_report import main as report_main

    start_time = time.time()
    exit_code = report_main(
        [
            "--normalized-dir",
            "data/normalized",
            "--outdir",
            "reports",
            "--end-date",
            day,
            "--window-days",
            "7",
            "--baseline-days",
            "7",
        ],
        collection=collection,
    )
    elapsed = time.time() - start_time

    if exit_code != 0:
        log.error(f"Report failed with exit code {exit_code} (took {elapsed:.2f}s)")
        raise RuntimeError(f"Report step failed with exit code {exit_code}")

    log.info(f"Report completed successfully (took {elapsed:.2f}s)")
    return exit_code


def main():
    """Main pipeline orchestrator."""
    pipeline_start = time.perf_counter()

    try:
        log.info("Chaos Observatory run started")
        day = utc_day()

        collection = run_ingest()
        run_normalize(day)
        analysis = run_analysis(day)
        run_report(day, collection=collection)

        total_elapsed = time.perf_counter() - pipeline_start
        _log_analysis_summary(analysis, pipeline_elapsed=total_elapsed)
        return 0

    except Exception as e:
        total_elapsed = time.perf_counter() - pipeline_start
        log.exception(f"Chaos Observatory run failed after {total_elapsed:.2f}s: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
