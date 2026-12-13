"""Offline aggregate analysis and pipeline completion regressions."""

import importlib
import itertools
import logging

import pytest

import run_pipeline

DAY = "2026-12-13"
NAMES = (
    "frequency_drift",
    "topic_convergence",
    "silence_detection",
    "sentiment_shift",
)


@pytest.fixture
def analyzers(monkeypatch, caplog):
    calls = []
    caplog.set_level(logging.INFO, logger="chaos-pipeline")
    ticks = itertools.count()
    monkeypatch.setattr(run_pipeline.time, "perf_counter", lambda: float(next(ticks)))

    def configure(outcomes):
        for name, outcome in zip(NAMES, outcomes, strict=True):

            def invoke(args, name=name, outcome=outcome):
                calls.append((name, args))
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            module = importlib.import_module(f"analyze.{name}")
            monkeypatch.setattr(module, "main", invoke)
        return calls

    return configure


@pytest.mark.parametrize(
    ("outcomes", "status", "skipped"),
    [
        ((0, 0, 0, 0), "SUCCESS", ()),
        ((0, 2, 0, 0), "PARTIAL", ("topic_convergence",)),
        ((2, 0, 2, 0), "PARTIAL", ("frequency_drift", "silence_detection")),
        ((2, 2, 2, 2), "SKIPPED", NAMES),
    ],
)
def test_analysis_summary(analyzers, caplog, outcomes, status, skipped):
    calls = analyzers(outcomes)
    summary = run_pipeline.run_analysis(DAY)

    assert summary.total_analyzers == 4
    assert summary.completed == [name for name in NAMES if name not in skipped]
    assert summary.skipped == list(skipped)
    assert summary.failed == []
    assert summary.status == status
    assert summary.elapsed_seconds == 9.0
    assert calls == [
        (name, ["--normalized-dir", "data/normalized", "--end-date", DAY])
        for name in NAMES
    ]
    aggregate = [r for r in caplog.records if "Analysis status=" in r.message]
    assert len(aggregate) == 1
    record = aggregate[0]
    assert record.levelno == (logging.INFO if status == "SUCCESS" else logging.WARNING)
    assert f"status={status}" in record.message
    for text in (
        "total=4",
        f"completed={4 - len(skipped)}",
        f"skipped={len(skipped)}",
        "failed=0",
        "analysis_duration=9.00s",
    ):
        assert text in record.message
    for name in skipped:
        assert name in record.message
        assert (
            f"Analysis step '{name}' skipped or incomplete with exit code 2"
            in caplog.text
        )
    assert "All analysis steps completed successfully" not in caplog.text


@pytest.mark.parametrize("outcome", [3, ValueError("synthetic analyzer exception")])
def test_analysis_failure_is_logged_and_stops_remaining_analyzers(
    analyzers, caplog, outcome
):
    calls = analyzers((0, 2, outcome, 0))
    expected = ValueError if isinstance(outcome, Exception) else RuntimeError
    with pytest.raises(expected) as caught:
        run_pipeline.run_analysis(DAY)
    if isinstance(outcome, Exception):
        assert caught.value is outcome
    else:
        assert (
            str(caught.value)
            == "Analysis step 'silence_detection' failed with exit code 3"
        )
    assert [name for name, _ in calls] == list(NAMES[:3])
    record = next(r for r in caplog.records if "Analysis status=FAILED" in r.message)
    assert record.levelno == logging.ERROR
    elapsed = 6.0 if isinstance(outcome, Exception) else 7.0
    for text in (
        "total=4",
        "completed=1",
        "skipped=1",
        "failed=1",
        "topic_convergence",
        "silence_detection",
        f"analysis_duration={elapsed:.2f}s",
    ):
        assert text in record.message
    assert "All analysis steps completed successfully" not in caplog.text


@pytest.mark.parametrize(
    ("outcomes", "status", "report_fails", "exit_code"),
    [
        ((0, 0, 0, 0), "SUCCESS", False, 0),
        ((0, 2, 0, 0), "PARTIAL", False, 0),
        ((2, 0, 2, 0), "PARTIAL", False, 0),
        ((2, 2, 2, 2), "SKIPPED", False, 0),
        ((0, 2, 3, 0), "FAILED", False, 1),
        ((0, 2, ValueError("synthetic analyzer exception"), 0), "FAILED", False, 1),
        ((0, 2, 0, 0), "PARTIAL", True, 1),
    ],
)
def test_pipeline_reports_nonfatal_analysis_and_preserves_exit_codes(
    analyzers, monkeypatch, caplog, outcomes, status, report_fails, exit_code
):
    analyzers(outcomes)
    collection = object()
    stages = []
    monkeypatch.setattr(run_pipeline, "utc_day", lambda: DAY)
    monkeypatch.setattr(run_pipeline, "run_ingest", lambda: collection)
    monkeypatch.setattr(
        run_pipeline, "run_normalize", lambda day: stages.append(("normalize", day))
    )

    def report(day, *, collection=None):
        stages.append(("report", day, collection))
        if report_fails:
            raise RuntimeError("synthetic report failure")
        return 0

    monkeypatch.setattr(run_pipeline, "run_report", report)
    assert run_pipeline.main() == exit_code
    expected = [("normalize", DAY)]
    if status != "FAILED":
        expected.append(("report", DAY, collection))
    assert stages == expected
    final = [r for r in caplog.records if "Chaos Observatory run status=" in r.message]
    if exit_code:
        assert not final
        assert "Chaos Observatory run failed" in caplog.text
        if report_fails:
            assert "synthetic report failure" in caplog.text
    else:
        assert len(final) == 1
        assert final[0].levelno == (
            logging.INFO if status == "SUCCESS" else logging.WARNING
        )
        assert f"status={status}" in final[0].message
        assert "total=4" in final[0].message
        assert f"skipped={outcomes.count(2)}" in final[0].message
        assert "analysis_duration=" in final[0].message
        assert "pipeline_duration=" in final[0].message
        for name, outcome in zip(NAMES, outcomes, strict=True):
            if outcome == 2:
                assert name in final[0].message
    assert "All analysis steps completed successfully" not in caplog.text
    assert "Chaos Observatory run completed successfully" not in caplog.text


def test_report_arguments_and_collection_metadata_are_unchanged(monkeypatch):
    import report.weekly_report

    collection = object()
    calls = []

    def report_main(args, *, collection):
        calls.append((args, collection))
        return 0

    monkeypatch.setattr(report.weekly_report, "main", report_main)
    assert run_pipeline.run_report(DAY, collection=collection) == 0
    assert calls == [
        (
            [
                "--normalized-dir",
                "data/normalized",
                "--outdir",
                "reports",
                "--end-date",
                DAY,
                "--window-days",
                "7",
                "--baseline-days",
                "7",
            ],
            collection,
        )
    ]
