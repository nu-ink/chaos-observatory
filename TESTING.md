# Testing

Use an isolated checkout and temporary runtime data. The package declares Python 3.11+; use 3.11 and 3.12 for the initial CI matrix. Do not use live feeds or production data for regression tests.

## Local regression suite

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'pytest>=8.0.0'
mkdir -p data/raw data/normalized reports
python -m pytest -q tests/test_ingest.py tests/test_coverage_feeds.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

Repeat with Python 3.11 in a separate environment. The three runtime directories are currently needed by the health-check test. Model-download restrictions above keep Hugging Face offline; this is not a general-purpose network sandbox. Use synthetic XML and mock feed HTTP in automated tests.

**Recorded baseline:** Before feed additions, 54 passed on Python 3.12; after the four feed tests, 58 passed with one pre-existing deprecation warning. Both runs required the runtime directories. The CI patch later passed 59 tests locally on both Python 3.11.18 and 3.12.16 after setup, including the new workflow contract test. Hosted CI is a separate check.

## GitHub Actions

The [workflow](.github/workflows/pylint.yml) runs on pushes and pull requests and can be launched manually. Both matrix jobs install the offline suite's dependencies, lint tracked Python files for syntax and undefined-name errors, create the runtime directories, and run pytest. The narrow lint selection is not a full style audit. The CI dependency set does not install embedding models or run a PostgreSQL server.

## Acceptance criteria

| Check | Pass criteria |
| --- | --- |
| Regression gate | A focused test demonstrates the corrected behavior, the complete suite passes, and results record commit, Python version and command. |
| End-to-end fixture | Run the orchestrator with controlled feed responses and temporary storage. Verify raw and normalized row counts, source/link metadata, analyzer success or expected insufficient-data behavior, and report output. Do not claim full pipeline coverage from collector-only tests. |
| Normalization and deduplication | Run the same fixture twice. Verify stable identity, timestamp behavior, preserved source links, and no extra canonical records where the dedup policy requires uniqueness. Include a duplicate registry entry and malformed input. |
| Source health | Cover healthy, empty, stale, timed-out, malformed and recovered feeds; verify that a fetch outage does not generate a misleading silence signal. |
| Performance | Fix fixture, commit, settings, Python version and hardware. Record warm-up policy, repeated timings, stage throughput and peak process memory. Compare only matching runs. |
| Backup and restore | Use a temporary SQLite database and restore to a separate path. Verify integrity, representative queries and row counts; never overwrite the source database. |

The last five rows describe validation targets, not verification claims. Track completion in [Roadmap](ROADMAP.md).
