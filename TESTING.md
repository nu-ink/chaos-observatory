# Testing

Use an isolated checkout and temporary runtime data. The package declares Python 3.11+; use 3.11 and 3.12 for the initial CI matrix. Do not use live feeds or production data for regression tests.

## Local regression suite

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'pytest>=8.0.0'
python -m pytest -q tests/test_ingest.py tests/test_coverage_feeds.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

Repeat with Python 3.11 in a separate environment. No runtime directory setup is needed for pytest. Model-download restrictions above keep Hugging Face offline; this is not a general-purpose network sandbox. Use synthetic XML and mock feed HTTP in automated tests.

**Recorded baseline:** Before feed additions, 54 passed on Python 3.12; after the four feed tests, 58 passed with one pre-existing deprecation warning. Both runs required the runtime directories. The CI patch later passed 59 tests locally on both Python 3.11.18 and 3.12.16 after setup, including the new workflow contract test. The [first hosted matrix run](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890) confirmed the same 59 passes on each version.

## GitHub Actions

The [workflow](.github/workflows/pylint.yml) runs on pushes and pull requests and can be launched manually. Both matrix jobs install the offline suite's dependencies, build the wheel, lint tracked Python files for syntax and undefined-name errors, and run pytest without creating runtime directories in the checkout. The narrow lint selection is not a full style audit. The CI dependency set does not install embedding models or run a PostgreSQL server.

## Clean-checkout health regression (CO-002)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_healthcheck.py tests/test_ci_workflow.py`. The health test runs the real CLI checks against a temporary project root with checked-in config, source registry, schema and ML dry-run scripts. SQLite and log probes stay in that root. It also removes one required directory and verifies the CLI reports it and exits nonzero. This change does not alter the real preflight checks: a deployment still needs its configured runtime directories.

## Packaging regression (CO-PKG-001)

Use the activated virtual environment from the local setup above:

```bash
python -m pip install -e '.[dev]'
WHEELS=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$WHEELS" .
CHAOS_TEST_WHEEL_DIR="$WHEELS" python -m pytest -q tests/test_packaging.py
```

The editable-install command resolves the project's declared dependencies. CI installs the offline suite's dependencies separately and uses `--no-deps` for the editable-install smoke test so it does not download the optional-to-testing ML stack. Both CI jobs build a standard wheel and run the artifact test against it. The wheel includes the allowed Python packages and static source/schema files, not runtime data, databases or logs. Repository-specific orchestration and deployment files still run from the checkout.

## Source-health pipeline regression (CO-ING-001)

Run `python -m pytest -q tests/test_pipeline_source_health.py` from the checkout. The test runs the real runner with mocked HTTP and temporary data/report paths. It checks healthy, valid-empty, partial, malformed, no-source and total-outage cases, including preservation of existing same-day raw, normalized and report files after failure. It does not depend on live feeds or require model downloads.

A `collector_done` summary reports `status`, `attempted`, `succeeded`, `failed` and `total_written`. Status is `ok`, `empty`, `partial`, `failed` (all attempts failed) or `no_sources`. The CLI exits nonzero for the last two; a partial outage can still produce a report from usable feed results. A prior report remains on disk when a cycle fails. Consumers should check exit status and freshness rather than file existence alone.

## Partial-coverage reporting regression (CO-ING-002)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_source_health.py -k distinguishes`. Two offline runs compare a timed-out feed with a valid empty response. Both have the same healthy feed and a baseline term exclusive to the second source. Both can retain the same observed silence candidate, but only the timeout report includes a UTC run-date warning with failed, successful and attempted feed counts. The warning covers that run only, not the whole report window, and does not attribute individual terms to missing coverage. Standalone report generation has no collection result and does not add the warning. Total outages still stop before publishing.

## Deterministic end-to-end regression (CO-E2E-001)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_source_health.py`. The real orchestrator runs against mocked RSS responses and a temporary directory. The populated case verifies 23 articles across two regions and a seeded 20-document baseline, including normalized source IDs, regions, article URLs and the UTC instant represented by the publication timestamp. Check the four analyzer JSON outputs separately from the report: the reporter derives its own results from JSONL. The test asserts a known rising term, a baseline-only term flagged as silent, the expected direction of the sentiment shift, both topic groups, and actual report dates and counts. The one-article case verifies the expected insufficient-data outcomes and the one-document report. Missing scikit-learn is not accepted as an expected skip. These tests do not verify live feeds, ML experiments or performance.

## Same-day feed replay regression (CO-DATA-001)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_replay.py`. Replay the two-region RSS fixture in the same UTC partition and verify normalized article identities, all analyzer document counts, and actual Markdown totals and per-source counts. A third poll includes one additional article. Normalization retains the first record for a nonblank source ID and exact URL within each input file; it does not rewrite raw observations, discard records missing identity, merge reports across sources, or deduplicate across dates. A changed article body at the same exact URL remains available in raw data but does not replace the first normalized record in that partition.

## SQLite recovery drill (CO-DB-001)

Run `python -m pytest -q tests/test_sqlite_recovery.py`. The drill uses only temporary files and the real schema and DB wrapper. It checkpoints the schema, disables automatic checkpointing in the test connection, and commits a linked run, source, raw item, document and analysis result to the WAL (write-ahead log). Copying just the main file passes SQLite's integrity check but misses the document. The SQLite backup API captures it, and a restore to a third path preserves it even after deletion from the live test database. Verification checks integrity, foreign keys, exact counts and the document returned by a date/source/region query, as well as the raw and analysis result payloads.

For a manual drill, identify the database used by the process being tested and practice on a nonproduction copy. The wrapper's default is `data/chaos_observatory.sqlite3`; do not assume the configured path or the checked-in `storage/chaos.db` is the active database. Use SQLite's online backup API, not a filesystem copy of the main database while it is open in WAL mode. Back up to a new file, restore from that snapshot to a second new file, and validate integrity, foreign keys, expected counts and known records before relying on the backup. Never restore over the live file for a drill. The regression does not verify operational scheduling, retention, production recovery, or the JSONL inputs and report artifacts used by the default pipeline.

## Acceptance criteria

| Check | Pass criteria |
| --- | --- |
| Regression gate | A focused test demonstrates the corrected behavior, the complete suite passes, and results record commit, Python version and command. |
| End-to-end fixture | Run the orchestrator with controlled feed responses and temporary storage. Verify raw and normalized row counts, source/link metadata, analyzer success or expected insufficient-data behavior, and report output. Do not claim full pipeline coverage from collector-only tests. |
| Normalization and deduplication | Run the same fixture twice. Verify stable identity, timestamp behavior, preserved source links, and no extra canonical records where the dedup policy requires uniqueness. Include a duplicate registry entry and malformed input. |
| Source health | Cover healthy, empty, stale, timed-out, malformed and recovered feeds; verify that a fetch outage does not generate a misleading silence signal. |
| Performance | Fix fixture, commit, settings, Python version and hardware. Record warm-up policy, repeated timings, stage throughput and peak process memory. Compare only matching runs. |
| Backup and restore | Use a temporary SQLite database and restore to a separate path. Verify integrity, representative queries and row counts; never overwrite the source database. |

The table defines validation targets. See the verified offline end-to-end scope above and track remaining work in [Roadmap](ROADMAP.md).
