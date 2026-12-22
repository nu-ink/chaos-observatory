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

The editable-install command resolves the project's declared dependencies. CI installs the offline suite's dependencies separately and uses `--no-deps` for the editable-install smoke test so it does not download the optional-to-testing ML stack. Both CI jobs build a standard wheel and run the artifact test against it. GitHub Actions fails if `CHAOS_TEST_WHEEL_DIR` is missing or blank, or if that directory does not contain exactly one matching wheel. A local source-only run can still skip the artifact test by leaving the variable unset. The wheel includes the allowed Python packages and static source/schema files, not runtime data, databases or logs. Repository-specific orchestration and deployment files still run from the checkout.

## Collector wheel requirements (CO-PKG-002)

The collector imports `feedparser`, `requests` and `PyYAML` directly. All
three are required dependencies in the main wheel, using the same lower bounds
as `requirements.txt`. Do not rely on another library to install them
transitively. The wheel regression reads `Requires-Dist` from the built
artifact and checks that all three are unconditional. The pre-fix wheel failed
this check for all three.

Run `CHAOS_TEST_WHEEL_DIR="$WHEELS" python -m pytest -q tests/test_packaging.py`.
A second test runs `ingest.rss_collector --help` outside the checkout using
the built wheel's code and the test environment's preinstalled dependencies,
without downloading packages or fetching feeds. A clean collector-only smoke
test can install the three dependencies from the wheel metadata, install the
wheel with `--no-deps`, and run the same help command. This is not a full-project
dependency or model install, and does not validate the separate Scout package.

## Source-health pipeline regression (CO-ING-001)

Run `python -m pytest -q tests/test_pipeline_source_health.py` from the checkout. The test runs the real runner with mocked HTTP and temporary data/report paths. It checks healthy, valid-empty, partial, malformed, no-source and total-outage cases, including preservation of existing same-day raw, normalized and report files after failure. It does not depend on live feeds or require model downloads.

A `collector_done` summary reports `status`, `attempted`, `succeeded`, `failed` and `total_written`. Status is `ok`, `empty`, `partial`, `failed` (all attempts failed) or `no_sources`. The CLI exits nonzero for the last two; a partial outage can still produce a report from usable feed results. A prior report remains on disk when a cycle fails. Consumers should check exit status and freshness rather than file existence alone.

## Per-feed diagnostics (CO-ING-003)

Run `python -m pytest -q tests/test_ingest_feed_outcomes.py`. Terminal
`feed_fetched` and `feed_fetch_error` records now include an `outcome` and
a boolean `parse_warning` for the same source ID and feed URL. Outcomes are:

- `entries_present`: the parser returned entries before applying the item cap.
- `valid_empty`: a recognized empty RSS/Atom feed without a parser warning.
- `fetch_error`: retrieval or a raised parser exception in the fetch worker.
- `invalid_feed`: the response had no entries and either no recognized format
  or a parser warning.
- `processing_error`: an anticipated error after retrieval, such as a local write failure.

A nonfatal parser warning can accompany a successful fetch; the separate warning
event remains. The sequential and concurrent fixtures use a zero item cap to
verify that writing no rows does not make a populated response a valid empty feed.
Aggregate status, CLI exits and report behavior are unchanged. These fields do
not track staleness or recovery across runs and do not introduce alerts.

## Per-feed freshness evidence (CO-ING-004)

Run `python -m pytest -q tests/test_ingest_feed_outcomes.py`. Terminal events
include `latest_published_utc`: the newest usable feed-supplied publication
timestamp at or before run start, expressed in UTC. The collector checks parsed
entries before the item cap. It ignores missing, unusable, future and update-only
timestamps; a failed attempt or a response with no usable publication date
records JSON `null`, not the collection time. Fixtures verify offset conversion,
cap-independent observation, future and invalid dates, and the distinction
between publication and update dates. These are publisher claims, not
verified event times. No freshness threshold, cross-run state, alerts, or
report changes are introduced.

## Partial-coverage reporting regression (CO-ING-002)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_source_health.py -k distinguishes`. Two offline runs compare a timed-out feed with a valid empty response. Both have the same healthy feed and a baseline term exclusive to the second source. Both can retain the same observed silence candidate, but only the timeout report includes a UTC run-date warning with failed, successful and attempted feed counts. The warning covers that run only, not the whole report window, and does not attribute individual terms to missing coverage. Standalone report generation has no collection result and does not add the warning. Total outages still stop before publishing.

## Deterministic end-to-end regression (CO-E2E-001)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_source_health.py`. The real orchestrator runs against mocked RSS responses and a temporary directory. The populated case verifies 23 articles across two regions and a seeded 20-document baseline, including normalized source IDs, regions, article URLs and the UTC instant represented by the publication timestamp. Check the four analyzer JSON outputs separately from the report: the reporter derives its own results from JSONL. The test asserts a known rising term, a baseline-only term flagged as silent, the expected direction of the sentiment shift, both topic groups, and actual report dates and counts. The one-article case verifies the expected insufficient-data outcomes and the one-document report. Missing scikit-learn is not accepted as an expected skip. These tests do not verify live feeds, ML experiments or performance.

## Same-day feed replay regression (CO-DATA-001)

Run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_pipeline_replay.py`. Replay the two-region RSS fixture in the same UTC partition and verify normalized article identities, all analyzer document counts, and actual Markdown totals and per-source counts. A third poll includes one additional article. Normalization retains the first record for a nonblank source ID and exact URL within each input file; it does not rewrite raw observations, discard records missing identity, merge reports across sources, or deduplicate across dates. A changed article body at the same exact URL remains available in raw data but does not replace the first normalized record in that partition.

## Preserve normalized output on failed replay (CO-DATA-004)

Run `python -m pytest -q tests/test_normalize_atomic.py`. The standalone
normalizer returns nonzero on malformed JSON, keeps the previous destination
byte-for-byte, creates no destination when none existed, and removes its staging
directory on ordinary failures. A failed replace is tested separately. Successful
replays stream and preserve basic destination permission bits, output content,
and same-day deduplication; in-place raw-to-normalized writes are rejected.

Replacement is atomic **per file** on the destination filesystem, not across a
UTC-day partition. A successful earlier file keeps its update, the failed file
keeps its prior bytes, and later files, analysis and reporting are not run.
The check does not cover abrupt process termination, power-loss durability,
concurrent writers, or deployed service permissions. It uses only scratch data.

## Aggregate analysis status regression (CO-OBS-001)

Run `python -m pytest tests/test_pipeline_analysis_status.py -v` and
`python -m pytest tests/test_pipeline_source_health.py -v`. The new offline tests
patch the four analyzer entry points, use a deterministic monotonic clock and capture
pipeline logs. They verify all-success, one/multiple/all-skipped outcomes, names and
counts, fatal exits, unchanged exception propagation, fail-fast ordering, report
generation after PARTIAL/SKIPPED, report suppression after failure, report failure
after PARTIAL, exit codes and absence of the former unconditional success messages.
A separate case checks unchanged report arguments and collection-summary identity.
The existing source-health/replay tests continue to exercise the real analyzers and
reporter with local fixtures. No live feeds or model downloads are required.

Initial validation on December 13, 2026 (America/Chicago), Windows/Python **3.11.1**,
on changes based on `fd69ed5`, subsequently committed as `4d16712` on
`fix/co-obs-001-analysis-status`:

| Check | Result |
| --- | --- |
| Before implementation: existing source-health suite | 23 passed |
| Before implementation: new regression suite | 11 failed, 3 passed; reproduced absent summaries and misleading aggregate success |
| Intermediate run | 13 passed, 1 failed because the test expected one extra clock read on the exception path; assertion corrected |
| Final new status regressions | 14 passed, 0.11 s |
| Final source-health regressions | 23 passed, 2.88 s |
| Full suite with built-wheel directory and offline model settings | Offline-build wheel: 228 passed, 32.72 s; standard isolated wheel: 228 passed, 31.41 s; zero skips and warnings in both runs |
| CI-equivalent Flake8 (`--select E9,F63,F7,F82`) | Passed for every tracked Python file and the new untracked regression file |
| Standard isolated `pip wheel --no-deps` | Initial attempt failed before building because restricted network prevented fetching setuptools; retry with build-dependency network access passed |
| Offline wheel (`--no-deps --no-build-isolation`) | Passed using installed setuptools 84.2.1 and wheel 0.48.0; artifact checked by the full suite |

The standard isolated wheel SHA-256 is
`160f1aa14b5d395d36e95adb9b8d465472b4774aec00009d6f7e6b4d6f8d2255`.
The earlier offline-build wheel SHA-256 was
`b42543086e54b329a641f24f063e26f4a4c641e85cff399eecf4d1b48e37fdc9`.
Python 3.12 was not available in that local Windows environment. The subsequent
operator-reported pre-integration validation for `4d16712` records 228 passes on
Windows, 228 passes with one existing warning on Ubuntu, 14 targeted passes on
both platforms, passing GitHub Actions and all five pre-commit hooks. These are
pre-integration results, separate from the resolved-merge checks below. Inherited
Ruff debt and CO-QUAL-005's previously reported UTC warning remain separate.

### Resolved integration candidate

The uncommitted merge combines feature commit `4d16712` with `origin/main`
`447fa18`. Backup branch `backup/co-obs-001-before-integration` retains `4d16712`.
Fresh Windows validation used the existing `.venv311` (Python 3.11.1):

| Check | Resolved-merge result |
| --- | --- |
| Targeted suites | 14 analysis-status + 1 SQLite recovery + 23 source-health tests passed (38 total, 3.13 s) |
| Standard isolated wheel | Built in a fresh temporary directory with `pip wheel --no-deps` |
| Full suite with the newly built wheel | 229 passed, 31.56 s; zero skips or warnings |
| CI-equivalent focused Flake8 | All tracked Python files passed |
| Pre-commit | Black, isort, Flake8, Bandit and detect-secrets all passed with explicit staged-file scope plus the feature's runner/status tests |

The wheel SHA-256 is
`e465de8375ff5ac803f98504bb9356ad587cefa987527ac3b81a82bad19635b9`.
The first explicit hook run required formatting of the incoming SQLite recovery
test; its AST is identical to `origin/main`, and the formatted test passed again
(1 test, 0.24 s). The final hook run passed without modifying files. Bandit's
configured `-ll` scope covers the three Python files in that hook invocation,
not dependencies or an all-severity repository audit. Temporary process-local
cache paths allowed the hooks to finish without changing their configuration.
Application code and the analysis-status regression file are unchanged from
`4d16712`; archived benchmark JSON is identical to `origin/main`. Ubuntu results
above predate this integration; the resolved candidate was validated on Windows.
The merge remains staged for review, without a merge commit or push.

## SQLite recovery drill (CO-DB-001)

Run `python -m pytest -q tests/test_sqlite_recovery.py`. The drill uses only temporary files and the real schema and DB wrapper. It checkpoints the schema, disables automatic checkpointing in the test connection, and commits a linked run, source, raw item, document and analysis result to the WAL (write-ahead log). Copying just the main file passes SQLite's integrity check but misses the document. The SQLite backup API captures it, and a restore to a third path preserves it even after deletion from the live test database. Verification checks integrity, foreign keys, exact counts and the document returned by a date/source/region query, as well as the raw and analysis result payloads.

For a manual drill, identify the database used by the process being tested and practice on a nonproduction copy. The wrapper's default is `data/chaos_observatory.sqlite3`; do not assume the configured path or the checked-in `storage/chaos.db` is the active database. Use SQLite's online backup API, not a filesystem copy of the main database while it is open in WAL mode. Back up to a new file, restore from that snapshot to a second new file, and validate integrity, foreign keys, expected counts and known records before relying on the backup. Never restore over the live file for a drill. The regression does not verify operational scheduling, retention, production recovery, or the JSONL inputs and report artifacts used by the default pipeline.

## Configuration audit (CO-004)

The former inline service template was copied to an isolated directory with a
`.service` suffix and validated with systemd 257's `systemd-analyze --user verify --man=no`.
Use an existing writable `XDG_RUNTIME_DIR` or provide a temporary one for the
verifier. The unmodified unit failed with `Failed to resolve unit specifiers`;
doubling the inline `date` format percent signs in a scratch copy removed that
static error. No service was installed or started.

Running only the extracted shell with a fixed UTC date, one temporary raw file,
and stub stage commands confirmed that a nonzero collector exit stops publication;
a zero exit calls standalone reporting with fixed paths and 7-day windows, then
retention without `--apply`. This probe does not validate systemd's shell expansion,
sandbox or production behavior. The existing offline pipeline tests cover the
manual runner's real collector-to-reporter coverage handoff.

## Analytical text regressions (CO-DATA-002)

Use the existing Windows `.venv311` (Python 3.11.1) from the repository root:

```powershell
.venv311/Scripts/python.exe -m pytest tests/test_text_cleaning.py -v
.venv311/Scripts/python.exe -m pytest tests/test_ingest.py tests/test_ingest_workers.py tests/test_ingest_fetch_jobs.py tests/test_ingest_concurrent.py tests/test_ingest_logging.py tests/test_pipeline_source_health.py tests/test_pipeline_replay.py tests/test_pipeline_analysis_status.py tests/test_topic_convergence.py -q
```

The new suite covers plain/HTML equivalence, nested and malformed tags, hidden
sections/comments, bounded entity decoding, CDATA, URL punctuation/tracking,
Unicode, mathematical comparisons, both explicit footer rules and legitimate
privacy prose, plus actual feedparser Atom records and known structured text segments.
It also verifies original summaries/titles and metadata, body/text
consistency, quality flags, missing versus cleaned-empty bodies, retained documents,
byte-identical repeated normalization and same-day first-row deduplication. No existing
assertions were weakened. The checkout script entry point and the wheel's inclusion
of `ingest/text_cleaning.py` are checked explicitly.

The end-to-end fixture runs real collection, normalization, all four analyzers and
weekly reporting over synthetic RSS with 23 current documents and a seeded
20-document baseline, in sequential and concurrent ingestion modes. Reporter and
frequency-drift token counts exclude `href`, `noreferrer`, `noopener`, `nbsp`,
`utm_source` and `_blank`, while retaining 23 occurrences of readable discussion
text. No statistical formula or tokenization code changed.

Before/after example (`summary` remains the original markup):

```html
<p>Weekly <strong>podcast</strong> discussion &amp; international analysis.</p>
<p><a href="https://example.invalid/?utm_source=feed" rel="noopener noreferrer"
target="_blank">Listen to the guest</a>&nbsp;and continue.</p>
```

```text
Weekly podcast discussion & international analysis.
Listen to the guest and continue.
```

The raw normalizer at base `12c3bc7` contributes one each of `href`, `noreferrer`,
`noopener` and `nbsp` to report tokenization for this example. The cleaner removes
those occurrences and preserves one each of `podcast` and `guest`. Ordinary prose
containing strong, target, blank, style or link is retained. Literal escaped HTML
examples are treated as markup; deeper-than-double encoding, unknown unpaired tags,
ambiguous angle notation, unsupported non-string content containers and unrecognized
footer layouts need separate review. This is text extraction, not security sanitization.

Both ingestion-mode cases initially failed because the test read the nested raw
item as a flat row; the fixture assertions were corrected. A manual malformed-declaration probe exposed
HTMLParser's assertion and an unclosed-comment probe exposed hidden-text leakage;
new tests now cover both. An intermediate declaration test expected an extra space
that punctuation normalization correctly removes. Initial hooks required formatting,
line-length fixes and explicit fixture reuse; subsequent hooks pass. These failures
are development history, not remaining accepted failures.

Final validation on December 13, 2026 (America/Chicago), on uncommitted
`fix/co-data-002-text-normalization` changes based on current `origin/main`
`12c3bc7`, using Windows `.venv311` / Python 3.11.1:

| Check | Actual result |
| --- | --- |
| Text-cleaning suite | 74 passed; includes both pipeline ingestion modes |
| Ingestion, replay, source-health, analysis-status, topic and cleaning selection | 264 passed, 5.35 s |
| Fresh isolated wheel and full offline suite | 303 passed, 31.48 s; all 229 existing tests retained, zero skips/warnings |
| Packaging | Standard `pip wheel --no-deps` passed; artifact test requires the new module |
| Focused CI-equivalent Flake8 | Every tracked Python file plus both new untracked Python files passed |
| Configured hooks | Black, isort, Flake8, Bandit (`-ll`) and detect-secrets run explicitly over changed/new files |

Wheel SHA-256:
`3b38585d15574fb29230ba0bc40fd8d4789c3a2c7912308ed8e5f296ab2e2779`.
The initial 294-test wheel run passed before the final malformed-input and Atom
coverage was added; the final 303-test run supersedes it. Python 3.12 execution
of this change remains pending the existing CI matrix; a local Python 3.11 pass
does not clear CO-QUAL-005's inherited 3.12 UTC warning. No current historical-corpus
repair percentage, analytical-accuracy gain or production throughput is validated.

### Historical corpus replay

The independently audited 6,841-document snapshot has not been supplied for replay
in this change. Existing local operational artifacts are preserved. Do not infer
real-corpus cleanup rates from synthetic fixture results. To validate a supplied raw
snapshot without overwriting current artifacts, set its directory explicitly and
create fresh temporary output. This example expects UTC-day subdirectories:

```powershell
$historicalRawRoot = 'D:/supplied-corpus/data/raw'
$historicalWorkRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('chaos-text-review-' + [guid]::NewGuid().ToString('N'))
$historicalOutRoot = Join-Path $historicalWorkRoot 'normalized-v2'
New-Item -ItemType Directory -Path $historicalOutRoot | Out-Null
Get-ChildItem -LiteralPath $historicalRawRoot -Directory | Sort-Object Name | ForEach-Object {
    .venv311/Scripts/python.exe -m ingest.normalize --in $_.FullName --out (Join-Path $historicalOutRoot $_.Name)
    if ($LASTEXITCODE -ne 0) { throw 'Historical normalization failed' }
}
Write-Output $historicalWorkRoot
```

For a flat supplied JSONL directory, invoke the module once with that directory and
the new output directory. Hash input files before and after; record the code revision,
version, partition/source counts, exact identity sets, existing deduplication exclusions
and all quality-flag totals. Compare sampled bodies/titles to raw summaries, including
every cleaned-empty case and examples from each language/source. Confirm retained
documents, source metadata, URLs and date windows; examine false-positive footer
removal and meaningful-text loss. Review analytical changes against equally normalized
current and baseline partitions. If generating review reports, explicitly direct
`report.weekly_report --normalized-dir` to the temporary root and `--outdir` to a
different fresh directory, with fixed report/date windows. Do not run the scheduled
pipeline or replace existing raw, normalized, report, database or benchmark artifacts.
Historical reconstruction and cross-day deduplication are separate work.

### Synthetic normalization overhead

A local Windows/Python 3.11.1 comparison uses a 5,000-row, 1,696,390-byte generated
JSONL file: one plain-text and three HTML/podcast/multilingual/URL cases repeated
with unique exact document URLs. It compares `normalize_file()` from base `12c3bc7`
to version 2, including JSONL I/O, serialization and quality metadata. One warm-up
per implementation is followed by five measured runs, alternating execution order.
Only a temporary input/output directory is used; no operational corpus or existing
CO-PERF-001 campaign is rerun. The baseline and new implementation each emit all
5,000 rows. This measures the whole normalization change, not parser time alone.
Final measured durations in seconds, preserving execution-order-independent trial
indices within each implementation:

| Implementation | Trial 1 | Trial 2 | Trial 3 | Trial 4 | Trial 5 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `12c3bc7` | 0.097996 | 0.091570 | 0.090989 | 0.094415 | 0.092813 | 0.092813 |
| Version 2 | 0.506840 | 0.498168 | 0.498638 | 0.503440 | 0.502590 | 0.502590 |

The normalization stage is **5.42× slower** for this synthetic mix, an additional
0.410 seconds per 5,000 rows, or approximately **0.082 ms/document**. This is a
material relative normalization-stage regression from doing extraction and recording
provenance; it is not a measured whole-pipeline slowdown. An earlier implementation
probe observed medians 0.091125/0.485942 seconds before the final malformed/Atom
handling. No production-throughput or historical analytical-improvement claim is
made. Processing remains streaming by row, with the
existing per-file exact-identity set; it does not load the whole corpus into memory.

### Shared service entry point

Run `python -m pytest -q tests/test_pipeline_source_health.py -k oneshot`.
The offline probe reads the template's command sequence, uses the actual Python
entry points with synthetic feeds and temporary paths, and checks the partial
warning, total-outage stop and dry-run retention. Static verification on
systemd 257 used a scratch unit with only the interpreter path redirected to
the test virtualenv. These checks do not start a service or validate the host's
service account, sandbox, writable paths or timer.

Both Ubuntu CI jobs also run a required `systemd-analyze --user verify --man=no`
step against a temporary `.service` copy. The check substitutes an executable
placeholder for the deployment Python path, leaving the unit and command arguments
otherwise unchanged. The exact CI step passed the current template on systemd 257
and rejected the pre-fix template at `447fa18` for unescaped unit specifiers.
This is a static check; it neither installs nor starts the unit.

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

## CO-PERF-001 Windows implementation validation (historical)

Local validation on December 11, 2026 (America/Chicago; artifact timestamps use UTC)
used Windows, Python **3.11.1**, pytest 9.2.0 and code through `3d06b06`.
Python 3.12 was not available locally. At that stage, final independent 3.12 results
were pending; the closure evidence below now supplies them for `4b6948d`.
Historical totals above remain tied to their own commits.

| Check | Actual local result |
| --- | --- |
| Full suite with final wheel supplied | **214 passed, 0 skipped, 30.58 seconds** |
| Ten consecutive ingestion suites after logging and benchmark implementation | **147 passed per run; 1,470 successful test executions, zero failures**; mean pytest-reported duration 1.885 seconds |
| Source-health integration | **23 passed**; fixture cases run with workers 1 and 4 |
| Benchmark harness contracts | **13 passed**; local HTTP only, no public requests |
| Ruff baseline comparison | **31 existing diagnostics unchanged** by rule and mapped location across the frozen scope; no new findings |
| Bandit recursive `ingest/` | **0 findings**, 712 scanned lines, no disabled checks |
| Benchmark source-only Bandit | **0 findings**, 946 scanned lines; three reviewed, line-specific subprocess annotations |
| Dependency integrity | `python -m pip check` passed |
| Wheel | Standard isolated `pip wheel --no-deps` build passed; artifact tests and isolated wheel imports of collector, events and scheduler passed |
| CLI | Collector `--help` passed; worker default remains 1 |

The wheel SHA-256 is
`f47391fcfb0007d43a17395069a7654e173c31b6add5c679b8d9078869c9e75e`.
Builds used new ignored source-copy/output directories to preserve checkout metadata.
Without `CHAOS_TEST_WHEEL_DIR`, the existing artifact test remains an intentional skip.
The existing `datetime.utcnow()` warning is relevant to Python 3.12; this local 3.11
run does not clear CO-QUAL-005. No unrelated lint debt was automatically fixed.

Concurrency tests use events, barriers and injected clocks rather than performance
thresholds. They cover actual parallel work, capacity, host normalization/exclusion,
cooldowns including failures, independent-host progress, bounded ordering, record
equivalence, thread ownership, exception propagation and executor cleanup. Existing
pipeline health and same-day replay cases run in both execution modes.

`tests/test_ingest_logging.py` first reproduces the old large-stdout/split-newline
failure in a real merged pipe. Sequential and concurrent subprocess collection then
verify every success, failure, parser warning, start and summary physical line with
`json.loads()`, including Unicode and preserved summary fields. Unit-only mocked
printing would not establish this property.

`tests/test_benchmarks.py` exercises the real Requests/feedparser path on distinct
loopback hostnames, ordered canonical hashes, summary outcomes, explicit unavailable
resource values, seeded rotation, warm-up separation, malformed-log counting,
credential rejection, isolated output paths and simulated live access-denial stops.
CI does not issue public-feed benchmark requests.

Reproduce the local gates in Bash from an activated environment:

```bash
git diff --check
for run in $(seq 1 10); do python -m pytest tests/test_ingest*.py -q || exit 1; done
python -m pytest tests/test_pipeline_source_health.py -q
python -m pytest tests/test_benchmarks.py -q
python -m bandit -r ingest/
python -m bandit benchmarks/*.py
python -m ruff check ingest/ benchmarks/*.py tests/test_ingest*.py \
  tests/test_benchmarks.py tests/test_packaging.py tests/test_pipeline_source_health.py --statistics
python -m pip check
WHEEL_DIR=$(mktemp -d)
python -m pip wheel --no-deps . --wheel-dir "$WHEEL_DIR"
CHAOS_TEST_WHEEL_DIR="$WHEEL_DIR" python -m pytest -q
python -m ingest.rss_collector --help
```

On Windows, expand test/source paths explicitly (for example using `rg --files`)
and use UTF-8 mode for validators. Ruff still exits nonzero for the acknowledged
baseline debt; compare its diagnostics rather than treating that as a clean lint pass.
Scope benchmark code scans to its Python source
files: recursive scans of generated `benchmarks/results/` also traverse retained
build copies of unrelated packages and do not describe the benchmark implementation.

The [benchmark guide](benchmarks/README.md) defines standard and smoke workloads,
canonicalization exclusions, clock provenance, publisher cooldowns, metadata and
statistics. The [performance report](docs/performance/CO-PERF-001.md) records the
accepted controlled campaign, the preserved failed coarse-clock audit, live evidence,
recommendations, independent acceptance and remaining raw-archive follow-ups.

## Final independent Ubuntu acceptance and local closure

The operator supplied independent measurements for `4b6948d` on Ubuntu VMware,
Python 3.12.16, 2 vCPUs and approximately 15 GiB RAM: **214 passed, zero failed/skipped,
one warning, 10.61 seconds**, successful wheel build, passing dependency integrity,
and zero Bandit findings over **1,658 lines**. The warning remains the deprecated
`datetime.utcnow()` path in `ml/ml_sentiment_shift.py` (CO-QUAL-005). The pre-import
working tree was reported clean with branch divergence 0/0.

Independent campaigns comprise **20 controlled measured runs + four warm-ups** and
**12 live measured runs**. Controlled equivalence is true and every supplied
controlled integrity counter is zero. Invalid structured log records are zero in
both modes. The 75% controlled success rate is intentional fixture failure coverage;
the live rate is 97.5%. Live overlap/cooldown and controlled-equivalence are null
(unmeasured/not applicable), never substituted with zero.

The [controlled](docs/performance/evidence/ubuntu-controlled.json) and
[live](docs/performance/evidence/ubuntu-live.json) raw Ubuntu exports are available.
The [typed summary](docs/performance/evidence/ubuntu-acceptance-summary.json) and its
Markdown tables were rendered earlier from the supplied statistics. The summary
passes its Draft 2020-12 schema and semantic checks. Full campaign-schema
validation and failure-identity verification across the twelve live runs remain
pending. Closure used existing measurements.

Fresh local closure on the same unchanged implementation (Python 3.11.1) passed
**214 wheel-inclusive tests in 30.38 seconds**, with ten consecutive **147-test**
ingestion runs (1,470 passes, zero failures). The fresh isolated wheel SHA-256 is
`a8f2543e95c6bd095899188b30b830b1f6debc8f4935fe7410abdb00c9b9fec3`.
Dependency integrity and recursive source Bandit passed: **zero findings, 1,658 lines**,
three existing reviewed subprocess annotations. Generated build/validator artifacts
under `benchmarks/results/` were excluded, not historical source code remediated.

### Ruff scope and provenance

The closure's exact expanded scope yields **29 inherited findings on Windows**:
UP006 14, UP035 6, RUF059 4, UP045 3 and UP017 2. Unix adds **three inherited EXE001**
conditions: unchanged shebangs and Git mode `100644` in `ingest/rss_collector.py`,
`ingest/normalize.py`, and `tests/test_ingest.py`. Ruff documents that EXE001 is not
enforced on Windows. The original narrow Unix 23 becomes expanded baseline 33 by
adding ten inherited normalizer findings; removing BLE001 yields final **32**.
The same-tool source/line comparison against `e52820d` matches every current diagnostic
and finds no new ones. No code-quality remediation is needed or performed.
The earlier local 31-finding scope additionally included two pipeline-health findings.
See [the complete provenance record](docs/performance/evidence/static-analysis-provenance.json).

The schema validator was installed only into an ignored temporary tooling target;
application dependencies and Python source are unchanged. Engineering validation is
complete on the supplied independent evidence and local checks; deployment/integration
approval, raw campaign validation and source-health follow-up remain separate.


## Atomic weekly report publication (CO-REP-001)

Run `python -m pytest -q tests/test_weekly_report_atomic.py tests/test_normalize_atomic.py`.
Offline fault injection writes a prefix and raises an I/O error. The reporter
must retain the prior Markdown byte-for-byte (or leave no report if none
existed), remove its staging data, and emit no `weekly_report_written` event.
The success case checks rendered text, ordinary permissions on POSIX, and the
unchanged event payload. Both documented Python script entry points are tested
without relying on an editable installation. Normalization regressions check
the shared staging helper independently.

Publication is atomic for one file on a supporting filesystem. This does not
provide cross-stage rollback, concurrent-writer coordination, preservation of
hard links or extended permissions, or durability after power loss.


## Reproducible weekly report rankings (CO-REP-002)

Run `python -m pytest -q tests/test_weekly_report_ranking.py`. The fixture
contains 32 current sources and terms and 17 baseline-only terms, all tied
within their own ranking. Separate report processes load equivalent JSONL
partitions created in opposite order (simulating reconstruction) with two
`PYTHONHASHSEED` values. Fixing the report clock isolates ranking from
the intentionally time-dependent generation timestamp. Require identical
Markdown and the exact 25 source, 30 top-term, 25 drift and 15 silence
rows, with tied entries selected by ascending label or term. A second
test checks mixed counts and scores to confirm primary descending rank
is retained. Before the fix both tests failed, despite equal input counts.

This test covers weekly Markdown ranking only. It does not establish
byte-identical reports for different generation timestamps, analyzer CLI
determinism, or filesystem backup/recovery. No corpus migration or
production performance benchmark was performed.
