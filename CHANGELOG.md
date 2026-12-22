# Changelog

Record completed changes only. Entries use UTC dates, newest first. Link to a commit or test evidence where available.

## 2026-12-22

- CO-REP-002: make weekly report ranking cutoffs reproducible across JSONL file order and Python hash seeds. Equal source counts, term counts, drift scores and baseline silence counts use ascending labels or terms as tie-breakers. Thresholds, primary scores and report caps are unchanged. See [offline ranking regressions](TESTING.md#reproducible-weekly-report-rankings-co-rep-002).

## 2026-12-21

- CO-REP-001: publish weekly Markdown only after the full file has been written and closed. A failed write leaves the previous report intact and emits no publication event. The report and normalizer share the same staging helper; report content and paths are unchanged. See [offline tests](TESTING.md#atomic-weekly-report-publication-co-rep-001).

## 2026-12-20

- CO-DATA-004: stage normalized JSONL before replacing one destination at a time. Failed replays preserve the prior file and stop later pipeline stages. [Offline checks](TESTING.md#preserve-normalized-output-on-failed-replay-co-data-004) cover malformed input, failed replacement, cleanup, deterministic success and the limits of per-file replacement.

## 2026-12-19

- CO-ING-004: record the newest usable per-feed publication time in terminal collection logs without changing ingestion, reports or registry. [Offline tests](TESTING.md#per-feed-freshness-evidence-co-ing-004) cover date offsets, item caps, unusable dates and update-only Atom entries. No alert policy or historical state.

## 2026-12-18

- CO-PKG-002: declare the RSS collector's direct dependencies in the main wheel and test both wheel metadata and the installed CLI outside the checkout. Existing ML dependency declarations and Scout packaging are unchanged. See [Testing](TESTING.md#collector-wheel-requirements-co-pkg-002).

## 2026-12-17

- CO-ING-003: classify per-feed terminal events without changing their names or collection results. Distinguish valid empty feeds from capped output, invalid feeds, fetch exceptions and local processing errors, and carry parser warnings on the terminal event. [Offline tests](TESTING.md#per-feed-diagnostics-co-ing-003) cover both worker modes.

## 2026-12-16

- CO-004: require static systemd template verification in both Ubuntu CI jobs. The CI step passed the current unit and rejected the former unescaped date specifiers on systemd 257. No service, schedule, or runtime behavior changed. See [Testing](TESTING.md#shared-service-entry-point).

## 2026-12-15

- CO-CI-001: make the wheel-content check fail in GitHub Actions if the artifact directory is unset, blank, or does not contain exactly one matching wheel. Local source-only runs can still skip it. Added seven guard regressions; the missing-directory reproduction changed from skipped to failed on both Python versions. See [Testing](TESTING.md#packaging-regression-co-pkg-001).

## 2026-12-14

- CO-004: use the shared pipeline runner from the checked-in systemd oneshot template, followed by dry-run retention only after success. Remove the inline shell and unused configuration environment variable. A systemd 257 static check and four offline service-sequence cases passed, confirming partial warnings, total-outage aborts and non-destructive retention. Full regression: 307 passes on Python 3.11 and 3.12, plus focused lint, editable install and wheel build. No host deployment or performance measurements.

## 2026-12-13

- CO-DATA-002: add standard-library analytical text extraction and normalization version 2. Clean title/body fields, preserve original summaries and identity metadata, retain changed titles, and report body quality indicators. Controlled fixtures cover HTML/entities, URLs, conservative footer removal, Unicode, malformed input, idempotence and real pipeline token counts. Preserve same-day deduplication, empty-body documents, ingestion concurrency and analysis status behavior. Existing operational data and archived measurements are not replaced. Validation and synthetic overhead are recorded in [Testing](TESTING.md#analytical-text-regressions-co-data-002); real-corpus review remains pending.
- Local Python 3.11.1 validation: all 229 existing tests plus 74 new tests pass (303 total, no skips/warnings) with a freshly built wheel; targeted selection: 264 passed. All five hooks and focused CI-equivalent Flake8 pass. The synthetic 5,000-row normalization median rose from 0.093 s to 0.503 s (about 0.082 ms/document extra); production timing, the independently audited corpus and Python 3.12 execution remain pending.
- CO-OBS-001: replace unconditional aggregate analysis/pipeline success messages with AnalysisSummary and SUCCESS/PARTIAL/SKIPPED/FAILED logging, including analyzer counts, names and execution duration. Exit 2 keeps its warning and continues to reporting; fatal exits retain RuntimeError/fail-fast behavior and unexpected exceptions propagate. Nonfatal process exits remain 0; fatal analysis/report failures remain 1. Report arguments, collection metadata and source-health behavior are preserved.
- Initial local Windows/Python 3.11.1 validation on changes based on `fd69ed5`, subsequently committed as `4d16712`: 14 new regressions, 23 source-health tests and the full 228-test wheel-inclusive suite pass, with zero skips/warnings; CI-equivalent focused Flake8 passes. The new tests reproduced 11 failures before implementation. Standard wheel isolation initially failed with restricted network access, then passed when build-dependency access was available; offline construction also passed. Python 3.12 execution was pending at that stage. Subsequent operator-reported pre-integration results record 228 passes on Windows and Ubuntu (one existing Ubuntu warning), 14 targeted passes on each, passing GitHub Actions and all five pre-commit hooks. See [Testing](TESTING.md#aggregate-analysis-status-regression-co-obs-001) for provenance and the intermediate test correction. CO-OBS-001 remains on its feature branch pending integration review.
- CO-004 configuration audit: document CLI and YAML ownership, JSONL and SQLite boundaries, and the scheduled template's missing collector-summary handoff. Static verification on systemd 257 rejected the template's unescaped date formats; a scratch copy passed after escaping them. Shell-only probes and 215 regression tests on each of Python 3.11 and 3.12 passed, alongside focused lint, editable install and wheel build. No application code or service changed; scheduled runtime and performance were not measured. See [Architecture](ARCHITECTURE.md#configuration-and-storage-ownership-co-004).

## 2026-12-12

- CO-PERF-001 engineering acceptance: incorporate operator-supplied Ubuntu/Python 3.12.16 evidence for `4b6948d` (32 measured runs, four warm-ups; controlled/live medians at eight workers 1.231/24.915 seconds; zero invalid structured records in both modes). Prefer eight workers operationally while retaining default one. Independent wheel-inclusive regression: 214 passed, one existing UTC warning; security: zero findings over 1,658 lines. The raw controlled and live Ubuntu exports accompany this change. Campaign schema validation and failure-identity verification across the twelve live runs remain open. Deployment and integration require separate approval.
- Closure Ruff provenance compares identical scopes against pre-project `e52820d`: expanded Unix baseline 33 → final 32 (29 emitted on Windows plus three inherited Unix-only EXE001 conditions). No newly introduced findings or quality remediation. Updated all project guides and typed summary evidence; historical measurements and registry are preserved.

CO-PERF-001 feature-branch work performed December 11 in America/Chicago; commit and artifact dates below use UTC.

- `5a18d51` removed mutable feedparser User-Agent state; `de3c703`/`53898e9` added strict CLI/YAML worker resolution with default 1 and configured/effective mode logging.
- `755e26c` isolated indexed fetch jobs/results and retrieval timing. `3b43bad` added host-aware thread-pool scheduling, post-completion cooldown, bounded ordered results, main-thread persistence/accounting, and performance telemetry.
- `840cfc8` fixed CO-OBS-002 with complete flushed JSONL event emission and merged-pipe subprocess regressions; `b42e99f` verifies collection-thread event ownership. Raw data and historical benchmark logs are preserved.
- `e2c5ee4` added controlled/live benchmark tooling, loopback workloads, rotated repetitions, resource metadata, ordered SHA-256 equivalence and packaging coverage. The first standard audit failed on five coarse-clock observations and is retained as failed evidence.
- `3d06b06` moved scheduler/audit deadlines to a high-resolution monotonic clock and distinguished abandoned timeout handlers from client concurrency. A fresh controlled campaign passed: five measured repetitions per 1/2/4/8 workers, zero integrity violations, medians 2.732/1.914/1.566/1.391 seconds.
- Updated architecture, testing, research, source-health issues and performance documentation. Initial final local Python 3.11.1 validation: 214 tests passed with the built wheel, plus ten consecutive 147-test ingestion runs. Independent final Python 3.12/repeated live VM evidence was pending at that stage; it is incorporated in the closure entry above. No merge or default-worker change.
- CO-DB-001: Verify SQLite backup and restore using a temporary database and the real schema and wrapper. The online backup API preserved committed WAL rows that a main-file-only copy lost despite passing integrity checks. A separate restored database passed integrity, foreign-key, row-count and query checks. All 77 tests passed on Python 3.11 and 3.12, along with focused lint, editable install and wheel build. No changes to runtime behavior, production backups or performance measurements. See [Testing](TESTING.md#sqlite-recovery-drill-co-db-001).

## 2026-12-11

- CO-DATA-001: Keep the first normalized row for each exact source/URL pair per input file. Raw observations, cross-source entries and rows missing identity are preserved. In the offline two-region fixture, the unmodified report inflated 23 current articles to 46 on replay; after the fix it stayed at 23, then reached 24 when a new article arrived. Analyzer counts agreed and the 20-document baseline was unchanged. Both Python 3.11 and 3.12 passed 76 tests, editable install, wheel build and focused lint. No cross-day deduplication or performance measurements.

## 2026-12-10

- CO-ING-002: Add a UTC run-date coverage warning to weekly reports generated after partial feed failures. The collector passes its run summary directly to the reporter through the orchestrator; CLI output and exit codes are preserved. Paired offline cases reproduced the same silence candidate for a timeout and a valid empty response, then verified that only the timeout gets the warning. Total failure still prevents publishing. The full suite passed 74 tests on Python 3.11 and 3.12; editable install, wheel build and focused lint passed on both. The warning does not track historical coverage or attribute individual terms. Performance was not measured.

## 2026-12-09

- CO-E2E-001: Added deterministic end-to-end coverage for normalized metadata, independent output from all four analyzers, and weekly Markdown counts. Preserved the eight source-health cases and added explicit insufficient-data checks to the one-article case. A scratch-only experiment that omitted frequency drift passed the old tests but failed the expanded tests. The unmodified pipeline passed all 71 regression tests, editable install, wheel build and focused lint on Python 3.11 and 3.12. No production-code changes or performance measurements.

## 2026-12-08

- CO-002: Run health-check tests in a temporary project and remove the CI runtime-directory bootstrap. The test uses the real preflight CLI and verifies it still fails when a required directory is missing. The unmodified test failed from a fresh checkout; the updated full suite passed 70 tests on both Python 3.11.18 and 3.12.16, with no checkout runtime directories or database changes. Editable installs, wheel builds and focused lint passed on both versions. Performance was not measured.

## 2026-12-07

- CO-ING-001: Stop the deterministic pipeline before normalization or report generation when no feed is usable. Report attempted, successful and failed feed counts. Valid empty feeds and partial outages still proceed. Added offline pipeline tests for populated, empty, partial, malformed, unconfigured and total-outage cases. The baseline reproduced a false success with existing raw data; the patched suite passed all 69 tests on Python 3.11 and 3.12. Performance was not measured.

## 2026-12-06

- CO-PKG-001: Configured setuptools package discovery, excluded runtime data and logs from wheels, and added editable-install and wheel validation to CI on Python 3.11 and 3.12.

## 2026-12-05

- Updated GitHub Actions for Python 3.11 and 3.12: focused syntax/undefined-name lint, runtime-directory setup and full pytest on pushes and pull requests. Added a workflow regression test. Both matrix versions passed locally and in [hosted CI](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890) (59 tests each).

- Added four enabled feeds: USGS magnitude 4.5+ earthquakes, AllAfrica, MercoPress Latin America, and Bank of Japan. Added four offline tests that cover collection and normalization. Full suite: **58 passed** on Python 3.12 after creating the required runtime directories in the test checkout. [Feed and test commit](https://github.com/nu-ink/chaos-observatory/commit/70ccc92a6104a137062438ed3dbac2ebb5e9ce11).
- Clarified README setup, CLI behavior, test instructions and systemd scheduling. Validated shell syntax for 19 embedded command examples. [README commit](https://github.com/nu-ink/chaos-observatory/commit/7deb4ae802c6c9321a69dd374f529d64789366e8).
- Established the project roadmap, known-issues register, architecture guide, test procedures and research notes, with a documentation index in the README.
