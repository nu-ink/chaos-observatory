# Roadmap

Priority order: P0 unblocks reliable validation; P1 strengthens the core pipeline; P2 evaluates experimental ML; P3 broadens coverage. Check off an item only when its completion criteria have evidence. See [testing](TESTING.md) and [known issues](KNOWN_ISSUES.md).

## P0 — Build and regression gate

- [ ] **Correct GitHub Actions and Python compatibility.** Align the CI matrix with the project's Python 3.11+ requirement; run lint and pytest on 3.11 and 3.12. The workflow now bootstraps runtime directories, and its commands pass locally on both matrix versions; verify the first hosted Actions run before closing.
- [ ] **Run the complete regression test suite.** Repeat from a clean checkout on the CI matrix and record commit, versions, and results. Latest local evidence: 59 passed on each of Python 3.11 and 3.12 using the workflow test commands; hosted matrix results are still to be verified.

## P1 — Core reliability and operations

- [ ] **Audit the existing architecture and technical debt.** Trace stage inputs/outputs, configuration ownership, service entry points, and storage boundaries. Record findings and next decisions in [Architecture](ARCHITECTURE.md) and [Known Issues](KNOWN_ISSUES.md).
- [ ] **Test end-to-end pipeline execution.** Run fixtures through the real orchestrator with temporary paths; verify normalized data, analyzer behavior and report output without network or production storage.
- [ ] **Establish performance baselines.** Record stage times, throughput and peak memory using a fixed fixture and documented environment; compare like for like.
- [ ] **Implement source health monitoring.** Separate fetch failures from valid empty feeds, stale data, parser warnings and recovered sources; verify alerts with offline fixtures.
- [ ] **Validate normalization and deduplication.** Define stable article identity and timestamp rules, test reruns and duplicate source entries, and verify the effect on analyzer counts.
- [ ] **Implement database backup and recovery testing.** Restore to a new temporary database, check integrity and row counts, and run representative queries before considering recovery verified.

## P2 — Research validation

- [ ] **Assess existing machine learning components.** Compare each experiment against a simple baseline on held-out evidence; document metrics, data and limitations in [Research](RESEARCH.md).

## P3 — Coverage

- [ ] **Expand geographic and news coverage.** The first four additions (USGS, AllAfrica, MercoPress, Bank of Japan) are complete. Before the next batch, address duplicate polling and review region balance, terms and attribution. GDACS and CNA Asia remain candidates, not enabled feeds.

## Maintenance

Keep changes scoped to one major fix per scheduled day. Update only the docs affected by a verified fix, in the same commit. Record shipped work in [Changelog](CHANGELOG.md); do not record a planned change as completed.
