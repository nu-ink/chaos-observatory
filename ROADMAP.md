# Roadmap

Priority order: P0 unblocks reliable validation; P1 strengthens the core pipeline; P2 evaluates experimental ML; P3 broadens coverage. Check off an item only when its completion criteria have evidence. See [testing](TESTING.md) and [known issues](KNOWN_ISSUES.md).

## P0 — Build and regression gate

- [x] **Correct GitHub Actions and Python compatibility.** The hosted matrix ran lint and pytest on Python 3.11 and 3.12. [Verification](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890).
- [x] **Run the complete regression test suite.** Hosted baseline for commit `74db414`: 59 passed on both Python 3.11.18 and 3.12.16. [Verification](https://github.com/nu-ink/chaos-observatory/actions/runs/47532905890).

- [x] **CO-002: Isolate health-check regression tests.** Full pytest runs from a fresh checkout without creating runtime directories first. See [Testing](TESTING.md).

## P1 — Core reliability and operations

- [x] **CO-SRC-002: Complete local Scout v1.0 engineering validation.** Independent discovery, bounded public-only retrieval, dedicated SQLite histories, evidence-aware scoring, probation, explicit human admission and replacement vacancies are implemented. Windows validation: 142 Scout tests and all 371 regressions pass with a fresh isolated wheel; all five hooks pass. Synthetic 40–1,000-candidate trials are recorded in [validation evidence](docs/scout/VALIDATION.md). Python 3.12 CI and field qualification remain separate gates.
- [ ] **CO-SRC-002: Validate live source research and probation.** Review real publisher terms/seed approvals, classifications and coverage objectives, then observe at least fourteen days of independent retrieval evidence. Offline fixtures cannot complete this gate. Production registry changes require separate human review.
- [ ] **Scout expansion follow-ups.** Review long-term history archival, larger registry memory use, cohort/campaign budgets and independently validated source-selection bias before scaling operational coverage. Semantic/near-duplicate matching and automatic production admission are not implemented.

- **CO-PKG-001: Repair package discovery.** Explicit package discovery, editable install, wheel build and artifact checks are implemented. See [testing](TESTING.md) for the matrix verification.

- [x] **Audit pipeline configuration and storage boundaries (CO-004).** The [architecture audit](ARCHITECTURE.md#configuration-and-storage-ownership-co-004) traces stage inputs and outputs, effective settings, manual versus scheduled entry points and SQLite boundaries.
- [ ] **Unify manual and scheduled pipeline orchestration (CO-004 follow-up).** Preserve defaults and dry-run retention; verify partial-coverage warnings and total-outage behavior for the scheduled path before deployment.
- [x] **CO-E2E-001: Test end-to-end pipeline execution.** The offline fixture checks raw and normalized records, all four deterministic analyzers, and weekly report contents. See [Testing](TESTING.md).
- [x] **CO-OBS-001: Correct aggregate analysis and pipeline completion status.** Implemented in feature commit `4d16712`; integration into main remains pending review. AnalysisSummary and outcome-aware logs distinguish successful, partial, skipped and failed analysis without changing nonfatal reporting or process exit codes. Initial local validation: 14 new regressions, 23 source-health cases and 228 full-suite passes; focused Flake8 and standard isolated wheel build pass. Subsequent operator-reported pre-integration Windows/Ubuntu regressions, GitHub Actions and five hooks pass; retain the existing Ubuntu warning. See [Testing](TESTING.md#aggregate-analysis-status-regression-co-obs-001).
- [ ] **Establish performance baselines.** Ingestion controlled/live baselines are established from local evidence and supplied independent Ubuntu summaries under CO-PERF-001. Raw campaign schema validation, per-run failure-identity verification and non-ingestion stage baselines remain open; compare like for like.
- [ ] **Implement source health monitoring.** Separate fetch failures from valid empty feeds, stale data, parser warnings and recovered sources; verify alerts with offline fixtures. CO-ING-001 stops reports on total outages; CO-ING-002 discloses partial coverage for the current run. Historical coverage, staleness tracking, recovery and alerting remain open.
- [ ] **Validate normalization and deduplication.** Define stable article identity and timestamp rules, test reruns and duplicate source entries, and verify the effect on analyzer counts. CO-DATA-001 covers same-day exact source/URL replays in normalized output; broader identity and timestamp rules remain open.
- [x] **Implement database backup and recovery testing (CO-DB-001).** The offline SQLite drill restores to a separate path and verifies committed WAL rows, integrity, foreign keys, counts and a representative query. Automated backup scheduling and a recovery drill for JSONL files and other artifacts are not covered.

## CO-PERF-001 — integration gates

- [x] Remove mutable parser User-Agent state (`5a18d51`).
- [x] Resolve bounded CLI/YAML worker configuration (`53898e9`), preserving default 1.
- [x] Isolate typed sequential fetch jobs/results and timing (`755e26c`).
- [x] Implement hostname eligibility, per-host cooldown and bounded ordered results (`3b43bad`).
- [x] Validate worker limits, output order, failures, thread ownership, cleanup and pipeline replay with offline tests.
- [x] Reproduce and fix merged structured-log corruption (`840cfc8`); preserve historical evidence.
- [x] Implement and test isolated controlled/live campaigns, resource metadata, ordered hashes and statistics (`e2c5ee4`).
- [x] Execute local controlled measurements: five measured repetitions plus warm-up per 1/2/4/8-worker configuration. See the [performance report](docs/performance/CO-PERF-001.md).
- [x] Incorporate independent Ubuntu/Python 3.12.16 controlled and repeated live summaries at `4b6948d`: 32 measured runs plus four warm-ups, 214 regression passes, successful packaging/dependencies, zero Bandit findings.
- [x] Verify the measured operational candidate from supplied evidence: eight workers, 53.591% live median improvement, observed peak RSS 476.5 MiB, consistent 97.5% live success, controlled equivalence/integrity and zero invalid logs in both modes.
- [x] Complete equivalent-scope Ruff provenance: Unix expanded baseline 33 → final 32, no new findings; retain inherited debt.
- [x] Validate typed summary evidence under the explicitly allowed raw-unavailable fallback and complete fresh local closure checks.
- [ ] Validate the archived raw Ubuntu JSON against the full campaign schema and verify unsuccessful-feed identities across all twelve live runs. Do not rerun public campaigns merely for archival closure.
- [x] Integrate CO-PERF-001 into main (`fe5ba4b`, December 12, 2026). This is separate from the pending CO-OBS-001 integration.
- [ ] Review production deployment settings and approval. The application default remains 1; the CO-PERF-001 merge did not change that default or approve deployment.

**CO-PERF-001 engineering validation is complete** using the supplied independent
measured summaries and fresh local checks. Eight workers is preferred operationally;
one remains the application default/fallback. The raw exports are available.
Campaign schema validation, the failure-identity audit and production deployment
approval remain open. CO-PERF-001 is integrated into main; CO-OBS-001 is not yet merged.

## P2 — Research validation

- [ ] **Assess existing machine learning components.** Compare each experiment against a simple baseline on held-out evidence; document metrics, data and limitations in [Research](RESEARCH.md).

## P2 — AI/ML engineering integration (planned)

Preserve the deterministic observatory as the default. ML outputs are experimental observations, not forecasts or causal claims. Build in dependency order after P1 reliability gates; use optional dependency groups and keep offline tests independent of live feeds and model downloads.

- [ ] **CO-ML-001 — Data engineering:** consolidate SQL/SQLite import, pandas/NumPy feature generation and ETL contracts; version datasets and feature schemas; test idempotency, missing values, deduplication, timestamp handling and temporal leakage.
- [ ] **CO-ML-002 — Scikit-learn baselines:** evaluate Isolation Forest for anomalies, clustering and a labeled text classification baseline; use chronological splits, source-aware deduplication and held-out evaluation; report precision, recall, F1, false alert rate and limitations.
- [ ] **CO-ML-003 — MLflow lifecycle:** track parameters, metrics, dataset fingerprints, code revisions and artifacts; register versioned models, document promotion criteria and test rollback. Use local tracking initially; do not load untrusted serialized models.
- [ ] **CO-ML-004 — PyTorch deep learning:** implement a 1D CNN and LSTM over historical signal windows and compare against simple baselines for anomaly detection; evaluate only when enough historical data exists. Record CPU/GPU runtime, memory, reproducibility and ablation results.
- [ ] **CO-ML-005 — Transformers:** validate existing sentence-transformer embeddings and semantic linking; evaluate a transformer text classifier against classical baselines using human-reviewed labels; pin model revisions and test offline with fixtures.
- [ ] **CO-ML-006 — FastAPI/REST:** expose read-only health, signals, model metadata and validated inference endpoints; add request schemas, authentication for nonlocal access, input limits, error handling and contract tests. Return model version and evidence with results.
- [ ] **CO-ML-007 — Docker:** build reproducible nonroot CPU images with optional GPU variant; separate persistent data from images, pin dependencies, run smoke and security checks.
- [ ] **CO-ML-008 — Kubernetes/Helm:** package API deployment, scheduled ingestion jobs and persistent model/data storage; include probes, resource requests/limits, secrets references and optional GPU scheduling. Avoid concurrent SQLite writers; evaluate a shared SQL backend before scaling writes. Validate Helm lint/template, deployment smoke tests and rollback.
- [ ] **CO-ML-009 — Integrated validation:** run fixture-to-feature-to-training-to-registry-to-API tests; measure throughput, p95 inference latency, model quality, resource utilization and recovery; compare CPU and available GPU configurations. Keep unvalidated models out of default production path.

Each item requires tests, documented reproducible commands and relevant updates to Architecture, Testing, Research and Changelog when implemented. Do not claim a model improves on the baseline without measured evidence.

## P3 — Coverage

- [ ] **Expand geographic and news coverage.** The first four additions (USGS, AllAfrica, MercoPress, Bank of Japan) are complete. Before the next batch, address duplicate polling and review region balance, terms and attribution. GDACS and CNA Asia remain candidates, not enabled feeds.

## Maintenance

Keep changes scoped to one major fix per scheduled day. Update only the docs affected by a verified fix, in the same commit. Record shipped work in [Changelog](CHANGELOG.md); do not record a planned change as completed.
