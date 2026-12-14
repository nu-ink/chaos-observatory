# Chaos Observatory

Chaos Observatory is an evolving, explainable public-signal intelligence and AI/ML engineering platform. It collects public RSS/Atom information, normalizes heterogeneous records, and generates structured observations about information frequency, emerging topic convergence, silence, coverage gaps, and sentiment or tone shifts. Experimental components explore semantic relationships between documents and machine learning workflows.

The current default is a local Python batch pipeline with JSONL storage and Markdown reports. Raw records, source URLs, UTC partitions, explicit analysis windows and offline fixtures support reproducible, auditable evidence. Predictive functionality has not been implemented and validated; experimental results require human review.

## Documentation

[Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Known issues](KNOWN_ISSUES.md) · [Changelog](CHANGELOG.md) · [Testing](TESTING.md) · [Research](RESEARCH.md)

[The Scout](docs/scout/ARCHITECTURE.md) is the independent CO-SRC-002 source-research
subsystem. It discovers explicitly approved RSS/Atom candidates, stores technical
history in its own SQLite database, applies explainable scoring and longitudinal
probation, and produces proposals for [human source governance](SOURCE_GOVERNANCE.md).
It never edits the production feed registry or runs inside `run_pipeline.py`.
Live access requires `--allow-live`; offline fixture evidence cannot qualify a source
for admission. See [operations and the offline demo](docs/scout/OPERATIONS.md).

```bash
python -m chaos_observatory.scout --help
python -m chaos_observatory.scout demo
```

Demo writes a separate temporary workspace and prints its artifact paths. Normal
Scout storage is `data/scout/` and `reports/scout/` under its explicit workspace;
installed defaults use `~/.chaos-observatory`. CLI commands include discover,
validate, evaluate, probation, recommend, vacancies, report, export, status and run,
plus explicit human review/classification. Real-world discovery and fourteen-day
probation validation remain pending. CO-DATA-002's independent branch is not included.

The original assessment used checkout `a44fa41` on December 10, 2026. CO-PERF-001 updates now cover the ingestion implementation, logging fix and benchmark framework; see the [current performance report](docs/performance/CO-PERF-001.md). Historical measurements below retain their original scope. Source code takes precedence where older documentation differs.

## Current build status

“Implemented and tested” means repository tests exercise the stated behavior, not production certification. Experimental code may have tested helpers without validated analytical accuracy. “In development” denotes partial delivery with open roadmap work; “Requires validation” denotes an evidence gap.

| Capability | Classification | Evidence and limits |
| --- | --- | --- |
| RSS/Atom collection and normalization | Implemented and tested | `ingest/`; mocked XML/HTTP fixtures verify metadata and normalized records. Raw collection is append-only. |
| Host-aware concurrent retrieval | Implemented and tested | Opt-in 2–16-worker retrieval, same-host serialization/cooldown, bounded ordered results and main-thread writes. Default remains sequential with one worker. |
| Ingestion benchmarking and JSONL event integrity | Implemented and validated | Local HTTP/subprocess tests plus supplied independent Ubuntu controlled/live results at `4b6948d`. Zero invalid structured logs in both benchmark modes; the raw exports accompany this change and the campaign audit is pending. |
| Frequency drift, topic convergence, silence and tone shift | Implemented and tested | Four `analyze/` CLIs and deterministic end-to-end assertions. TF-IDF convergence and explicit tone lexicons. |
| Weekly Markdown reports | Implemented and tested | Reporter independently calculates results from normalized JSONL. |
| Total-outage publication stop and partial-run disclosure | Implemented and tested | Offline tests verify output preservation and failed versus valid empty feeds. |
| Historical source-health monitoring | In development | Current-run summaries exist; historical coverage, staleness, recovery and alerting remain open. |
| The Scout source research and governance | Locally validated | Independent discovery, validation, explainable scoring, probation and human-review proposals; 142 Scout tests and installed-wheel execution pass. Real live discovery and fourteen-day qualification remain pending. |
| SQLite persistence/document-window queries | Implemented and tested | DB helper/schema and bounded, parameterized query tests; separate from runner. |
| JSONL-to-SQLite import | Implemented | Separate script/simplified schema; full metadata fidelity and idempotency need validation. |
| Health checks and retention planning | Implemented | Separate CLIs; health has isolated regressions. Retention defaults to dry-run; recovery is unverified. |
| Packaging and CI regression gate | Implemented and tested | Explicit discovery, editable/build steps, wheel checks and Python 3.11/3.12 matrix. |
| PELT change points, embeddings, FAISS and semantic linking | Experimental | Executable `ml/` workflows, thresholds and review exports; not automatic pipeline stages. |
| Embedding/HDBSCAN clustering and tone monitoring | Experimental | SQLite topic workflow and CSV/JSON lexicon tone workflow; tone is not a trained classifier. |
| Evaluation helpers | Implemented and tested | Precision@k, recall@k, duplicate false-positive rate and threshold tests; no held-out quality claim. |
| Real-world analytical accuracy, GPU execution and production deployment qualification | Requires validation/approval | Ingestion engineering benchmarks are accepted within their measured scope; model/GPU validation and production deployment approval remain separate. |
| Integrated training, registry, API and platform deployment | Planned | Custom PyTorch models, MLflow, FastAPI, Docker and Kubernetes/Helm remain roadmap items. |

## Current architecture

Solid arrows show data or orchestration connections. Dashed arrows identify optional paths, separate checks or development controls; they do not imply automatic execution.

```mermaid
flowchart TD
    A["Public RSS / Atom: untrusted content"] --> C["Collector: HTTP timeout and parser checks"]
    B["YAML source registry: enabled URLs"] --> C
    B -. "Opt-in workers > 1" .-> HS["Hostname scheduler / bounded retrieval pool"]
    HS --> C
    L["Optional file-lock wrapper"] --> P["run_pipeline.py"]
    P --> C
    C --> D["Raw JSONL: UTC day / source"]
    C --> H["Current-run collection health summary"]
    P --> E["Normalization / ETL"]
    D --> E
    E --> F["Normalized JSONL: UTC day / source"]
    P --> G["Deterministic analysis"]
    F --> G
    G --> G1["Frequency drift / TF-IDF convergence / silence / tone"]
    P --> R["Weekly Markdown reporter"]
    F --> R
    H --> R
    R --> O["Reports and current-run coverage disclosure"]
    F -. "Explicit optional import" .-> I["Simplified SQLite documents importer"]
    I --> S["SQLite documents"]
    S -. "Separate invocation" .-> M2["Experimental embeddings / HDBSCAN clustering"]
    F -. "Separate invocation" .-> M1["Experimental PELT count changes"]
    X["Explicit article inputs / CSV / JSON"] -.-> M3["Experimental semantic linker / tone monitoring"]
    M3 --> V["Semantic SQLite tables / FAISS / review files"]
    DB["Separate DB helper: full schema / bound query values"] --> DS["Runs / sources / raw items / documents / results / FTS5"]
    Q["Separate health CLI: config, paths, DB, ML, report probes"] -. "Checks prerequisites; does not launch runner" .-> B
    SEC["Development boundary: tests, lint, Bandit, secret scan"] -. "Checks source changes" .-> P
```

| Layer and component-to-source mapping | Inputs, outputs, responsibilities and failure behavior |
| --- | --- |
| Collection: [sources.yaml](ingest/sources.yaml), [rss_collector.py](ingest/rss_collector.py), [scheduler.py](ingest/scheduler.py) | Indexed feed jobs → sequential or hostname-aware retrieval → ordered main-thread validation, JSONL and `CollectionSummary`. HTTP errors and invalid empty responses fail attempts. Usable bozo entries may succeed; valid empty feeds succeed. No successful feeds/no attempts yields nonzero status. |
| ETL: [normalize.py](ingest/normalize.py) | Raw source/day files → common source, region, category, URL, publication, title and body fields. Rewrites matching normalized files. Invalid JSON can fail the stage. No global canonical deduplication or guaranteed UTC timestamp conversion. |
| Orchestration: [run_pipeline.py](run_pipeline.py) | Collect → normalize today's UTC partition → four analyzers → report. AnalysisSummary distinguishes SUCCESS, PARTIAL, SKIPPED and FAILED with counts, analyzer names and duration. Analyzer exit `2` warns and continues; PARTIAL/SKIPPED aggregate completion logs use WARNING and still generate a report with pipeline exit 0. Fatal analysis errors and ingestion, normalization or reporting failures stop the cycle with exit 1. Runner arguments fix paths/report windows. |
| Analysis: [frequency_drift.py](analyze/frequency_drift.py), [topic_convergence.py](analyze/topic_convergence.py), [silence_detection.py](analyze/silence_detection.py), [sentiment_shift.py](analyze/sentiment_shift.py) | Normalized windows → explainable JSON on stdout and optional Markdown. Minimum document/group thresholds can prevent results. Silence can reflect collection gaps. |
| Reporting: [weekly_report.py](report/weekly_report.py) | Normalized JSONL and optional in-memory collection summary → `reports/YYYY-MM-DD/weekly_report.md`. Reporter derives its own counts, drift, silence and tone results; it does not consume analyzer JSON outputs. |
| Optional SQL: [db.py](storage/db.py), [schema.sql](storage/schema.sql), [import_normalized_to_db.py](scripts/import_normalized_to_db.py) | Full helper supports runs, sources, raw items, documents, results and optional FTS5. Importer instead creates a simpler `documents` table and skips invalid JSON lines. Not a full-schema migration or automatic stage. SQL/filesystem errors can fail these workflows. |
| Experimental ML: [ml/](ml/) | JSONL counts → PELT alerts; SQLite text → embeddings/clusters; article objects → semantic matches; CSV/JSON → lexicon tone reports. Real embeddings require dependencies/models. Dry runs do not establish inference quality. |
| Operations: [health/](chaos_observatory/health/), [lock.py](utils/lock.py), [retention.py](hold/retention.py) | Separate configuration, filesystem, DB, imports and synthetic-output checks. Failed health checks return nonzero; lock timeout/error returns failure. Retention changes data only with `--apply`; main runner does not call it. |
| Security/validation boundary | Feed text is untrusted data. YAML uses safe loading, HTTP timeouts, SQL bound values and capped query limits. Developer checks are separate from runtime, not runtime isolation. |

**Publication:** total collection failures stop publication before normalization/reporting. Tests verify prior same-day raw, normalized and report files remain unchanged in these cases. This is not a transaction across every stage: later failures can leave intermediate writes. Check exit status and freshness; file existence alone does not prove a successful new cycle.

**Coverage:** partial disclosures apply to the **current collection run and UTC date**, not the entire historical report window or individual terms. The runner passes the summary in memory. Standalone reports and the systemd inline workflow do not receive it and cannot add that warning. Historical source health remains planned.

## Technology stack

| Domain | Verified technology and maturity |
| --- | --- |
| Programming/packaging | Python `>=3.11`; setuptools, `pyproject.toml`, editable installs and wheels. CI tests 3.11/3.12; newer versions lack matrix evidence. |
| Data engineering | JSONL, standard-library SQLite/SQL, pandas/NumPy, ETL and explicit imports. SQLAlchemy/psycopg are declared dependencies, not evidence of an operational PostgreSQL backend. |
| Collection/NLP | Requests, feedparser, PyYAML, python-dateutil, explicit tokenization/lexicons and scikit-learn TF-IDF. Installed VADER/TextBlob do not imply their use by default tone analysis. |
| Machine learning | scikit-learn TF-IDF in deterministic convergence; ruptures PELT and scikit-learn HDBSCAN in experiments. |
| Semantic search | Sentence Transformers embeddings, FAISS inner-product search and NumPy fallback. Labeled semantic quality remains unvalidated. |
| Evaluation | Precision@k, recall@k, false-positive and similarity-threshold helpers. Supervised training, held-out F1 and baseline comparisons remain planned. |
| Quality/CI | Pytest, Git/GitHub Actions; configured Black, isort, Flake8, Bandit and detect-secrets. CI lint selects syntax/undefined-name checks, not all style rules. |
| Operations | Windows PowerShell/Linux shell workflows, filelock, separate health checks and hardened systemd oneshot template. |
| Future platform | Custom PyTorch CNN/LSTM/training, explicit CUDA/GPU profiles, MLflow registry, FastAPI/REST, Docker, Kubernetes/Helm and Prometheus/Grafana are proposed. Sentence Transformers usage does not establish these integrations. |

## Installation and quick start

Use a checkout and run commands from its root. Python 3.11/3.12 are CI-tested; Git, pip and venv are required. Dependency installation, RSS collection and first model downloads require network access. Python supplies SQLite; FTS5 depends on its build.

Linux / Bash:

```bash
git clone https://github.com/nu-ink/chaos-observatory.git
cd chaos-observatory
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pip install pre-commit bandit black isort flake8 detect-secrets
mkdir -p data/raw data/normalized reports logs storage
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q
python -m chaos_observatory.health.run_healthcheck --json
```

Windows PowerShell:

```powershell
git clone https://github.com/nu-ink/chaos-observatory.git
Set-Location chaos-observatory
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pip install pre-commit bandit black isort flake8 detect-secrets
New-Item -ItemType Directory -Force data/raw,data/normalized,reports,logs,storage | Out-Null
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m pytest -q
python -m chaos_observatory.health.run_healthcheck --json
```

If activation is restricted, invoke `.venv\Scripts\python.exe` directly for Python commands; the Bandit system hook additionally needs `.venv\Scripts` first on `PATH`. The `dev` extra installs pytest only. Runtime requirements are broader than project metadata, so install both. Full formatting/secret hooks currently use Windows executable paths.

Tests need no pre-created runtime directories; real preflight checks do. Health may create a SQLite database and temporary probes; ML health dry runs use synthetic inputs. Offline flags restrict Hugging Face, not all networking. Remove them deliberately when model workflows need first downloads.

CLIs below were checked with `--help` on Windows/Python 3.11.1; mocked-feed regressions exercise the runner. Fresh dependency resolution, Linux execution and a live feed cycle were not reproduced during this assessment.

### Run a cycle

```bash
python run_pipeline.py
```

Runs once with seven-day current/baseline report windows. Initial datasets may be insufficient for analyzers. It does not launch health checks, SQLite import, ML or retention.

CO-OBS-001 resolves misleading aggregate success messages: an exit-0 pipeline can
have PARTIAL or SKIPPED analysis, reported at WARNING level with skipped analyzer
names. SUCCESS requires all four analyzers to complete. A report is still generated
for nonfatal analysis outcomes; source-health metadata and report arguments are
preserved. See the [offline status regressions](TESTING.md#aggregate-analysis-status-regression-co-obs-001).

Optional lock with an explicit local path, from the checkout on either shell:

```bash
python -c "import sys; from pathlib import Path; from utils.lock import run_with_lock; sys.exit(run_with_lock(lock_file=Path('.chaos-observatory.lock')))"
```

All concurrent callers must use the same lock path. Defaults are `/tmp/chaos_observatory.lock` and a 600-second timeout; the default path is not portable. Secure placement and cross-platform concurrency regressions remain open. The runner does not acquire a lock itself.

### Individual stages

```bash
python ingest/rss_collector.py --sources ingest/sources.yaml --outdir data/raw
```

Opt in to concurrent retrieval, or force the sequential troubleshooting path:

```bash
python -m ingest.rss_collector --workers 8 --sleep 0.5
python -m ingest.rss_collector --workers 1 --sleep 0.5
```

Worker precedence is CLI, YAML `defaults.workers`, then 1; the accepted range is 1–16.
`--sleep` retains the per-feed delay in sequential mode and becomes a minimum
same-configured-host cooldown after observed completion in concurrent mode. Unrelated
hosts have no global delay. Results retain registry order, with at most twice pool
capacity outstanding. Slow early feeds can reduce parallelism; hostname throttling
does not cover redirects, shared publisher backends or separate collector processes.
`workers_effective` is configured pool capacity, while `peak_in_flight` counts
unharvested submitted futures. The default source configuration is unchanged.

Normalize the collected UTC day in Bash:

```bash
DAY=$(date -u +%F)
python ingest/normalize.py --in "data/raw/$DAY" --out "data/normalized/$DAY"
```

Or PowerShell:

```powershell
$day = [DateTime]::UtcNow.ToString('yyyy-MM-dd')
python ingest/normalize.py --in "data/raw/$day" --out "data/normalized/$day"
```

Analyze existing partitions or generate a standalone report (either shell):

```bash
python analyze/frequency_drift.py --normalized-dir data/normalized
python analyze/topic_convergence.py --normalized-dir data/normalized
python analyze/silence_detection.py --normalized-dir data/normalized
python analyze/sentiment_shift.py --normalized-dir data/normalized
python report/weekly_report.py --normalized-dir data/normalized --outdir reports --window-days 7 --baseline-days 7
```

Use `--end-date YYYY-MM-DD` to fix the end day; `--help` documents module-specific windows, thresholds and `--md-out`. Standalone reports cannot reconstruct collection coverage from JSONL alone.

### Optional storage and experiments

Use a separate database for the simplified importer:

```bash
python scripts/import_normalized_to_db.py --in data/normalized --db storage/imported_documents.db
python ml/ml_topic_convergence.py --db storage/imported_documents.db --since 2026-12-01 --output reports/ml_topics.md
python ml/ml_change_detection.py --normalized-dir data/normalized --csv-out reports/change_alerts.csv
python scripts/run_semantic_linker_demo.py
```

Choose a lower-bound date matching your data. Semantic demo execution may download a model and write database/index/review artifacts. Tone monitoring has a separate CSV/JSON input contract:

```bash
python ml/ml_sentiment_shift.py --input path/to/articles.csv --scores-output reports/tone_scores.json --alerts-output reports/tone_alerts.json --report-output reports/tone_report.md
```

Fields include `article_id`, `source`, `topic`, `title`, `text` and `published_at`. Examples do not imply validated model-backed execution.

### Configuration and deployment

- [sources.yaml](ingest/sources.yaml) controls enabled sources and collector defaults. Current registry: 40 feeds on 32 configured hostnames, no repeated enabled IDs. Initial and repeated VM summaries report 97.5% success. CO-SRC-001 identifies the initial invalid video feed; the twelve repeated live runs still await a per-run failure-identity audit. [sources_retry.yaml](ingest/sources_retry.yaml) is selected explicitly with `--sources`, not automatic failover.
- [chaos.yaml](config/chaos.yaml) contains paths, thresholds, retention and semantic settings, but is not a universal override. Runner arguments are fixed; scheduling settings are documentation-only.
- DB defaults differ: helper `data/chaos_observatory.sqlite3`, importer `storage/chaos.db`, semantic configuration `data/chaos_observatory.db`. Schemas are not interchangeable without review. Importer defines `region` but omits it in INSERT; validate fidelity before using its output.
- [systemd template](systemd/chaos-observatory.service.ini) is a hardened oneshot with independent inline collection/normalization/report/retention commands. It does not call the runner/all analyzers. Review user/group, paths, environment and writable directories before installing as a `.service`. No timer is provided.
- [run_15min.sh](run_15min.sh) runs collection, normalization and frequency drift once. With `.venv` installed, use `BASE_DIR="$PWD" bash run_15min.sh` in Bash. Neither its name nor the runner docstring establishes a scheduler.
- Preview retention: `python hold/retention.py --raw-dir data/raw --normalized-dir data/normalized --hold-days 7 --keep-days 30`. Changes require `--apply`. CO-DB-001 validates temporary SQLite backup/restore; production recovery and backup/restore of JSONL/report artifacts remain unvalidated.

## Repository structure

Selected tracked source paths verified with `git ls-files`; package initializers/review notes are omitted. Runtime databases, datasets and generated scan reports are excluded from this tree even where older artifacts remain tracked.

```text
chaos-observatory/
├── .github/workflows/pylint.yml       # Python 3.11/3.12 build/regression gate
├── analyze/                          # Deterministic CLIs
│   ├── frequency_drift.py
│   ├── topic_convergence.py
│   ├── silence_detection.py
│   └── sentiment_shift.py
├── benchmarks/                       # Checkout-only controlled/live campaigns
│   ├── run_ingestion_benchmark.py
│   ├── analyze_ingestion_benchmark.py
│   ├── fixtures.py                    # Local HTTP fixture workloads
│   └── README.md
├── docs/performance/CO-PERF-001.md    # Engineering acceptance and deployment gates
├── chaos_observatory/health/          # Separate operational checks
│   ├── run_healthcheck.py
│   ├── check_config.py
│   ├── check_database.py
│   ├── check_ingest.py
│   ├── check_ml.py
│   └── check_reports.py
├── config/chaos.yaml                 # Settings; not all consumed by runner
├── hold/retention.py                 # Dry-run-first retention
├── ingest/
│   ├── sources.yaml                  # Active registry
│   ├── sources_retry.yaml            # Explicit alternative registry
│   ├── rss_collector.py
│   ├── scheduler.py                   # Host eligibility and ordered result buffer
│   ├── events.py                      # Complete flushed JSONL events
│   └── normalize.py
├── ml/                               # Experimental workflows/helpers
│   ├── ml_change_detection.py
│   ├── ml_embeddings.py
│   ├── ml_evaluation.py
│   ├── ml_semantic_linker.py
│   ├── ml_sentiment_shift.py
│   ├── ml_similarity_thresholds.py
│   ├── ml_topic_convergence.py
│   ├── vector_store.py
│   └── start_ML_file.py               # Future orchestration placeholder
├── report/weekly_report.py           # Independent JSONL-based report
├── scripts/                          # Checkout utilities
│   ├── import_normalized_to_db.py
│   ├── print_health.py
│   └── run_semantic_linker_demo.py
├── storage/
│   ├── db.py                         # Full-schema persistence API
│   └── schema.sql                    # SQLite schema and optional FTS5
├── systemd/chaos-observatory.service.ini  # Deployment template, no timer
├── tests/                            # Offline fixtures/contract checks
│   ├── test_change_detection.py
│   ├── test_ci_workflow.py
│   ├── test_coverage_feeds.py
│   ├── test_db_query_documents_window.py
│   ├── test_evaluation.py
│   ├── test_healthcheck.py
│   ├── test_ingest.py
│   ├── test_ingest_concurrent.py
│   ├── test_ingest_fetch_jobs.py
│   ├── test_ingest_workers.py
│   ├── test_ingest_logging.py
│   ├── test_benchmarks.py
│   ├── test_ml_embeddings.py
│   ├── test_ml_sentiment_shift.py
│   ├── test_packaging.py
│   ├── test_pipeline_source_health.py
│   ├── test_similarity_thresholds.py
│   ├── test_topic_convergence.py
│   └── test_vector_store.py
├── utils/lock.py                     # Optional locking entry point
├── .flake8
├── .gitignore
├── .pre-commit-config.yaml
├── .secrets.baseline                  # Security metadata; contents not reproduced
├── ARCHITECTURE.md
├── CHANGELOG.md
├── KNOWN_ISSUES.md
├── RESEARCH.md
├── ROADMAP.md
├── TESTING.md
├── README.md
├── Pipfile
├── pyproject.toml
├── requirements.txt
├── run_15min.sh
└── run_pipeline.py
```

Installable packages: `analyze`, `chaos_observatory` (including `health`), `ingest`, `ml`, `report` and `storage`. Wheels include source YAML files and SQL schema but exclude runtime databases/data/logs. Top-level orchestration, `scripts/`, `utils/`, configuration and deployment templates belong to the checkout; a wheel alone is not a complete deployment.

Runtime paths are separate: `data/raw/YYYY-MM-DD/` and `data/normalized/YYYY-MM-DD/` contain source JSONL; `reports/YYYY-MM-DD/weekly_report.md` contains reports; `logs/` supports probes/deployment logging. Explicit ML workflows can create `data/vector_index/`, semantic SQLite files and review CSVs. Runtime reports and datasets do not need to be committed.

## Testing and quality assurance

```bash
python -m pytest -q
python -m pre_commit validate-config
python -m pre_commit run bandit --all-files
```

The offline suite uses mocked feed HTTP/XML, loopback HTTP fixture servers and temporary storage. No public feed requests are made by regression tests. Concurrency tests use barriers, events and controlled clocks; merged-pipe subprocess tests cover structured logging. The deterministic end-to-end fixture checks raw/normalized metadata, all four analyzers and report contents in sequential and concurrent modes. Source-health cases cover healthy, empty, partial, malformed, no-source and total-outage runs, preservation of prior output, and coverage warnings. Health tests stage a temporary project.

Database tests exercise bounded document-window queries and invalid inputs. ML tests cover count/change helpers, embedding-text preparation, vector add/search, thresholds, evaluation metrics, tone scoring and CLI output. They do not establish real model quality. Packaging tests check discovery and wheel contents when an artifact is supplied.

Build and check a wheel in Bash:

```bash
WHEELS=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$WHEELS" .
CHAOS_TEST_WHEEL_DIR="$WHEELS" python -m pytest -q tests/test_packaging.py
```

PowerShell:

```powershell
$wheels = Join-Path $env:TEMP ('chaos-wheel-' + [guid]::NewGuid())
python -m pip wheel --no-deps --wheel-dir "$wheels" .
$env:CHAOS_TEST_WHEEL_DIR = $wheels
python -m pytest -q tests/test_packaging.py
Remove-Item Env:CHAOS_TEST_WHEEL_DIR
```

[GitHub Actions](.github/workflows/pylint.yml) installs an offline test dependency subset, performs an editable install with `--no-deps`, builds a wheel, runs focused Flake8 (`E9,F63,F7,F82`) and executes pytest with that artifact on Ubuntu/Python 3.11 and 3.12. Model downloads are disabled. It does not test live feeds, PostgreSQL, trained models, Windows hooks or deployment clusters. See [Testing](TESTING.md) for historical matrix evidence.

### Validation recorded for this README

At `a44fa41`, Windows checkout, Python 3.11.1 / pytest 9.2.0, Hugging Face offline:

| Check | Actual result |
| --- | --- |
| `python -m pytest -q` | **73 passed, 1 skipped in 11.86 s**; wall time 12.78 s. Wheel artifact test skipped because its environment variable was unset. |
| Isolated wheel build | Passed using local setuptools 84.2.1/wheel 0.48.0, `pip wheel --no-deps --no-build-isolation` on a temporary source copy. |
| Packaging tests with newly built wheel | **2 passed in 0.04 s**; covers the previously skipped artifact check. |
| `python -m pre_commit validate-config` | Passed. |
| `python -m pre_commit run bandit --all-files` | **Failed (exit 1)** in 1.92 s: one existing medium-severity finding in the lock utility; no suppression added. |
| Targeted standalone Bandit | **Failed (exit 1)** in 1.07 s across 50 tracked Python files; same finding, no files skipped. |
| CLI contracts | Collector, normalizer, four analyzers, reporter, three ML CLIs, importer and retention returned zero for `--help`. |

These are historical results for `a44fa41`. Later CO-DATA-001 tests cover exact same-day replay, and CO-PERF-001 adds controlled concurrent-ingestion evidence and a fresh wheel check. Model quality, GPU behavior, secure cross-process locking and backup/restore remain separate validation gaps. Reference-VM evidence supplied by the operator is distinguished from locally executed validation in the current report.

## Security and DevSecOps

- **Static analysis:** pre-commit passes Python filenames (`types: [python]`) to `python -X utf8 -m bandit -ll`. Bandit does not recursively scan installed dependencies or virtual environments. `-ll` limits reporting to medium/high severity; passing is not an all-severity assessment.
- **Encoding:** explicit Python UTF-8 mode avoids platform-default report encoding failures. JSONL readers/writers also explicitly use UTF-8.
- **Reviewed exception:** `storage/db.py` has a line-specific `nosec B608`. Inspection confirms fixed SQL WHERE clauses and bound external date, region, source and limit values; this is not a global SQL-check exclusion.
- **Secret detection:** a detect-secrets hook/baseline exist. The hook invokes `scan`; configuration alone does not demonstrate baseline comparison and enforcement. Baseline contents and raw reports are not reproduced here.
- **Development controls:** Black, isort, Flake8, Bandit and detect-secrets are configured. All except Bandit use `.venv/Scripts/*.exe`, making the full hook configuration Windows-specific. Install tools separately; the pytest-only dev extra is insufficient. Linux hook portability remains open.
- **Dependency assessment:** historical pip-audit, Safety and TruffleHog artifacts exist, but inspected CI has no recurring dependency-security gate. Artifact presence is not current vulnerability evidence.

The fresh Bandit runs identified one medium-severity `B108` warning in the existing locking utility. Secure cross-platform lock placement requires follow-up; application changes are outside this README-only task. This is a security finding, distinct from the initial cache/interpreter failures. No additional exclusions or suppressions were added.

Tests, review and narrow exceptions provide defense in depth. No vulnerability-free claim is made; medium/high Bandit checks do not replace dependency or runtime validation.

## Recent engineering improvements

| Commit | Verified change |
| --- | --- |
| `6a289ae` | Replaced broad recursive Bandit scanning with selected Python files and explicit UTF-8. |
| `7376102` | Normalized formatting and documented the scoped SQL exception; not proof all formatting hooks pass. |
| `52f98f4` | Passed collection health to reporter for current-run partial-coverage disclosure. |
| `2361184` | Added deterministic assertions for four analyzers and independent report contents. |
| `92329f5` | Isolated clean-checkout health tests in temporary runtime roots. |
| `e49bc0a` | Stopped publication after total feed failures; added prior-output preservation tests. |
| `c281424` / `74db414` | Explicit package discovery, editable/wheel validation and Python 3.11/3.12 CI. |
| `8138f6c` | Removed duplicate sources and disabled unhealthy feeds; live availability still requires validation. |

## Performance and benchmarking

### Current ingestion evidence

Use the [benchmark guide](benchmarks/README.md) for reproducible controlled and
operator-initiated live campaigns. The [engineering report](docs/performance/CO-PERF-001.md)
contains Windows and independent Ubuntu results, complete acceptance status, and exact operational
commands. Raw generated campaigns are ignored by Git; curated evidence is retained
under `docs/performance/evidence/`.

The accepted local Windows controlled campaign at `3d06b06` used five measured
trials per configuration, plus separate warm-ups. Complete ordered raw and normalized
hashes matched, and all log, hostname/cooldown and capacity checks passed.

| Workers | Controlled median wall s | Reduction vs 1 |
| ---: | ---: | ---: |
| 1 | 2.732 | 0.0% |
| 2 | 1.914 | 29.9% |
| 4 | 1.566 | 42.7% |
| 8 | 1.391 | 49.1% |

This synthetic 16-feed workload is distinct from the 40-feed live workload. The
earlier Windows-only four-worker trial recommendation is superseded by the final
independent Ubuntu evidence at `4b6948d`:

| Workers | Controlled median s (n=5) | Live median s (n=3) | Live SD s | Live reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.549 | 53.685 | 2.318 | 0% |
| 2 | 1.759 | 28.643 | 1.456 | 46.647% |
| 4 | 1.384 | 27.671 | 2.863 | 48.457% |
| 8 | 1.231 | 24.915 | 0.669 | 53.591% |

**Eight workers is preferred operationally**: fastest medians, lowest observed live
sample SD, controlled equivalence, zero controlled host/capacity violations, 97.5%
live feed success, and observed eight-worker peak RSS below 750 MiB (476.5 MiB max).
The 75% controlled success rate is the fixture's deliberate failure mix. Live host
overlap/cooldown were not measured and are not reported as zero. Three live samples
and no 16-worker trials limit extrapolation. The application default remains one.

The [typed summary](docs/performance/evidence/ubuntu-acceptance-summary.json) and
rendered summaries preserve operator-supplied statistics. The raw Ubuntu exports
are available for full campaign-schema validation and a failure-identity audit
across the twelve live runs. Independent Ubuntu
wheel-inclusive regression: 214 passed, zero skipped, one known UTC warning; Bandit:
zero findings over 1,658 source lines. Engineering validation is complete under the
allowed summary-evidence fallback. CO-PERF-001 merged into main in `fe5ba4b`;
production deployment still needs approval. CO-OBS-001 integration remains pending.

The operator supplied these **single-run** Ubuntu VM observations at `3b43bad`:

| Workers | Wall seconds | Peak RSS KiB | Feed successes | Documents |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 65.26 | 442628 | 39/40 | 1097 |
| 2 | 30.13 | 458232 | 39/40 | 1098 |
| 4 | 28.63 | 472016 | 39/40 | 1097 |
| 8 | 24.83 | 482964 | 39/40 | 1099 |

Eight workers were 2.63× faster in that single live comparison, with approximately
39.4 MiB more peak memory. Unfrozen live inputs and malformed merged logs limit interpretation;
these observations are not statistically validated results or proof of data equality.
The unhealthy video source failed even with one worker in that initial campaign.
Those single observations are retained as history and are not pooled with the final
repeated campaign or used to infer its per-run failure identities.

### Historical development-tool measurements

These are **historical local observations supplied for this assessment**, not newly reproduced measurements or guaranteed performance. Environment: Intel Core i9-10900KF, 128 GB RAM, Windows 11, Python 3.11.1; CPU-based Bandit. Exact measured commits/invocations were not supplied, limiting reproducibility.

| Historical metric | Observed result |
| --- | ---: |
| Original recursive Bandit scan | 42 min 41 s; failed during report encoding |
| Targeted standalone Bandit scan | Approximately 1.06 s |
| Optimized Bandit hook | 0.67 s |
| Total optimized pre-commit invocation | Approximately 1.45 s |
| Regression suite | 73 passed, 0 failed, 1 skipped in 10.57 s |

The Bandit improvement primarily reduced scope and corrected encoding; it did not accelerate the security-analysis algorithm. Different scan scopes are not a like-for-like algorithm speed comparison. The unrestricted recursive scan was not repeated.

Fresh measurements at `a44fa41` on December 10, 2026 used the existing Windows environment, Python 3.11.1, pytest 9.2.0, pre-commit 4.7.0 and Bandit 1.9.4. Python reported Windows build `10.0.26300`, CPU identifier Intel64 Family 6 Model 165. Exact hardware model/RAM could not be independently queried under sandbox permissions. Fresh scope: the full offline regression suite; isolated packaging checks; and Bandit over 50 tracked Python files (7,978 scanned lines). The standalone scan used `python -X utf8 -m bandit -ll` followed by that explicit file list; no recursive scan was used. Standalone wall time was 1.07 s; the complete Bandit-only pre-commit invocation took 1.92 s. Both failed on the existing medium-severity locking warning; neither timing represents a passing security gate.

Initial attempts encountered a read-only pre-commit cache, a system Python without Bandit, and stalled entry-point cache access (including a bounded standalone timeout). Completed measurements used the activated environment plus writable temporary `PRE_COMMIT_HOME` and `LOCALAPPDATA` locations. These were process-local environment adjustments, not repository/security configuration changes. The final standalone timing followed the hook run and is not a cold-start benchmark. Single observations include process startup, without repeated trials or peak-memory capture. No pipeline throughput or inference-performance claim is made.

## Planned AI/ML platform architecture

**Proposed future state, not an operational deployment.** Existing JSONL/SQLite and embedding experiments inform this design; integrated validation, training, registry, serving, containers, cluster and monitoring connections below are not implemented. See [ROADMAP.md](ROADMAP.md), especially CO-ML-001 through CO-ML-009.

```mermaid
flowchart LR
    A["Existing public-feed / JSONL / SQLite inputs"] --> B["Proposed data validation / dataset versioning"]
    B --> C["Proposed feature engineering / versioned ETL contracts"]
    C --> D["Proposed baseline and model training"]
    D --> E["Proposed held-out evaluation / human review"]
    D --> T["Proposed MLflow experiment tracking"]
    E --> R["Proposed model registry / versions / promotion / rollback"]
    T --> R
    R --> F["Proposed FastAPI / REST / validated inference"]
    F --> K["Proposed Docker CPU / GPU images"]
    K --> H["Proposed Kubernetes / Helm jobs, API, persistence"]
    G["Proposed CUDA / PyTorch GPU execution"] -. "Where justified" .-> D
    G -. "Optional GPU profile" .-> H
    H --> P["Proposed Prometheus metrics"]
    D --> P
    P --> V["Proposed Grafana dashboards / model monitoring"]
```

| Area | Planned work and validation gates |
| --- | --- |
| Data engineering — CO-ML-001 | SQL/ETL contracts, pandas/NumPy features, dataset/schema versioning, quality validation, missing values, stable identity, deduplication and historical management. Test idempotency, timestamps and temporal leakage. |
| Machine learning — CO-ML-002 | Isolation Forest anomalies, supervised classification and unsupervised clustering against simple baselines. Chronological splits, source-aware deduplication, precision/recall/F1 and false-alert measures. |
| Deep learning — CO-ML-004/005 | PyTorch 1D CNN/LSTM when sufficient history exists; transformer classifiers/current embeddings versus classical baselines. Pin revisions; measure CPU/GPU runtime, memory and ablations. Distributed training is a possible extension only when workload evidence justifies it. |
| MLOps — CO-ML-003 | MLflow parameters/metrics/artifacts, dataset fingerprints, code/model versions, registry promotion and tested rollback; reproducible commands before integration. |
| Deployment — CO-ML-006/007/008 | FastAPI/REST schemas, contract tests, nonlocal authentication/input limits; nonroot Docker CPU/GPU profiles; Kubernetes/Helm probes, resource limits, persistence and rollback. Resolve SQLite writer constraints before scaling. |
| Integrated validation — CO-ML-009 | Fixture → features → training → registry → API tests; throughput, p95 inference latency, quality, resource use and recovery. Keep unvalidated models outside default reporting. |
| Observability — proposed extension | Prometheus/Grafana, application metrics, pipeline performance, resource utilization and model monitoring. Requested design directions, not existing services or separately committed roadmap milestones. |
| Reliability/security — open P1 work and proposed extensions | Historical source health, normalization/dedup validation, backup/restore, secure cross-platform locking/concurrency regressions, portable pre-commit and enforced secret comparison. Preserve offline reproducibility and review before promotion. |

## Documentation discrepancies and validation limits

- CO-003 records the completed registry cleanup; CO-DATA-001 covers exact same-day source/URL replay. Cross-day and semantic identity remain separate work.
- Configuration describes itself as the single source of truth, but fixed runner arguments/module defaults contradict that expectation; CO-004 remains applicable. Report subdirectory/include flags do not establish implemented reporter behavior.
- Historical Changelog/Testing totals refer to specific commits/environments. Current full local run skips the wheel check unless `CHAOS_TEST_WHEEL_DIR` is set; separate artifact validation above covers it.
- Ignore rules do not untrack committed database/security artifacts. Wheels exclude runtime files; source repository hygiene needs separate review.
- Importer, full-schema storage and semantic persistence have separate contracts. No integrated training/serving lifecycle exists. Normalization preserves publication values rather than guaranteeing UTC ISO conversion; importer omits region insertion.

The historical README assessment did not change application behavior. The current
CO-PERF-001 feature branch adds the scoped ingestion implementation, tests and evidence
described above; it has not been merged into main.
