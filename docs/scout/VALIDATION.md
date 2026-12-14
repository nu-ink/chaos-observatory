# CO-SRC-002 — Scout v1.0 local engineering acceptance

Local work date: December 13, 2026, America/Chicago. This is an uncommitted review
candidate, not a merged release or a field-qualified source network.

## Starting point and isolation

- Branch: `feature/co-src-002-scout`.
- Actual starting/main commit: `12c3bc7`.
- Initial checkout was the clean independent `fix/co-data-002-text-normalization`
  branch at `682741f`; implementation did not branch from or merge that commit.
- The initial working tree was clean. Origin was fetched; main was fast-forward
  checked and the new branch created from main, without merging CO-DATA-002.
- Independent CO-DATA-002 branch `682741f` remains separate; its cleaner and
  additional tests are not included. Baseline is 229 tests, not 303.
- Production pipeline, ingestion/scheduler/normalizer, source registry, analysis
  formulas and production database schema are unchanged.
- Hash comparison of 188 protected files (source registry, raw/normalized data,
  reports, databases and archived performance evidence) found no changes.

## Implemented engineering scope

The standalone CLI supports approved seed/HTML/OPML/direct-URL discovery, RSS/Atom/RDF
validation, public-only pinned HTTP with resource/rate controls, dedicated SQLite
history, exact normalized-representation overlap, coverage/concentration metrics,
explainable component scores, longitudinal probation, human decisions and retirement
vacancies. There is no crawler, automatic production admission or production feed
removal. Every downloaded response remains data; no active content is executed.

The default 100-point model weights reliability 20, metadata 15, cleanliness 15,
uniqueness 15, geographic contribution 10, topical contribution 10, identity 10 and
publication consistency 5. Missing evidence stays unknown. Normal probation requires
14 observed days, 10 independent observations/UTC dates and the documented coverage
and reliability gates. Scores never produce APPROVED without human review. Each new
observation invalidates the previous evaluation; approval rechecks retrieval age.

The registry retains discovery-file hashes/origins, observations, limited identity
and fingerprint metadata, evaluations, transitions, decisions, recommendations,
vacancies and campaign state. It uses transactions/savepoints and an OS-released
nonoverlap lock. Reports and exports use read-only database connections and redact
URL query values. Full source URLs remain in the dedicated Scout registry for identity.

See [architecture](ARCHITECTURE.md), [mathematics](SCORING.md),
[operations](OPERATIONS.md) and [source governance](../../SOURCE_GOVERNANCE.md).

## Dependencies and quality history

Existing feedparser, PyYAML and filelock are reused and explicitly declared for
installed execution. The one new direct dependency is `defusedxml>=0.7.1`, justified
by untrusted feed/OPML parsing: the initial stdlib parse path triggered Bandit B314
despite a declaration precheck. It was replaced with defusedxml with DTD/entity/
external processing forbidden; requirements, wheel metadata and CI install it.
No security suppression or hook bypass was introduced.

Initial hooks found formatting, unused-import and line-length issues; these were
corrected. The first baseline build revealed stale ignored `build/lib` content from
CO-DATA-002. Clean snapshot builds and an exact source-to-wheel Python-member
assertion prevent that contamination. Original operational/build artifacts were not
deleted. The corrected baseline wheel excludes both Scout and CO-DATA-002 modules.

## Executed validation

Environment: Windows, existing `.venv311`, Python 3.11.1. The final source was copied
to a fresh temporary build directory, including intended untracked files but excluding
ignored build/runtime directories.

| Gate | Actual result |
| --- | --- |
| Clean main snapshot baseline | 229 passed, 31.08 s; zero skips/warnings |
| Final Scout suite | 142 passed, 4.00 s |
| Final full suite with fresh wheel | 371 passed, 34.94 s; zero skips/warnings |
| Installed-wheel CLI | Passed outside checkout with DNS/sockets disabled; defaults/demo resources found |
| Wheel membership | Scout modules/resources present; Python members exactly match source; CO-DATA-002 cleaner absent |
| Five configured hooks | Black, isort, Flake8, Bandit and detect-secrets passed over all changed/new files |
| Focused CI Flake8 | Tracked and new Python files passed E9,F63,F7,F82 checks |
| Production preservation | 188 protected file hashes unchanged |
| Git review state | Changes unstaged; no commit, push, merge, PR or enabled schedule |

Final wheel SHA-256:
`9bc269277bbfff0b3f5d2c57cc2d5da58416c5d595ec6271eed84eb711bac11e`.

Bandit's configured `-ll` gate reports no medium/high findings in the changed Python
scope; it is not an all-severity dependency audit. No new warning was observed locally.
Python 3.12 execution and hosted CI for this uncommitted candidate remain pending.
Prior independent 3.12 results do not validate this change.

## Offline demonstration

`python -m chaos_observatory.scout demo` uses only packaged synthetic resources and
a separate temporary workspace. It discovers four candidates, validates three
(including an empty feed), records one malformed-feed failure and emits Markdown/JSON
PARTIAL reporting. All four remain UNSCORED, with no approved candidates: fixture
evidence cannot satisfy live probation or approval, even by manual exception.

## Scaling observations

Raw measured evidence: [benchmark-results.json](benchmark-results.json). Fifteen
trials cover five sizes, three repetitions each, no warm-ups. Execution includes
campaign validation, persistence, scoring and report generation under tracemalloc;
fixture generation and repeat-consistency checks are outside the timed interval.
Database size is recorded after consistency checks. Synthetic clock, sample inputs,
versions and environment are recorded. These are not live-network measurements.

| Candidates | Median s | Candidates/s | Peak Python heap MiB | DB MiB | Suspected overlap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 1.043 | 38.36 | 2.06 | 0.88 | 8 |
| 100 | 2.198 | 45.51 | 4.37 | 2.04 | 20 |
| 250 | 5.334 | 46.87 | 10.69 | 4.91 | 50 |
| 500 | 10.395 | 48.10 | 21.12 | 9.66 | 100 |
| 1,000 | 20.461 | 48.87 | 41.24 | 19.19 | 200 |

All trials preserve counts, detect the intentionally shared 20% candidate content,
pass idempotent rerun and score-consistency checks and leave fixture candidates
UNSCORED. Score digests agree across all three trials at each size. Memory is peak
Python allocations, not process RSS. Exact overlap uses an inverted index; dense
shared postings can still be expensive. Local SQLite histories have no automatic
archival or distributed coordination policy.

## Limitations and remaining field work

- No live discovery campaign or actual fourteen-day probation was executed.
- Publisher terms, metadata/classification validity, research diversity and real-world
  source-selection bias need independent review. Scores do not assess credibility,
  factual accuracy, political neutrality or editorial integrity.
- Content-quality checks are broad proxies, independent from unmerged CO-DATA-002.
  Fingerprints are exact over a bounded normalized representation, so common long
  prefixes can overstate suspected overlap; semantic/near-duplicate matching is absent.
- Feed identification is structural parsing, not complete RSS/Atom schema certification.
- OS DNS timeout behavior and live HTTP/TLS/rate behavior were not field-tested.
  External scheduler runtime limits remain important.
- Service/timer files are examples only; no Linux systemd verification, installation,
  activation or deployed scheduling is claimed.
- Retirement intent is recorded explicitly by an operator, not inferred from arbitrary
  external production registry edits. Production admission remains separately reviewed.
- Python 3.12/hosted CI remains the next integration gate.

Ready for human code review on the completed local engineering evidence. Production
admission and deployed operational qualification remain pending. Suggested commit:
`feat(scout): add isolated source research and governance (CO-SRC-002)`.

## Complete change inventory

12 existing files are modified and 41 files are created (including this record).
The implementation groups into Scout modules/defaults/demo resources, offline tests,
configuration, governance/architecture/scoring/operations/evidence, a checkout-only
benchmark, uninstalled systemd examples and packaging/CI metadata.

- `.github/workflows/pylint.yml`
- `.gitignore`
- `ARCHITECTURE.md`
- `CHANGELOG.md`
- `KNOWN_ISSUES.md`
- `README.md`
- `RESEARCH.md`
- `ROADMAP.md`
- `SOURCE_GOVERNANCE.md`
- `TESTING.md`
- `benchmarks/run_scout_benchmark.py`
- `chaos_observatory/scout/__init__.py`
- `chaos_observatory/scout/__main__.py`
- `chaos_observatory/scout/cli.py`
- `chaos_observatory/scout/config.py`
- `chaos_observatory/scout/deduplication.py`
- `chaos_observatory/scout/defaults.json`
- `chaos_observatory/scout/demo/atom.xml`
- `chaos_observatory/scout/demo/broken.xml`
- `chaos_observatory/scout/demo/empty.xml`
- `chaos_observatory/scout/demo/manifest.json`
- `chaos_observatory/scout/demo/news.xml`
- `chaos_observatory/scout/demo/publisher.html`
- `chaos_observatory/scout/demo/seeds.json`
- `chaos_observatory/scout/discovery.py`
- `chaos_observatory/scout/diversity.py`
- `chaos_observatory/scout/engine.py`
- `chaos_observatory/scout/fetcher.py`
- `chaos_observatory/scout/models.py`
- `chaos_observatory/scout/probation.py`
- `chaos_observatory/scout/recommendations.py`
- `chaos_observatory/scout/registry.py`
- `chaos_observatory/scout/reporting.py`
- `chaos_observatory/scout/scoring.py`
- `chaos_observatory/scout/validation.py`
- `config/scout-seeds.yaml`
- `config/scout.yaml`
- `docs/scout/ARCHITECTURE.md`
- `docs/scout/OPERATIONS.md`
- `docs/scout/SCORING.md`
- `docs/scout/VALIDATION.md`
- `docs/scout/benchmark-results.json`
- `pyproject.toml`
- `requirements.txt`
- `systemd/scout.service`
- `systemd/scout.timer`
- `tests/scout/conftest.py`
- `tests/scout/test_discovery_validation.py`
- `tests/scout/test_installed_scout.py`
- `tests/scout/test_network.py`
- `tests/scout/test_registry_cli.py`
- `tests/scout/test_scoring_governance.py`
- `tests/test_packaging.py`
