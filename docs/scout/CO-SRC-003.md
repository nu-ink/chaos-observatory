# CO-SRC-003 — Publisher directory feed discovery validation

Engineering review date: December 22, 2026, America/Chicago. Live timestamps are
December 23 UTC. All requested local acceptance gates passed on Python 3.11.1.
This is a local review candidate; it has not been pushed, merged or deployed.

## Repository, branch and environment

- Repository: `nu-ink/chaos-observatory`; verified origin is
  `git@github.com:nu-ink/chaos-observatory.git`.
- Original checkout: clean `main` at
  `acd2b52d1bd1d44075a036b75095c71a71cf53a5`.
- `origin/feature/co-src-002-scout` was fetched and verified as the Scout base.
  Scout is absent from the current default branch; that default is therefore
  unsuitable as the integrated base.
- Recorded base SHA: `7d067274c6ca4bcdde695a435d09e9403cce27d0`.
- Dedicated branch: `feature/co-src-003-enhanced-feed-discovery`.
- Worktree: `C:/Users/ghost/Desktop/CHAOS/chaos-observatory-co-src-003`.
  No existing CO-SRC-003 branch or worktree was found. No reset, stash, overwrite,
  merge or deletion was used. The original checkout remains clean and on main.
- Read the entire supplied specification and both appendices before editing;
  read setup, CI, Scout architecture, operations, scoring, validation, governance
  and discovery/transport/registry tests. No applicable AGENTS.md was found in
  the worktree or parent directories.
- Windows development runner, CPython 3.11.1, pytest 9.2.0. Baseline used the
  existing `.venv311` interpreter. Final validation used a separate worktree
  `.venv`, sharing read-only installed dependency paths from the existing project
  environments. Editable installation was performed only in the new environment.
  No new production dependency was introduced.
- Final commit SHA and clean working-tree status accompany the engineering handoff.

Branch establishment commands, run from the original checkout (the `-c` option
addresses Git's different-owner check without changing global Git configuration):

```powershell
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory status --short --branch
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory remote -v
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory fetch origin
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory branch -a
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory worktree list
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory rev-parse origin/feature/co-src-002-scout origin/main
git -c safe.directory=C:/Users/ghost/Desktop/CHAOS/chaos-observatory worktree add -b feature/co-src-003-enhanced-feed-discovery ../chaos-observatory-co-src-003 origin/feature/co-src-002-scout
```

## Reproduction and test-driven corrections

Appendix A and Appendix B are frozen independently as
`tests/scout/fixtures/nasa-directory.html` and `nasa-expected.txt`. The latter has
29 distinct entries and is read only for expected-set assertions. It is never
passed to discovery as seed input or derived from the parser, HTML or live site.

The pre-change reproduction called the real `discover` function with exactly
one approved page seed, no feed seeds and no conventional paths. Its fake
transport returned HTTP 200 `text/html` only for the directory, asserting on any
unexpected URL or purpose. Actual result:

```text
URLs: ['https://www.nasa.gov/feed/']
approved_seeds: 1
publisher_pages_examined: 1
errors: []
candidate_limit_reached: false
duplicate_discoveries: 0
seeds_deferred: 0
```

This agrees with the supplied Behemoth campaign description. Behemoth itself was
not accessed or rerun. The new exact-set acceptance test was executed before any
production edit and failed: **1 failed**, 28 missing URLs, zero unexpected URLs.
The cause was `FeedLinks.handle_starttag` considering only `<link rel="alternate">`
metadata; the 29 ordinary anchors were never examined.

An additional test caught an implementation defect during development: with cap 1,
ten anchors before a late metadata declaration preserved the metadata candidate
but initially lost its earlier anchor evidence. The new test failed before its
correction. A metadata-only pass now identifies priority URLs before the anchor
pass, preserving both methods for that candidate without retaining every anchor.
Both passes operate on the same already-fetched, byte-limited page; they make no
additional network requests.

## Implementation and preserved boundaries

Only `chaos_observatory/scout/discovery.py` changes production behavior.

- Anchor evidence recognizes exact `feed`, `feeds`, `rss`, `atom` path segments,
  `.rss`/`.atom` endings, RSS/Atom/RDF MIME types and recognized `feed=` query values
  (`rss`, `rss2`, `rss1`, `rss0.92`, `atom`). Generic/XML URLs require a clear RSS or
  Atom label in visible text, title or aria-label. Bare XML MIME types alone are
  insufficient for anchors. Evidence matching is generic, with no NASA checks.
- Existing metadata handling and `html_autodiscovery` provenance remain. Metadata
  is processed before anchors regardless of their order in the page. Anchors use
  `html_anchor`; their provenance records the approved publisher seed. Candidate
  IDs still use the existing canonical URL and stable-ID function.
- Relative links use the final response URL and the existing first-valid-base
  behavior. Canonicalization remains shared. Empty/fragment-only targets, raw
  controls, malformed URLs, credentials, unsafe schemes, private literal IPs and
  the response directory URL are rejected. Anchors cannot approve their hosts:
  only explicitly approved seed hosts or configured hosts are eligible. Subdomains
  receive no implicit approval; a redirect or base tag grants no host authority.
- Discovery does not follow anchors, validate candidate endpoints, evaluate scores
  or admit sources. All HTTP, DNS pinning/public-address checks, TLS, robots,
  redirects, timeouts, byte limits, budgets, concurrency and cooldown controls remain
  in the unchanged transport. Direct submissions, direct-feed detection, OPML,
  conventional paths, packaged fixtures, governance and registry schema are unchanged.
- Per-page stores are bounded by the campaign cap plus one overflow sentinel,
  with bounded additional priority URLs from metadata and already selected candidates.
  They scale with the configured cap, rather than with repeated anchors. Label text
  and each label attribute are limited to 512 characters. Repeated links increment
  duplicate evidence counts without growing provenance. Each distinct method/seed
  evidence is merged once for a retained canonical URL. Candidate insertion is
  deterministic, metadata first, and never exceeds the campaign cap. Duplicate
  evidence is still merged at an exactly full cap; duplicates alone do not mark
  a campaign truncated.
- No scoring changes, production manifest, dependency changes, policy relaxations,
  production source changes, timer changes or unrelated test edits are included.

## Offline validation

Commands were executed from the feature worktree. PowerShell call syntax below
uses the actual interpreters. Before the isolated environment existed, equivalent
checks used `../chaos-observatory/.venv311/Scripts/python.exe`.

```powershell
# Baseline, before production edits:
& ../chaos-observatory/.venv311/Scripts/python.exe -m pytest tests/scout -q
# Red acceptance gate, before production edits:
& ../chaos-observatory/.venv311/Scripts/python.exe -m pytest tests/scout/test_directory_discovery.py::test_nasa_directory_exact_set -q
# Additional red gate during implementation:
& ../chaos-observatory/.venv311/Scripts/python.exe -m pytest tests/scout/test_directory_discovery.py::test_late_metadata_keeps_earlier_anchor_evidence_at_cap -q
# Focused green run before the additional cap test:
& ../chaos-observatory/.venv311/Scripts/python.exe -m pytest tests/scout/test_directory_discovery.py tests/scout/test_discovery_validation.py -q
# Editable installation in isolated validation environment:
& .venv/Scripts/python.exe -m pip install --no-deps -e '.[dev]'
# Build from a fresh source snapshot, not an existing build/lib directory:
& .venv/Scripts/python.exe -m pip wheel --no-deps --wheel-dir "$validationRoot/wheels" "$validationRoot/source"
$env:CHAOS_TEST_WHEEL_DIR = "$validationRoot/wheels"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& .venv/Scripts/python.exe -m pytest -q -rs
& .venv/Scripts/python.exe -m pytest tests/scout -q -rs
# All five configured hooks, including intended new resources and report:
& .venv/Scripts/python.exe -m pre_commit run --files chaos_observatory/scout/discovery.py tests/scout/test_directory_discovery.py tests/scout/fixtures/nasa-directory.html tests/scout/fixtures/nasa-expected.txt docs/scout/CO-SRC-003.md docs/scout/evidence/CO-SRC-003-live.json
```

The source snapshot was created in a new `tempfile.mkdtemp` directory by copying
only the union of `git ls-files --cached --others --exclude-standard` paths.
No ignored build/runtime directories were copied. The validation wheel is:

```text
chaos_observatory-0.1.0-py3-none-any.whl
SHA-256: 7c3a2fc2928ee2bf9cf5c295e205eb2ebd6512c1973001b9a0cefd7cc358dd45
```

CI syntax/undefined-name lint was run using the actual CI selection against the
union of tracked and new Python files, rather than omitting the new test:

```python
files = subprocess.check_output([
    'git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'
]).decode().split('\0')
python_files = sorted({name for name in files if name.endswith('.py')})
subprocess.run([
    sys.executable, '-m', 'flake8', '--select', 'E9,F63,F7,F82', *python_files
], check=True, timeout=60)
```

| Gate | Actual result |
| --- | --- |
| Baseline Scout | 141 passed, 1 skipped, 2.41 s; only installed-wheel gate skipped because no wheel was supplied |
| New NASA exact-set test before production changes | 1 failed, as required: 28 missing, zero unexpected |
| Initial focused discovery/validation tests | 99 passed, 1.13 s |
| Late-metadata cap test before correction | 1 failed, as required for the identified evidence-loss defect |
| Final complete Scout suite with wheel | 198 passed, 5.15 s; zero skips/warnings |
| Final full offline regression suite with wheel | 427 passed, 46.95 s; zero skips/warnings |
| New directory acceptance cases | 56 cases included in final totals |
| Editable installation / isolated wheel build | Passed |
| Installed-wheel CLI/defaults/demo and wheel/source membership | Passed in the regression suites |
| CI E9,F63,F7,F82 lint | Passed, 90 Python files |
| Black, isort, Flake8, Bandit `-ll`, detect-secrets | All configured hooks passed |
| `git diff --check`, staged whitespace check and complete staged diff review | Passed |

The offline NASA test asserts exact canonical URL equality, unique IDs, 28 anchor-only
candidates and both methods on the single general feed. A strict one-page fake
ensures no unexpected fetch. A separate real CLI run uses the existing explicit
fixture transport, asserts on each fetch, persists 29 candidates/30 provenance
records/zero observations and exports exactly 29 CSV rows. A second fresh campaign
ID preserves those counts. The CLI receives only the one page seed.

Other cases cover a synthetic non-NASA publisher; metadata-only, anchor-only and
mixed ordering; relative/final/base URLs; query identity and fragments; repeated
anchors; malformed markup and URLs; unrelated navigation, deceptive substrings,
ambiguous XML and sitemaps; unsafe schemes/credentials/private IPs; off-policy hosts
and subdomains; explicit cross-host approval; cap 1 and cap 2; deterministic repeated
results; and late-metadata precedence under overflow. Existing security, direct feed,
seed/OPML, conventional path, registry, scoring, probation, governance, pipeline and
packaging tests remain intact and pass. Regression tests require no live NASA access.

## Controlled live experiment

Only after the offline suite, packaging and lint passed, CLI flags were checked
with `discover --help` and `export --help`. One discovery campaign was run in a newly
created temporary workspace. It received only `https://www.nasa.gov/rss-feeds/` as an
approved page, with no feed seeds, fixture transport, conventional paths or config
limit overrides. Existing user-agent and all project defaults were retained.

Executed PowerShell equivalent of the specified Bash experiment:

```powershell
$nasaWorkspace = Join-Path ([System.IO.Path]::GetTempPath()) ('co-src-003-nasa-live-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $nasaWorkspace | Out-Null
Write-Output $nasaWorkspace
& .venv/Scripts/python.exe -m chaos_observatory.scout discover --workspace "$nasaWorkspace" --campaign-id co-src-003-nasa-live --allow-live --page https://www.nasa.gov/rss-feeds/
& .venv/Scripts/python.exe -m chaos_observatory.scout status --workspace "$nasaWorkspace"
& .venv/Scripts/python.exe -m chaos_observatory.scout export --workspace "$nasaWorkspace" --format csv --output "$nasaWorkspace/discovered.csv"
```

`--output` replaces shell redirection to retain the CLI's UTF-8 CSV file writing.
Exit codes were recorded immediately after each command. Comparison used
`csv.DictReader` on the exported `feed_url` column and the independently frozen
Appendix B, with methods read from the dedicated registry through a read-only
connection. A reporting-helper typo (`Registry.campaign` rather than `campaigns`)
failed once during evidence extraction; it was corrected and the same stored
campaign was read again. No additional live campaign or request was made.

| Measurement | Observed live result |
| --- | --- |
| Campaign ID / status | `co-src-003-nasa-live` / COMPLETE |
| UTC start / completion | 2026-12-23T02:36:29+00:00 / 2026-12-23T02:36:32+00:00 |
| Discover / status / export exit codes | 0 / 0 / 0 |
| Approved seeds / publisher pages examined | 1 / 1 |
| Actual HTTP request attempts | 2 total, accounted for by robots.txt and the directory page; no retries or redirects needed |
| Discovered candidates / unique IDs / CSV rows | 29 / 29 / 29 |
| Intersection with frozen expected set | 29 / 29 |
| Missing URLs / unexpected URLs | 0 / 0, separately empty |
| Duplicate CSV rows / duplicate candidate records | 0 / 0 |
| Duplicate discovery evidence | 1: general `/feed/` in metadata and an anchor |
| Unique method/seed provenance records | 30 |
| Candidate cap reached / deferred seeds | false / 0 |
| Errors | `[]` |
| Candidate endpoints checked / stored observations / evaluations | 0 / 0 / 0 |
| Valid / admitted / in probation | 0 / 0 / 0 |
| DISCOVERED / UNSCORED | 29 / 29 |

Machine-readable campaign configuration, summary, exit codes and all 29 comparisons
are preserved in [CO-SRC-003-live.json](evidence/CO-SRC-003-live.json). Databases, full
downloaded pages, environments, CSV intermediates and transient outputs are excluded
from the commit. Live URL set drift from the frozen manifest was not observed.
The supplied historical response hash
`dd16afd15c084147fb4ba8cfe68155941ccb6faa66c99b1b1e93a837b0524899`
is a reference from the specification; no byte-for-byte equality with it is claimed.

## Candidate-by-candidate comparison

All expected entries are listed individually. The offline and live sets are each
exactly equal to the frozen canonical manifest. No extra URLs were found in either.
Methods below are the live recorded methods and agree with the offline fixture.

| Frozen expected URL | Offline discovered | Live discovered | Evidence method(s) |
| --- | --- | --- | --- |
| https://www.nasa.gov/aeronautics/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/ames/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/armstrong-test-facility/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/armstrong/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/giss/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/glenn/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/goddard/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/hq/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/ivv/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/johnson/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/jpl/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/kennedy/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/langley/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/marshall/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/michoud/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/nssc/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/stennis/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/wallops/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/centers-and-facilities/white-sands/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/feed/ | Yes | Yes | `html_anchor`, `html_autodiscovery` |
| https://www.nasa.gov/feeds/iotd-feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/feeds/podcasts/curious-universe | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/feeds/podcasts/houston-we-have-a-podcast | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/feeds/podcasts/small-steps-giant-leaps | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/feeds/podcasts/universo-curioso-de-la-nasa | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/missions/artemis/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/missions/station/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/news-release/feed/ | Yes | Yes | `html_anchor` |
| https://www.nasa.gov/technology/feed/ | Yes | Yes | `html_anchor` |

## Failures, limitations and disposition

- The first fetch under the restricted runner failed with
  `ssh: connect to host github.com port 22: Permission denied`. Fetch succeeded in
  the permitted unrestricted runner before the base/branch was established.
- Restricted-runner formatting/version commands stalled. Those identified task
  process trees were stopped; formatting and all quality hooks subsequently passed
  outside that restriction. No hook or security check was disabled. The baseline
  wheel skip was closed by building a fresh wheel and rerunning the complete suite.
- The initial staged whitespace check flagged CRLF line endings in the newly
  generated JSON evidence. The file was normalized to LF and restaged; the repeated
  whitespace check passed. No evidence values were changed.
- Two intentionally failing test runs are documented above; neither failure was
  hidden by changing the manifest or relaxing acceptance criteria. No unresolved
  test failure remains.
- Python 3.12 and hosted CI were not executed; local validation covers Python 3.11.1
  on Windows. The checked-out CI has lint, packaging and regression steps, with no
  Linux service-verification step. No systemd installation or deployment was done.
- Discovery heuristics propose URLs; they do not prove RSS/Atom validity, publisher
  trust, content quality, terms compliance for later use or admission eligibility.
  Generic ambiguous labels outside the recognized RSS/Atom forms, encoded path
  variants and labels beyond the 512-character bound can be missed. Human review
  and explicit later feed validation remain required.
- The live result is one point-in-time directory observation. Future publisher drift
  can change it. Larger caps require explicit configuration; over-cap candidates are
  deferred deterministically and not recursively fetched.
- Transport safety was exercised by the retained offline security suite and this
  limited live campaign; the campaign is not a comprehensive live stress or DNS
  timeout experiment. No candidate endpoint, probation or fourteen-day qualification
  was tested or claimed.
- No production registry, ingestion, database, history, protected report, Behemoth
  service or timer was changed. Only the six scoped files below are committed.
- All requested local gates are closed. Ready for engineering review; no merge or
  production admission is recommended without the separate human review process.

## Scoped change inventory

1. `chaos_observatory/scout/discovery.py` — bounded generic anchor extraction and evidence merging.
2. `tests/scout/test_directory_discovery.py` — 56 offline acceptance cases and CLI persistence/export checks.
3. `tests/scout/fixtures/nasa-directory.html` — frozen Appendix A reproduction.
4. `tests/scout/fixtures/nasa-expected.txt` — independent frozen Appendix B set.
5. `docs/scout/CO-SRC-003.md` — this engineering validation report.
6. `docs/scout/evidence/CO-SRC-003-live.json` — structured live campaign and 29-row comparison evidence.
