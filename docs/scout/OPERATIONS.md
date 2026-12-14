# Scout v1.0 operations

The Scout is independent from the production pipeline. Nothing is scheduled,
installed, enabled or fetched merely by importing/installing it. These instructions
describe operator actions; development executes only synthetic offline campaigns.

## Environment, defaults and paths

Use Python 3.11 or 3.12 with the project installed. Scout reuses feedparser, PyYAML
and filelock, now declared in wheel metadata as well as the existing development
requirements/CI installation. `python -m chaos_observatory.scout --help` works from
outside the checkout once the wheel is installed.

`defusedxml>=0.7.1` is the one new direct dependency: untrusted feed/OPML parsing
requires hardened DTD/entity/external-reference rejection. It replaces the initial
stdlib parse path flagged by Bandit; no security finding was suppressed.

Precedence is packaged `defaults.json`, explicit `--config` YAML, then CLI storage
overrides. `--workspace` controls relative output paths. With the checkout example
`--config config/scout.yaml`, relative paths use the project root. Without an explicit
config/workspace, installed execution uses `~/.chaos-observatory`, not CWD. The default
production registry is the packaged read-only `ingest/sources.yaml`; point explicitly
to the deployed registry with `--source-registry` when assessing that deployment.
Packaged/example configuration has no approved live domains or invented discoveries.

| Operational limit | Default |
| --- | ---: |
| Workers / same-host concurrency | 4 / 1 |
| Same-host completion cooldown | 2 s |
| Per-I/O timeout | 15 s |
| Redirects / retries | 3 / 2 |
| Retry backoff | 2 s × 2^attempt |
| Requests / candidates per campaign | 100 / 50 |
| Seed pages/import seeds examined | At most the candidate cap |
| Compressed / decompressed response | 5 MiB / 5 MiB |
| Feed entries evaluated per response | 200 |
| Normal probation | 14 observed days, 10 independent checks, 10 UTC dates |
| Independent observation spacing | 24 hours |
| Minimum success / identity / timestamp coverage | 95% / 95% / 90% |
| Minimum weighted component evidence | 90% |
| Maximum age of last retrieval evidence | 48 hours |
| Suspension after consecutive failures | 3 (configurable) |

All are configurable through validated configuration. Worker count is capped at 32;
retries/redirects at 10. Long publisher cooldowns/Retry-After defer the host rather
than sleeping indefinitely or shortening the publisher's restriction. Responses
support identity/gzip/zlib deflate, with explicit size and integrity limits.

## Offline demonstration

```powershell
.venv311/Scripts/python.exe -m chaos_observatory.scout demo --workspace "$env:TEMP/scout-review" --campaign-id demo-1
.venv311/Scripts/python.exe -m chaos_observatory.scout status --workspace "$env:TEMP/scout-review"
.venv311/Scripts/python.exe -m chaos_observatory.scout recommend --workspace "$env:TEMP/scout-review" --limit 20
.venv311/Scripts/python.exe -m chaos_observatory.scout export --workspace "$env:TEMP/scout-review" --format csv
```

`demo` uses packaged synthetic publisher/RSS/Atom/empty/malformed resources. It
discovers four candidates, records three valid feeds (one empty), a malformed-feed
failure and a PARTIAL campaign, and leaves all four UNSCORED. All observations are
offline_fixture; they cannot qualify for live probation or human approval. Reusing
the same campaign ID does not repeat observations. For disposable output, omit
`--workspace`: demo creates and prints a fresh temporary workspace.

The explicit fixture equivalent accepts `--fixture-dir` pointing to a local
`manifest.json` mapping canonical URLs to fixture files/status/headers. Files must
stay inside that directory and obey size limits. There is no live fallback:

```powershell
.venv311/Scripts/python.exe -m chaos_observatory.scout run --config config/scout.yaml --workspace "$env:TEMP/scout-fixtures" --seed-file config/scout-seeds.yaml --fixture-dir chaos_observatory/scout/demo
```

The `.invalid` example domains are intentionally not live sources. Never copy them
into production source registries or operational live seed lists.

## Seed import and approved live execution

Direct URLs and OPML/URL-list imports can be stored without network access:

```bash
python -m chaos_observatory.scout discover --url https://publisher.example/feed.xml
python -m chaos_observatory.scout discover --seed-file reviewed-feeds.opml
```

`.opml`, `.yaml`/`.yml`/`.json` seed files and one-URL-per-line files are supported.
YAML/JSON seeds use `{url, kind: page|feed, approved: true|false}`; classifications
are `{field: {value, provenance}}`. YAML page seeds must explicitly approve access;
importing an explicit URL/OPML list authorizes its listed seeds, not feed admission.
Discovery preserves each processed seed origin and method. Optional conventional
paths are at most ten relative public paths on approved publisher seeds; candidates
are labeled unverified path proposals until fetched.

Before live access, curate real public seeds, record permission/terms review, set
approved_domains for any cross-host feed links, select a descriptive contact-bearing
User-Agent, and choose conservative budgets and explicit coverage objectives. Hosts
from explicit approved seeds are authorized for that campaign; reevaluation without
seeds requires approved_domains in configuration. Merely seeing an external URL on a
publisher page does not authorize retrieval from that external host.

Only after those reviews, operator commands can request live work:

```bash
python -m chaos_observatory.scout discover --config /etc/chaos/scout.yaml --seed-file /etc/chaos/reviewed-seeds.yaml --allow-live
python -m chaos_observatory.scout validate --config /etc/chaos/scout.yaml --candidate-id ID --allow-live
python -m chaos_observatory.scout evaluate --config /etc/chaos/scout.yaml
python -m chaos_observatory.scout probation --config /etc/chaos/scout.yaml
python -m chaos_observatory.scout run --config /etc/chaos/scout.yaml --seed-file /etc/chaos/reviewed-seeds.yaml --allow-live
```

No such live campaign was executed for development. Run validates the least-recently
checked candidates up to the cap, then evaluates and writes a report. Discovery never
crawls arbitrary page links. All retries, robots requests and redirects consume the
same request budget. A 429 stops further access to that host for its specified delay.
HTTP 401/403 are not retried. Budget/network/validation errors produce structured
partial evidence, not invented success. Fatal input/storage failures exit nonzero.

## Review, approval and vacancies

`evaluate` and `probation` operate on stored evidence only. `status`, `recommend`,
`report` and `export` use read-only database connections; report/export can write
explicitly requested artifacts, with query values redacted and spreadsheet formula
prefixes escaped. Reports are deterministic for the same stored state and recorded
campaign timestamp. No reporting command initiates network access.

```bash
python -m chaos_observatory.scout classify --candidate-id ID --field region --value REGION --provenance "reviewed evidence reference" --reviewer NAME --reason "research classification"
python -m chaos_observatory.scout review --candidate-id ID --decision APPROVED --reviewer NAME --reason "reviewed probation and source terms"
python -m chaos_observatory.scout vacancies --retire-source SOURCE_ID --kind permanent --reviewer NAME --reason "documented permanent retirement"
python -m chaos_observatory.scout vacancies
python -m chaos_observatory.scout vacancies --vacancy-id VACANCY_ID --resolve-with APPROVED_CANDIDATE_ID --reviewer NAME --reason "preserves recorded coverage"
```

Use the same config/workspace options as the original campaign. A documented
`--exception` on review can waive unusual probation requirements only for live,
valid, nonduplicate evidence. Retirement kinds temporary/migration/experimental
record decisions without creating vacancies; duplicate_exception requires a written
justification. `--requirements` accepts a JSON object to document deliberate coverage
rebalancing. An open vacancy remains open when no qualified replacement exists.
Approval and vacancy resolution never apply production registry edits.

Full-content overlap can be resolved only through an explicit provenance-backed
`classify --field duplicate_review --value distinct_feed` decision and reevaluation.
Exact feed/redirect equivalence remains a blocker. Classification changes invalidate
the old evaluation until recomputed. These controls support human review; they do
not independently verify the truth of the reviewer-supplied classifications.

For optional volume concentration, `report --historical-measurements measurements.json`
accepts the documented [scoring input](SCORING.md). No token/document distribution is
inferred from source counts.

## Scheduling proposal, recovery and logs

Example service/timer files are `systemd/scout.service` and `systemd/scout.timer`.
They are templates only: no service or timer is installed, started or enabled.
Review users, absolute paths, permissions, the virtual environment, seed approvals,
network policy and timeout before deployment. The example daily schedule is 03:30
UTC with randomized delay; it is a proposal. Daily retrieval is appropriate for
normal probation's 24-hour independent spacing. For hundreds of candidates, increase
responsible budgets or review disjoint cohorts/cadences; ten observations across
fourteen days cannot be promised when the cap prevents daily checking.

Use a dedicated least-privileged account, read-only source/config paths and a writable
Scout workspace. Journal stdout/stderr, inspect nonzero service exits and PARTIAL
report counters, and retain campaign IDs/configuration versions. The example includes
an external 45-minute runtime limit. Application-level socket timeouts do not promise
an absolute OS DNS deadline or prove live-network fairness across publishers.

If a process is interrupted, committed observations remain. After confirming it is
no longer running, rerun a bounded campaign; the OS lock is released automatically
and abandoned RUNNING rows become INTERRUPTED. A same-ID resume skips already stored
observations; a new ID makes a new observation campaign. Inspect FAILED/PARTIAL
records and do not delete a live lock to force overlap. Use SQLite's online backup
API for a Scout DB backup; never assume a main-file-only copy includes committed WAL.
This is separate from the production CO-DB-001 drill and production backup scheduling.

## Validation and scaling

Run `python -m pytest tests/scout -q` with a freshly built wheel directory supplied
through CHAOS_TEST_WHEEL_DIR for installed-wheel checks. Tests disable sockets and
inject clocks/responses. Baseline main has 229 tests; CO-DATA-002's 303-test result is
not this branch's baseline. Builds must use a fresh source snapshot: old ignored
`build/lib` residue can otherwise leak modules from another branch into a wheel.
Packaging checks compare wheel Python members to actual source files.

Reproduce synthetic scaling with
`python -m benchmarks.run_scout_benchmark --sizes 40 100 250 500 1000 --repetitions 3 --output /tmp/scout-benchmark.json`.
It generates explicit fixtures in temporary directories, times campaign/validation/
persistence/scoring/reporting, measures peak Python allocations with tracemalloc,
and checks repeated-campaign idempotence and score consistency. Fixture generation
and repeat checks are outside the timed interval; database size is measured after
the consistency check. Exact overlap is intentionally shared by 20% of candidates.
There are no warm-ups; all trials are retained. Memory is not process RSS. No
synthetic result establishes live throughput, source quality or fourteen-day validity.

Local measured results (three trials per size, Windows/Python 3.11.1, 20 logical
processors) are retained in [raw trial data](benchmark-results.json):

| Candidates | Median seconds | Candidates/s | Peak Python heap MiB | DB MiB after consistency check | Suspected-overlap candidates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 1.043 | 38.36 | 2.06 | 0.88 | 8 |
| 100 | 2.198 | 45.51 | 4.37 | 2.04 | 20 |
| 250 | 5.334 | 46.87 | 10.69 | 4.91 | 50 |
| 500 | 10.395 | 48.10 | 21.12 | 9.66 | 100 |
| 1,000 | 20.461 | 48.87 | 41.24 | 19.19 | 200 |

Every trial preserves candidate/observation counts, detects the intentionally shared
content, remains UNSCORED for fixture evidence, and passes idempotency and score
consistency checks. Score digests also agree across the three trials at each size.
Tracemalloc instrumentation is included in timings; heap is not process RSS. No
live throughput or publication-quality claim follows from these numbers. Final
test/package results are recorded in [VALIDATION.md](VALIDATION.md).

### Fresh source build for review

To avoid stale `build/lib` artifacts, copy the current tracked and untracked source
files to a newly created temporary directory, then build there. Do not copy ignored
build/runtime directories or delete existing operational artifacts:

```powershell
$scoutRepo = (Get-Location).Path
$scoutPython = Join-Path $scoutRepo '.venv311/Scripts/python.exe'
$scoutBuildRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('scout-build-' + [guid]::NewGuid().ToString('N'))
$scoutSourceRoot = Join-Path $scoutBuildRoot 'source'
$scoutWheelDir = Join-Path $scoutBuildRoot 'wheels'
New-Item -ItemType Directory -Path $scoutSourceRoot,$scoutWheelDir | Out-Null
$scoutFiles = @(git ls-files) + @(git ls-files --others --exclude-standard)
$scoutFiles | Sort-Object -Unique | ForEach-Object {
    $scoutDestination = Join-Path $scoutSourceRoot $_
    New-Item -ItemType Directory -Force -Path (Split-Path $scoutDestination) | Out-Null
    Copy-Item -LiteralPath (Join-Path $scoutRepo $_) -Destination $scoutDestination
}
& $scoutPython -m pip wheel --no-deps --wheel-dir $scoutWheelDir $scoutSourceRoot
if ($LASTEXITCODE -ne 0) { throw 'Scout wheel build failed' }
$env:CHAOS_TEST_WHEEL_DIR = $scoutWheelDir
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $scoutPython -m pytest -q -rs
```

The configuration example exposes the full set of versioned limits, weights,
thresholds, probation and fingerprint settings; packaged defaults support installed
execution. Runtime source URLs retain meaningful query parameters in the database.
Console/report/export URLs redact query values; use the recorded original seed or
read-only Scout database when the exact query is needed for human admission review.
