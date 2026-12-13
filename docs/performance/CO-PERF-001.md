# CO-PERF-001 — Ingestion performance and integration report

Local work date: **December 11, 2026, America/Chicago**. Machine artifacts and commit
timestamps use UTC (December 12). Status: **engineering validation complete** using
the supplied independent Ubuntu measurements and fresh local closure checks.
The raw Ubuntu exports are available for full campaign-schema validation and
a failure-identity audit across the twelve live runs. Production deployment and
integration approval remain separate. Default workers remain **1**. Main was
unmerged at engineering closure; CO-PERF-001 subsequently merged in `fe5ba4b`
(December 12, 2026). The CO-OBS-001 integration remains pending review.

## 1. Executive summary

Host-aware retrieval is implemented, deterministic and bounded under the recorded
tests. CO-OBS-002 was reproduced in real subprocess pipes and fixed. The reproducible
benchmark harness measures controlled or explicitly authorized live campaigns without
writing operational data. A fresh controlled campaign at `3d06b06` passed all integrity
gates with five measured repetitions per 1/2/4/8 workers. The independent Ubuntu
summary at `4b6948d` now supplies 20 controlled and 12 live measured runs, plus four
controlled warm-ups. Eight workers has the fastest controlled/live medians, lowest
observed live sample SD, unchanged 97.5% live feed success, and peak live RSS below
750 MiB. It is the **preferred operational configuration**. The application default
stays one; this recommendation does not deploy the change or approve integration.

Evidence:
[accepted controlled campaign](evidence/windows-controlled.json),
[preserved failed clock audit](evidence/windows-initial-clock-audit.json),
[operator-supplied initial live results](evidence/ubuntu-initial-live.json),
[final local validation](evidence/validation-local.json).

Closure evidence: [typed independent summary](evidence/ubuntu-acceptance-summary.json),
[controlled summary](evidence/ubuntu-controlled-summary.md),
[repeated live summary](evidence/ubuntu-live-summary.md),
[Ruff provenance](evidence/static-analysis-provenance.json), and
[fresh local closure validation](evidence/closure-validation-local.json).
The raw [controlled](evidence/ubuntu-controlled.json) and
[live](evidence/ubuntu-live.json) exports are available. The summary files were
rendered earlier from supplied measured statistics under the permitted fallback.
The summary passes its separate Draft 2020-12 schema. Validation of the raw
campaigns against `benchmarks/campaign.schema.json` remains pending.

## 2. Original performance problem

The sequential collector waited for every HTTP response and then imposed its delay
before the next feed. The initial operator-reported VM baseline took 65.26 seconds
for 40 feeds, using 15.84 seconds of process CPU. Network waiting and throttling were
substantial components; this does not imply every workload is purely I/O-bound.
Collection health, registry ordering and article identity had to survive concurrency.

## 3. Architecture before and after

```mermaid
flowchart LR
    A[Before: nested sequential feed loop] --> B[Retrieve / validate / write / sleep]
    C[Now: indexed FeedJob metadata] --> D{workers = 1?}
    D -->|Yes| E[Sequential fetch_job / existing delay]
    D -->|No| F[Eligible configured host / bounded thread pool]
    F --> G[Ordered FetchResult buffer]
    E --> H[Main-thread validation / normalization / JSONL / counters]
    G --> H
    H --> I[Flushed JSONL events / CollectionSummary]
    I --> J[Existing publication and partial-coverage protections]
```

See [Architecture](../../ARCHITECTURE.md) for component, sequence and lifecycle
diagrams. Worker precedence remains CLI → YAML → 1, with actual integers 1–16 only.

## 4. Implementation decisions

| Commit | Change |
| --- | --- |
| `5a18d51` | Remove global parser User-Agent assignment; retain the HTTP header. |
| `de3c703`, `53898e9` | Worker configuration, standalone resolver and configured/effective mode logging. |
| `755e26c` | Typed fetch jobs/results and isolated retrieval timing/failures. |
| `3b43bad` | Host-aware ThreadPoolExecutor scheduling, ordered buffering and telemetry. |
| `840cfc8` | CO-OBS-002 event serialization/flush remediation and real merged-pipe tests. |
| `b42e99f` | Collection-thread ownership test for the centralized emitter. |
| `e2c5ee4` | Controlled/live benchmark harness, schema, HTTP fixtures and integrity contracts. |
| `3d06b06` | High-resolution monotonic scheduling/audit clocks and timeout-handler audit correction. |
| `4b6948d` | Validated implementation/report checkpoint used by the independent Ubuntu campaign; Python implementation unchanged from `3d06b06`. |

At most one job per normalized configured hostname is active. Cooldown begins when
completion is observed, including anticipated failures. Eligible unrelated hosts
progress independently. Admission is bounded at `workers` futures and `2 * workers`
submitted-but-unyielded jobs. A reserved slot permits the next ordered pending job
to progress even behind a full reorder buffer. Metadata is O(feed count); parsed
result count is O(workers), with no production per-response byte cap introduced.
All normalization, persistence, accounting and structured emission stay on the
collection thread. Expected retrieval/I/O/invalid-feed errors remain per-feed;
unexpected retrieval or processing exceptions propagate and join the pool.

**CO-OBS-002 root cause:** `print()` can write a large stdout JSON body separately
from its newline. Buffered stdout left that newline pending while line-buffered
stderr flushed another event into the same merged physical line. Both sequential
and concurrent subprocess collection reproduced `JSONDecodeError: Extra data`.
The emitter now writes JSON plus LF together, then flushes. It preserves fields and
redacts diagnostic URL credentials/query values/fragments; raw records are unchanged.
The subprocess regressions parse every emitted success, failure, warning and summary.

## 5. Benchmark methodology

The [checkout-only harness](../../benchmarks/README.md) runs a new collector process
per execution, snapshots the registry, records metadata and rotates a seeded initial
configuration order across rounds. Controlled defaults are five measured runs and
one separate warm-up per 1/2/4/8 workers. No 16-worker trial was executed. Wall time
includes child startup; collector-reported ingestion time is retained separately.
Normalization, fixture-server work and post-timeout draining occur outside measured
collector wall/CPU/RSS. Resource methods are recorded per run.

The standard workload uses real Requests/feedparser calls to **16 feeds on 10 distinct
loopback IP hostnames**, with no DNS or OS modifications. It combines independent
uniform hosts, queued/slow hosts, mixed latencies, RSS/Atom, valid empty and malformed
feeds, HTTP 503, a 1.2-second response against a one-second timeout, a usable bozo feed,
out-of-order completion, multiple feeds per source and a large response. Responses
are limited to 256 KiB; a 25-item cap is exercised. Expected output is **12 successes,
4 intentional failures, 75 documents, partial status**, with one valid-empty feed
and one parse warning per run.

Generated campaigns are isolated under ignored `benchmarks/results/`. Original logs
are never repaired. Live mode requires `--allow-live`, defaults to three measured
runs per configuration, supports an inter-run publisher cooldown, records exact
failed-feed identities, and stops on observed HTTP 401/403/429 without retries.
HTML access challenges returned as HTTP 200 still require operator interpretation.

## 6. Hardware and software environment

| Environment | Evidence |
| --- | --- |
| Local controlled | Python 3.11.1; Windows (Python reports OS release `10`), AMD64; 20 available logical processors; 137350049792 bytes physical memory. No machine/user name captured. |
| Measured code | `3d06b06cecfb4f616aa9d4e79404140af3924e3c`; benchmark code SHA-256 `1a2e5592a0250ff4232909334ea804560a18f16aecc364fb03842c34b844989d`. |
| Accepted campaign | `controlled-standard-hires-20261211`; UTC 2026-12-12 03:45:49–03:47:26; seed 20261211. The recorded dirty flag reflects documentation edits; measured Python code was committed and unchanged. |
| Initial live VM | Operator-reported Ubuntu VMware, Python 3.12.16, 2 vCPUs, approximately 15 GiB RAM, code `3b43bad`. Not accessed remotely by Codex. |
| Final independent VM evidence | Operator-supplied controlled/live summaries and wheel-inclusive regression for `4b6948d5ad7c7165471ac2d257871855039a9406`; same reported Ubuntu/Python 3.12.16/2-vCPU/~15-GiB environment; seed 20261211. Raw run timestamps were not supplied. |
| Original registry | 40 feeds / 32 configured hostnames; SHA-256 `be3672510d4defbd5b0fb314adef1d04a0dca726ce2308736ba4e2d3fc7f96fc`, unchanged before/after both local campaigns and final validation. |

## 7. Historical benchmark comparison

The README's older recursive/targeted Bandit timings measured different scan scopes,
not RSS throughput. They are preserved as development-tool history and are not an
ingestion baseline. The initial live RSS observations below are from a different
workload and environment than the controlled campaign and are not pooled with it.

The first local standard campaign at `e2c5ee4` is also preserved. It completed all
24 runs with equal records but returned exit 1 after **five apparent short sequential
cooldowns**. `time.get_clock_info()` established 15.625 ms `GetTickCount64` resolution,
too coarse for a 20 ms audit. `perf_counter()` was monotonic/non-adjustable with 100 ns
reported resolution. Scheduling and observation now use that clock. Timed-out server
handlers are excluded from the client-parallelism indicator because they can outlive
the client. A fresh campaign was run; no old event or HTTP trace was rewritten.

## 8. Accepted controlled results

### Historical Windows campaign

Five measured trials per row; four additional warm-ups are excluded from statistics.
Values below are rounded; the evidence JSON retains exact measurements.

The HTTP audit allows 2 ms observation tolerance, while virtual-clock regressions
test scheduler deadlines directly. A strict check of all 144 adjacent same-host
pairs across the accepted campaign (including warm-ups) found a minimum observed
gap of **23.407 ms** against the configured 20 ms, with zero gaps below 20 ms.

| Workers | Min s | Median s | Mean s | Max s | Sample SD s | Median docs/s | Reduction | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.717 | 2.732 | 2.738 | 2.767 | 0.021 | 27.457 | 0.000% | 1.000× |
| 2 | 1.893 | 1.914 | 1.913 | 1.932 | 0.014 | 39.180 | 29.922% | 1.427× |
| 4 | 1.559 | 1.566 | 1.566 | 1.575 | 0.007 | 47.902 | 42.682% | 1.745× |
| 8 | 1.388 | 1.391 | 1.398 | 1.411 | 0.011 | 53.904 | 49.064% | 1.963× |

All 24 runs matched independently defined expected outcomes and identical ordered
raw/normalized hashes. All observed overlap, cooldown, capacity, outstanding-work,
invalid-log and unexpected-summary counters were zero. Independent-host overlap was
observed for 2/4/8 workers, and not for one worker after excluding abandoned timeout
handlers. No unexpected deadlock was observed. These trials establish behavior for
this fixture, not universal scheduler liveness under every possible environment.

### Independent Ubuntu campaign at `4b6948d`

Five measured repetitions and one warm-up per configuration; statistics preserve
operator-supplied precision rather than recalculating ratios from rounded medians.

| Workers | n | Min s | Median s | Mean s | Max s | Sample SD s | Reduction | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 2.547 | 2.549 | 2.564 | 2.587 | 0.021 | 0% | 1.000× |
| 2 | 5 | 1.711 | 1.759 | 1.759 | 1.802 | 0.033 | 31.018% | 1.450× |
| 4 | 5 | 1.372 | 1.384 | 1.387 | 1.407 | 0.013 | 45.697% | 1.842× |
| 8 | 5 | 1.219 | 1.231 | 1.233 | 1.248 | 0.012 | 51.698% | 2.070× |

Reported controlled equivalence is true. Mismatches, invalid structured records,
unexpected summary discrepancies, same-host overlaps, cooldown violations, worker
violations and outstanding-limit violations are all zero. The **75% success rate is
the fixture's expected invalid-feed/HTTP-error/timeout mix**, not production loss.
No controlled CPU/RSS figures or per-run hashes were supplied in this summary; those
remain unavailable here. Local Windows evidence and independent Ubuntu evidence are
kept separate rather than pooled.

## 9. Available live results

### Initial single-run observations (historical)

**Operator-supplied, one observation per configuration, code `3b43bad`.** Original
artifacts remain on the VM under `~/chaos-benchmarks/co-perf-001/20261211_210854`.
The raw directory was not accessed here. Concatenated structured records were reported
in every initial run; exact invalid-line counts for that historical campaign are
unavailable. The post-fix repeated campaign is documented separately below.

| Workers | Wall s | Ingestion s | Peak RSS KiB | User CPU s | System CPU s | Process CPU | Successful feeds | Documents |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65.26 | 65.026 | 442628 | 15.12 | 0.72 | 24% | 39/40 | 1097 |
| 2 | 30.13 | 29.849 | 458232 | 15.62 | 0.63 | 53% | 39/40 | 1098 |
| 4 | 28.63 | 28.336 | 472016 | 15.62 | 0.63 | 56% | 39/40 | 1097 |
| 8 | 24.83 | 24.547 | 482964 | 15.87 | 0.77 | 67% | 39/40 | 1099 |

All runs returned exit 0 with partial status and one failed feed. Reported peak
outstanding work was unavailable for one worker and 4/8/16 for 2/4/8 workers. Reported
swap activity was zero. Process CPU percentages are not whole-VM utilization.
The single 8-worker comparison is approximately 62.0% shorter / 2.63× faster; this
does not establish a statistically validated live speedup or article equivalence.

### Independent repeated live campaign at `4b6948d`

Three measured runs per configuration, twelve total, with no live warm-ups:

| Workers | n | Min s | Median s | Mean s | Max s | Sample SD s | Reduction | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 52.095 | 53.685 | 54.147 | 56.660 | 2.318 | 0% | 1.000× |
| 2 | 3 | 28.393 | 28.643 | 29.355 | 31.030 | 1.456 | 46.647% | 1.874× |
| 4 | 3 | 24.844 | 27.671 | 27.694 | 30.568 | 2.863 | 48.457% | 1.940× |
| 8 | 3 | 24.357 | 24.915 | 24.987 | 25.689 | 0.669 | 53.591% | 2.155× |

The supplied summary reports zero invalid structured records, collection-summary
discrepancies, worker-capacity violations and outstanding-limit violations; no early
campaign stop. **Live controlled-equivalence is not applicable. Live hostname overlap
and cooldown were not measured by the analyzer and remain null, not zero.** Full raw
export import is pending, including the exact unsuccessful-feed identities. Equal
97.5% success rates do not establish that all twelve runs failed for the same source.
Three samples do not establish reliable tail latency or a universal performance optimum.

## 10. CPU and memory analysis

| Workers | Controlled peak RSS KiB range | Controlled median total process CPU s |
| ---: | ---: | ---: |
| 1 | 33048–33192 | 0.359375 |
| 2 | 33252–33464 | 0.359375 |
| 4 | 33392–33524 | 0.343750 |
| 8 | 33512–33676 | 0.343750 |

Windows measurements use `GetProcessTimes` and peak working set. Small CPU differences
are not evidence of an improved parsing algorithm. The accepted local maximum is
33676 KiB; it cannot predict memory for the 40-feed live workload. Initial VM
8-worker memory was about 39.4 MiB above sequential, and the 4-worker single peak
was about 461.0 MiB. The final repeated VM resource measurements are:

| Workers | Live peak RSS KiB range | Median CPU s | Feed success | Documents/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 443140–443352 | 15.740 | 97.5% | 20.490 |
| 2 | 458476–462228 | 16.380 | 97.5% | 38.404 |
| 4 | 470108–497912 | 16.240 | 97.5% | 39.753 |
| 8 | 480644–487964 | 16.320 | 97.5% | 44.151 |

The eight-worker observed maximum is **476.5 MiB**, below 750 MiB; the maximum
across every tested configuration is 486.2 MiB. These are observed ranges, not memory
guarantees for arbitrary inputs. Windows swap activity is explicitly unavailable; Unix/GNU Time swap counters
can be unsupported and a zero count is not proof of no swap I/O.

## 11. Data integrity validation

Canonicalization removes only each row's top-level `ingested_at_utc`; it sorts source
filenames/object keys, never records. UTC partition names and external output paths
are not part of record identity. Raw hashes retain feed/entry IDs, exact article URLs,
titles, publication values, content, summaries and original per-source order.
Normalized hashes cover the full normalized contract. Summary and failed-feed identity
comparisons are separate from record counts.

Historical accepted **Windows** aggregate hashes, identical in every configuration
and repetition within that campaign:

- Raw: `6675988eb827d1cafe0253b3541b5fb93ec7aad65c310c7bcba8083d6009bbfa`.
- Normalized: `5de761ddd9b0da3606a527906f2097bb995b9e4a7afe7da05ab9fadb69383d92`.

Per-source Windows reference manifests and per-run hashes are in the curated evidence.
Independent Ubuntu equivalence is supplied as true, but its per-run raw hashes have
not been imported or directly inspected here.
Ephemeral fixture ports are fixed within one campaign; different campaigns can have
different URL hashes. Live document counts varied and cannot be declared equivalent
from counts alone. Existing same-day replay/deduplication integration tests pass in
both execution modes.

## 12. Reliability and source health

CO-SRC-001 is `this_week_in_startups_video`,
`http://feeds.feedburner.com/twistvid`, with
`InvalidFeedResponse('Response is not a valid empty RSS or Atom feed')`.
The operator observed failure in 4/4 worker configurations, taking
0.138/0.142/0.107/0.199 seconds for 1/2/4/8 workers. Coverage was 97.5% in every run.
It failed sequentially too; no evidence attributes this failure to concurrency.
The repeated live summary reports 97.5% success but does not supply per-run failure
identities. The raw live export is available for the audit. Whether the same
source failed in all twelve runs remains unverified. CO-SRC-001 stays open.
Validation must continue
rejecting invalid feeds. The registry was not disabled or replaced.
Inspect provider responses/redirects and evaluate an official feed as a separate
remediation; no replacement has been identified and verified here.

Controlled failures were intentional and affected only their associated feeds.
Total-outage tests still stop normalization/publication and preserve prior outputs;
partial coverage reporting and valid-empty classification remain correct.

## 13. Regression, security and packaging results

### Historical local implementation validation

- Final full suite with the final distribution wheel: **214 passed, zero skipped,
  30.58 seconds**, Python 3.11.1.
- Ten consecutive ingestion suites: **147 passes each / 1,470 successful executions**,
  zero failures; mean reported test duration 1.885 seconds.
- Source-health suite: **23 passed**. Benchmark contracts: **13 passed**.
- Frozen Ruff comparison: **31 existing diagnostics unchanged by rule and mapped
  location** across the baseline plus new files; no new diagnostics. New benchmark,
  event and test modules have no Ruff findings. Unrelated debt was not remediated.
- Recursive Bandit `ingest/`: **zero findings**, 712 lines, no disabled checks.
  Source-only benchmark Bandit: **zero findings**, 946 lines, three reviewed scoped
  annotations for the subprocess import and fixed argument-vector invocations; no shell.
  An exploratory recursive benchmark scan also traversed retained ignored build
  copies and reported 16 existing low findings from unrelated packages; those copies
  were preserved and excluded from the implementation-only scan.
- `pip check`, CLI help, formatting/import checks and commit hooks passed for code.
  The final wheel built using isolated source/build directories; packaging tests
  require events/scheduler inclusion, and isolated imports loaded them from the wheel.
  Wheel SHA-256: `f47391fcfb0007d43a17395069a7654e173c31b6add5c679b8d9078869c9e75e`.

The usual wheel-artifact skip is cleared when `CHAOS_TEST_WHEEL_DIR` is supplied.
Python 3.12 remains unavailable locally. Its independent final results are now supplied
below. The existing `datetime.utcnow()` warning remains tracked as CO-QUAL-005.

### Independent Ubuntu acceptance and fresh local closure

The operator reports **214 passed, zero failures, zero skipped, one UTC-deprecation
warning in 10.61 seconds**, a successful wheel build, passing dependency integrity,
and zero Bandit findings over 1,658 lines at `4b6948d`. The tree was clean and branch
divergence 0/0 before evidence import. These are independent supplied results, not
commands executed remotely by Codex.

Fresh local closure on unchanged Python 3.11.1 implementation code passed **214 tests
with the new wheel in 30.38 seconds**, plus ten consecutive **147-pass** ingestion
runs (1,470 passes, zero failures). Local dependency integrity and Bandit passed:
zero findings over the same **1,658 source lines**, retaining the three reviewed
subprocess annotations. Ignored build/evidence/validator artifacts are excluded from
the recursive benchmark scan. The fresh wheel SHA-256 is
`a8f2543e95c6bd095899188b30b830b1f6debc8f4935fe7410abdb00c9b9fec3`.

### Equivalent-scope Ruff provenance

| Scope/platform | Pre-project `e52820d` | Final implementation | Explanation |
| --- | ---: | ---: | --- |
| Original narrow Unix scope: collector and `test_ingest.py` | 23 | 22 | Broad-exception BLE001 removed by the scoped exception-handling change. |
| Expanded Unix scope requested for closure | 33 | 32 | Adds ten inherited normalizer findings; introduces no new findings. |
| Same expanded scope executed on Windows, Ruff 0.17.7 | 30 | 29 | Unix-only EXE001 is not enforced on Windows. All 29 current diagnostics match pre-project rule/lineage after line mapping. |

Final Unix rules are UP006 14, UP035 6, RUF059 4, EXE001 3, UP045 3 and UP017 2.
The added normalizer scope contributes UP006 5, UP035 2, UP045 2 and EXE001 1.
The only three shebang-bearing files in scope are `ingest/rss_collector.py`,
`ingest/normalize.py` and `tests/test_ingest.py`; all retained identical shebangs and
Git mode `100644` from `e52820d`. This verifies inherited Unix EXE001 conditions by
source/mode inspection, not by pretending Windows emitted Unix diagnostics.
The normalizer blob itself is unchanged. All newly introduced Python files are clean.
Thus **23 + 10 − 1 = 32**; no quality remediation is needed. See the complete
[rule/location and Git-mode audit](evidence/static-analysis-provenance.json).
The previous local total 31 included two pipeline-health findings outside this
closure command's scope. Unrelated typing, permissions, UTC and unused-variable debt
is preserved and separately tracked as CO-QUAL-001/005.

## 14. Known limitations

Hostname throttling cannot coordinate redirects, shared publisher infrastructure,
multiple domains or separate processes. Timed-out client requests may continue
server-side. Bounded reordering can reduce parallelism and does not cap individual
production response size. Malformed concurrent hostnames fail configuration before
submission. Live content, caching, background load, hardware and small samples limit
comparability; no tail-percentile or universal throughput claim is made. Local
controlled and VM live samples are distinct populations.

CO-SRC-001, CO-OBS-001 aggregate analysis completion wording, CO-QUAL-001 Ruff debt
and CO-QUAL-005 UTC deprecation remain open. Historical benchmark data and preserved
development stashes/backups are untouched. Main remains at `e52820d`.

## 15. Recommended worker configuration

| Workers | Recommendation supported by current evidence |
| ---: | --- |
| 1 | Unchanged application default; sequential fallback and troubleshooting. |
| 2 | Conservative concurrency; repeated live median reduction 46.647%. |
| 4 | Supported intermediate configuration; repeated live median reduction 48.457%. The prior four-worker recommendation was provisional Windows-only guidance. |
| 8 | **Preferred operational configuration**: controlled/live medians 1.231/24.915 seconds; live reduction 53.591%, speedup 2.155×, sample SD 0.669 seconds; observed peak live RSS 476.5 MiB. |
| 16 | Supported optional experiment; not measured or enabled in these campaigns. |

Eight is the fastest measured configuration in both modes and has the lowest observed
live runtime sample SD, controlled equivalence, zero controlled host/capacity
violations, RSS below target and consistent live success. With only three live runs,
this is a measured operational recommendation rather than a universal optimum.
Sixteen was not benchmarked. Default remains one; deployment and merge need approval.

Exact collector invocation after operational approval:

```bash
python -m ingest.rss_collector --sources ingest/sources.yaml --workers 8 --sleep 0.5
```

Use those arguments in the operator-managed collector service/job command. For a
separately managed complete deployment registry (not this repository's validated
registry), the equivalent fragment is:

```yaml
defaults:
  workers: 8
```

Select that complete registry explicitly, for example
`python -m ingest.rss_collector --sources /etc/chaos-observatory/sources.yaml --sleep 0.5`.
Feed definitions must be retained in the deployment copy. The unchanged repository
registry and application still default to one. `run_pipeline.py` has no `--workers`
flag and fixes its registry path; changing full-pipeline configuration wiring is a
separate approved deployment task (CO-004), not an implemented closure feature.

## 16. Independent Ubuntu reproduction

The independent campaign is already reported complete; do not rerun public feeds
merely to close this work. Use the existing raw exports for the remaining audit.
The following historical reproduction recipe is retained for a future separately
authorized campaign. Run from the feature-branch checkout with its validated `.venv` and publisher
permission to execute the live portion. The original VM evidence directory must
remain untouched. The timestamp creates new campaign paths; HTTP restrictions stop
the live campaign rather than trigger a retry. The 60-second inter-run delay is not
a blanket publisher-policy guarantee.

```bash
set -euo pipefail
source .venv/bin/activate
git switch feature/co-perf-001-concurrent-ingestion
git pull --ff-only origin feature/co-perf-001-concurrent-ingestion
python --version
test "$(sha256sum ingest/sources.yaml | cut -d ' ' -f 1)" = \
  be3672510d4defbd5b0fb314adef1d04a0dca726ce2308736ba4e2d3fc7f96fc
WHEEL_DIR=$(mktemp -d)
python -m pip wheel --no-deps . --wheel-dir "$WHEEL_DIR"
CHAOS_TEST_WHEEL_DIR="$WHEEL_DIR" python -m pytest -q
OUT="$HOME/chaos-benchmarks/co-perf-001/$(date -u +%Y%m%dT%H%M%SZ)"
python -m benchmarks.run_ingestion_benchmark --mode controlled \
  --workers 1 2 4 8 --repetitions 5 --warmups 1 --seed 20261211 \
  --sleep 0.02 --output "$OUT/controlled"
python -m benchmarks.run_ingestion_benchmark --mode live --allow-live \
  --sources ingest/sources.yaml --workers 1 2 4 8 --repetitions 3 --warmups 0 \
  --seed 20261211 --sleep 0.5 --inter-run-cooldown 60 --output "$OUT/live"
python -m benchmarks.analyze_ingestion_benchmark "$OUT/live"
```

## 17. Final acceptance status

| Gate | Status |
| --- | --- |
| Logging defect reproduced/fixed | Closed: zero invalid structured records in independent controlled and repeated live summaries; local subprocess reproduction/fix verified |
| Harness tested; source snapshot and operational-data isolation | Passed locally |
| Controlled document loss / ordering discrepancies | Zero observed across all 24 accepted runs |
| Same-host overlap / cooldown / worker-capacity / outstanding-work violations | Zero observed in accepted campaign and controlled regressions |
| Local median improvement ≥20% | Passed historically: eight workers, 49.064% |
| Reference-VM repeated median improvement ≥20% | Passed on supplied evidence: eight workers, 53.591% live and 51.698% controlled |
| Reference-VM repeated peak collector RSS <750 MiB | Passed on supplied evidence: eight-worker maximum 476.5 MiB |
| Unexplained live reliability degradation | No reported feed-success-rate degradation: 97.5% across configurations; repeated failure identities remain unaudited |
| Regression, dependencies, app/security, packaging | Passed locally and in supplied independent Ubuntu/Python 3.12.16 evidence |
| Static analysis provenance | No new findings; expanded baseline 33 → final 32 on Unix, with all inherited conditions verified |
| Final independent Python 3.12 and repeated live campaign | Supplied results incorporated: 32 measured runs plus four controlled warm-ups; 214 regression passes |
| Raw campaign exports / schema / twelve-run failure identities | Exports available. Full campaign-schema validation and the failure-identity audit remain pending. Typed summaries validated under the permitted fallback. |
| Documentation and source-health finding | Recorded; unhealthy source remains open |
| Deployment/default/merge approval | At engineering closure: pending, no merge or default change. Subsequently: CO-PERF-001 merged via `fe5ba4b`; default remains 1 and production deployment still requires approval. |

**CO-PERF-001 engineering validation is complete on the supplied measured evidence
and fresh local checks.** At closure the branch was ready for integration review;
the subsequent CO-PERF-001 merge did not approve deployment. Raw campaign-schema validation and twelve-run failure
identity review remain explicit follow-ups; CO-SRC-001 stays open. No default-worker
change or production approval is implied.
