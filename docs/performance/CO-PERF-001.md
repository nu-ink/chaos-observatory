# CO-PERF-001 — Ingestion performance and integration report

Local work date: **December 11, 2026, America/Chicago**. Machine artifacts and commit
timestamps use UTC (December 12). Status: implementation/local validation complete;
independent final Ubuntu/Python 3.12 and repeated live validation pending. Default
workers remain **1**. This feature branch has not been merged into main.

## 1. Executive summary

Host-aware retrieval is implemented, deterministic and bounded under the recorded
tests. CO-OBS-002 was reproduced in real subprocess pipes and fixed. The reproducible
benchmark harness measures controlled or explicitly authorized live campaigns without
writing operational data. A fresh controlled campaign at `3d06b06` passed all integrity
gates with five measured repetitions per 1/2/4/8 workers. Four workers reduced local
median wall time by **42.682%**, with identical ordered records. This supports a
**provisional four-worker deployment trial**, subject to reference-VM validation,
not an automatic deployment or default change.

Evidence:
[accepted controlled campaign](evidence/windows-controlled.json),
[preserved failed clock audit](evidence/windows-initial-clock-audit.json),
[operator-supplied initial live results](evidence/ubuntu-initial-live.json),
[final local validation](evidence/validation-local.json).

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

## 9. Available live results

**Operator-supplied, one observation per configuration, code `3b43bad`.** Original
artifacts remain on the VM under `~/chaos-benchmarks/co-perf-001/20261211_210854`.
The raw directory was not accessed here. Concatenated structured records were reported
in every run; exact invalid-line counts are unavailable. Repeated post-fix live
results, variance and reliable live medians are **pending**.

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
was about 461.0 MiB. Repeated reference-VM RSS below 750 MiB remains an acceptance
gate. Windows swap activity is explicitly unavailable; Unix/GNU Time swap counters
can be unsupported and a zero count is not proof of no swap I/O.

## 11. Data integrity validation

Canonicalization removes only each row's top-level `ingested_at_utc`; it sorts source
filenames/object keys, never records. UTC partition names and external output paths
are not part of record identity. Raw hashes retain feed/entry IDs, exact article URLs,
titles, publication values, content, summaries and original per-source order.
Normalized hashes cover the full normalized contract. Summary and failed-feed identity
comparisons are separate from record counts.

Accepted campaign aggregate hashes, identical in every configuration and repetition:

- Raw: `6675988eb827d1cafe0253b3541b5fb93ec7aad65c310c7bcba8083d6009bbfa`.
- Normalized: `5de761ddd9b0da3606a527906f2097bb995b9e4a7afe7da05ab9fadb69383d92`.

Per-source reference manifests and per-run hashes are in the curated evidence.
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
Validation must continue rejecting it. The registry was not disabled or replaced.
Inspect provider responses/redirects and evaluate an official feed as a separate
remediation; no replacement has been identified and verified here.

Controlled failures were intentional and affected only their associated feeds.
Total-outage tests still stop normalization/publication and preserve prior outputs;
partial coverage reporting and valid-empty classification remain correct.

## 13. Regression, security and packaging results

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
Final Python 3.12 was unavailable locally. The existing 3.12 `datetime.utcnow()`
warning remains tracked as CO-QUAL-005, not silently fixed or claimed absent.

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
| 2 | Conservative concurrency; local median reduction 29.9%. |
| 4 | Provisional deployment-trial candidate; local median reduction 42.7%, bounded outstanding capacity 8. Repeated reference-VM acceptance still required. |
| 8 | Higher-throughput candidate; about 11.1% further local median reduction versus 4. Not demonstrated to be statistically optimal in production. |
| 16 | Supported optional experiment; not measured or enabled in these campaigns. |

Four is a balanced initial trial rather than a claim that eight is unsafe. The
single VM measurements show the largest initial gain at two workers,
while the local fixture benefits further through four. Publisher review, repeated
live medians/variance, memory, queue delays and reliability must determine deployment.
A default-worker change requires a separate decision and approval.

## 16. Independent Ubuntu reproduction

Run from the feature-branch checkout with its validated `.venv` and publisher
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
| Logging defect reproduced/fixed; every controlled JSONL event parseable | Passed locally |
| Harness tested; source snapshot and operational-data isolation | Passed locally |
| Controlled document loss / ordering discrepancies | Zero observed across all 24 accepted runs |
| Same-host overlap / cooldown / worker-capacity / outstanding-work violations | Zero observed in accepted campaign and controlled regressions |
| Selected local median improvement ≥20% | Passed: four workers, 42.682% |
| Reference-VM repeated median improvement ≥20% | Pending |
| Reference-VM repeated peak collector RSS <750 MiB | Pending; initial single observations below target |
| Unexplained live reliability degradation | Initial feed coverage unchanged at 39/40; repeated post-fix live evidence pending |
| Regression, dependencies, app/security, packaging | Passed in recorded local Python 3.11.1 scope |
| Final independent Python 3.12 and repeated live campaign | Pending; exact commands supplied |
| Documentation and source-health finding | Recorded; unhealthy source remains open |
| Deployment/default/merge approval | Pending; no merge or default change performed |

The branch is prepared for independent review and measurement. CO-PERF-001 must not
be marked fully accepted for deployment until the pending reference-VM gates and
integration decision are resolved.
