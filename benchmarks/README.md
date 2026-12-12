# Ingestion performance campaigns

These checkout-only tools measure the real collector in a fresh subprocess per run.
They are not installed in the application wheel and are never run by the pipeline.
Python 3.11 and 3.12 are supported; the local validation environment is recorded in
the [performance report](../docs/performance/CO-PERF-001.md).

## Controlled inputs

```bash
python -m benchmarks.run_ingestion_benchmark --mode controlled \
  --workers 1 2 4 8 --repetitions 5 --warmups 1 --seed 20261211 \
  --sleep 0.02 --output benchmarks/results/controlled-$(date -u +%Y%m%dT%H%M%SZ)
```

The standard workload contains 16 feeds on 10 distinct `127.0.0.x` hostnames.
Servers bind only loopback addresses. Requests bypass proxy routing for those exact
addresses. No DNS files, elevated privileges or public internet services are needed.
The `--workload smoke` variant is used by automated harness tests.

The standard fixture combines uniform independent responses, queued same-host feeds,
a slow first host, mixed latencies, RSS, Atom, a valid empty feed, malformed feeds,
HTTP 503, a deterministic 1.2-second response against a one-second timeout, a usable
bozo response, out-of-order completion, and a large feed. No response exceeds 256 KiB.
Several feeds share a source; the 25-item cap is exercised. The expected summary is
**16 attempted, 12 successful, 4 failed, 75 documents, partial**. The failures are
intentional workload cases, not a claim about publisher reliability.

Default configurations are 1, 2, 4 and 8 workers. Explicit `--workers 16` is permitted
as an experiment. Five measured repetitions and one warm-up per configuration are
the controlled defaults. Initial configuration order is determined by SHA-256 of
the recorded seed and worker count; each round rotates that order. Warm-ups are
retained but excluded from statistics. HTTP fixture draining and normalization occur
outside measured collector wall time. Resource metrics cover the collector subprocess,
not the fixture server or benchmark parent.

## Operator-initiated live campaign

The final independent campaign at `4b6948d` is now supplied as measured summaries:
20 controlled measured runs + four warm-ups and 12 live measured runs. See the
[typed evidence](../docs/performance/evidence/ubuntu-acceptance-summary.json).
Raw exports and repeated failure identities still await import; do not rerun public
requests merely to populate those files. Commands below are retained for future
operator-authorized campaigns, not an outstanding engineering benchmark requirement.

Review publisher policies before invoking this command. Sixty seconds between runs
matches the initial campaign; it does not prove compliance with every publisher's
rate limits. No repeated live campaign runs in CI.

```bash
python -m benchmarks.run_ingestion_benchmark --mode live --allow-live \
  --sources ingest/sources.yaml --workers 1 2 4 8 \
  --repetitions 3 --warmups 0 --seed 20261211 --sleep 0.5 \
  --inter-run-cooldown 60 \
  --output "$HOME/chaos-benchmarks/co-perf-001/live-$(date -u +%Y%m%dT%H%M%SZ)"
```

Live mode requires `--allow-live`, uses an unchanged byte-for-byte registry snapshot,
and checks the original checksum throughout the campaign. It records partial runs
and exact unsuccessful feed identities (source ID, sequence index and URL SHA-256).
HTTP 401, 403 and 429 errors stop the campaign without retrying. HTML challenges
served as HTTP 200 cannot be reliably identified as access restrictions by this
generic collector; operators must also review failed-feed logs. Do not run another
campaign to hide unfavorable results. Application defaults remain one worker.

## Artifacts and integrity

Each campaign must use a new directory. Existing paths and operational `data/`,
`reports/`, `logs/`, `.git/` and `.venv/` paths are rejected. Default generated
campaigns under `benchmarks/results/` are ignored by Git. Each execution gets its own
raw records, normalized records, original merged `events.jsonl`, resource metrics,
result JSON, and (controlled mode) HTTP trace. Original logs are never repaired.

`campaign.json` records environment metadata, source checksums, code hash, complete
execution order, warm-up flags, per-feed timing, outcomes and integrity checks.
[campaign.schema.json](campaign.schema.json) describes the machine-readable contract.
`summary.md` contains minimum, median, mean, maximum, sample standard deviation,
memory range, median CPU time, throughput, success rate, runtime reduction and speedup.
No small-sample percentiles are presented as tail-latency estimates.

Canonical hashes cover complete raw and normalized rows, including identifiers,
URLs, titles, publication values, content and summaries. Only top-level
`ingested_at_utc` is omitted. Source filenames are sorted, object keys are canonicalized,
and UTC partition-directory names are excluded; **records within a source are never
sorted**. Absolute output paths and execution durations are not record fields.
Controlled runs compare both ordered SHA-256 manifests and summary/failure identities,
plus independently defined expected outcomes. Different ephemeral fixture ports can
change hashes between campaigns; all configurations within one campaign share the
same snapshot and must match exactly. Live content is variable and is not declared
equivalent merely because counts match.

Controlled HTTP traces report same-host overlaps and cooldown violations with a
documented 2 ms observation tolerance, plus observed independent-host overlap.
Observation and scheduling use monotonic high-resolution `perf_counter`; the initial
Windows audit used 15.625 ms `GetTickCount64` observations and is preserved as a failed
measurement gate. Timed-out server handlers can outlive their clients and are excluded
from the observed-client-parallelism indicator, not from request counts or failure logs.
Virtual-clock and barrier regressions separately establish scheduler deadlines,
capacity, buffering, thread ownership, exception propagation and pool cleanup.
`peak_in_flight` measures submitted, unharvested futures; it is not an instantaneous
count of executing threads. Outstanding work is bounded at twice pool capacity.

Wall time includes process startup; collector ingestion time is separate. Windows
uses `GetProcessTimes` and peak working set. Supported Linux systems use GNU Time
`%U %S %M %W`, retaining its original output; `getrusage` is the fallback. RSS is KiB
on Linux and converted from bytes on macOS. Swap counters can be unsupported;
Windows records null, and a zero Unix swap count does not establish absence of swap
I/O. Unavailable values stay null with provenance. Environment metadata contains no
machine/user name or environment-variable dump. Registry credentials are rejected;
collector diagnostics redact URL credentials, query values and fragments.

Recompute a report without changing original evidence:

```bash
python -m benchmarks.analyze_ingestion_benchmark /path/to/campaign
```

Run automated contracts with `python -m pytest tests/test_benchmarks.py -q`. Inspect
the campaign stop reason and integrity fields as well as the command exit status.

## Preferred operational configuration after approval

Eight workers is preferred from the supplied repeated Ubuntu evidence: fastest
controlled/live medians, lowest observed live sample SD, controlled equivalence,
zero controlled host/capacity violations, 97.5% live success, and peak RSS below
750 MiB. The application/registry default remains one. Three live runs and no
16-worker measurements limit the recommendation's scope.

```bash
python -m ingest.rss_collector --sources ingest/sources.yaml --workers 8 --sleep 0.5
```

Use that collector argument list in an approved operator-managed service/job. A
complete external deployment registry may instead set `defaults.workers: 8` and be
selected with `--sources /etc/chaos-observatory/sources.yaml`; this assignment does
not create or modify it. `run_pipeline.py` does not accept `--workers` and fixes its
registry path, so full-pipeline deployment wiring remains a separate approval.
The validated repository registry stays unchanged for reproducible comparisons.
