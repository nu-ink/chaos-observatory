# Architecture

Chaos Observatory watches and summarizes public signals. It does not predict events. This document describes the current design; the deeper audit remains open in the [roadmap](ROADMAP.md).

## Data flow

```text
Public RSS / Atom
  -> ingest/rss_collector.py
  -> data/raw/<UTC day>/<source ID>.jsonl
  -> ingest/normalize.py
  -> data/normalized/<UTC day>/<source ID>.jsonl
     |-> deterministic analyzers and weekly Markdown reporting
     |-> optional SQLite import -> experimental ML and review outputs
```

| Component | Current responsibility |
| --- | --- |
| [Source registry](ingest/sources.yaml) and [collector](ingest/rss_collector.py) | Select enabled feeds; parse entries; write append-only raw records tagged by source, region and category. |
| [Normalizer](ingest/normalize.py) | Convert collector records into a common JSONL shape with source, link, title, dates and text fields. |
| [Deterministic analyzers](analyze/) | Compute frequency drift, topic convergence, source or topic silence, and sentiment shift over time windows. |
| [Weekly reporter](report/weekly_report.py) | Read normalized partitions and produce Markdown output under the report directory. |
| [SQLite schema](storage/schema.sql), [DB helper](storage/db.py) and [import script](scripts/import_normalized_to_db.py) | Support persistence and queries or populate a separate SQLite document table for ML experiments. These paths are optional to the normal JSONL runner; verify the configured database path before using either. |
| [Experimental ML](ml/) | Embeddings, vector search, change detection, semantic linking, clustering and tone monitoring. See [Research](RESEARCH.md). |
| [Health checks](chaos_observatory/health/) and [retention](hold/retention.py) | Check deployment assumptions and dry-run retention policies. They are separate operational entry points. |

## Runtime boundaries

- [The main runner](run_pipeline.py) calls ingest, normalization, all four analyzers and reporting in order. It passes the collector’s in-memory summary to the weekly reporter so a partial outage is disclosed for that UTC run date. It treats analyzer exit 2 as incomplete; ingest, normalization and reporting errors fail the cycle. It does not automatically import to SQLite or run ML.
- [The systemd file](systemd/chaos-observatory.service.ini) is a separate oneshot template with inline commands, not a timer or a wrapper around `run_pipeline.py`. Verify which entry point is in use before changing deployment behavior.
- Runtime paths and selected limits also appear in [configuration](config/chaos.yaml); the runner supplies explicit arguments for some of those settings. See [Known Issues](KNOWN_ISSUES.md).
- External feed contents are untrusted data. Keep deterministic tests isolated from live feeds and use temporary storage. A fetch failure must not be interpreted as proof that a real-world signal went silent.

## Aggregate analysis status (CO-OBS-001)

`run_analysis()` returns a standard-library `AnalysisSummary` for nonfatal outcomes:
the configured analyzer count, completed/skipped/failed names, derived status and
elapsed seconds measured with `perf_counter()`. The four analyzers retain their
order and arguments. Exit 0 records completion; exit 2 preserves the per-step
warning and continues. Other nonzero exits log the failed summary and raise the
existing `RuntimeError`. Unexpected analyzer exceptions are recorded, logged and
re-raised unchanged. Later analyzers are not attempted after a fatal failure and
are not counted as skipped.

| Analysis status | Meaning | Aggregate log level | Report / pipeline exit |
| --- | --- | --- | --- |
| SUCCESS | All four analyzers completed | INFO | Generate / 0 |
| PARTIAL | At least one completed and at least one skipped | WARNING | Generate / 0 |
| SKIPPED | All four skipped | WARNING | Generate / 0 |
| FAILED | A fatal analyzer exit or exception occurred | ERROR / exception | Suppress / 1 |

Analysis and final pipeline completion logs include status, configured and outcome
counts, analyzer names and analysis duration; pipeline completion also includes total
duration. The final completion log is emitted only after reporting succeeds. A report
failure still exits 1, including after partial analysis. These statuses describe
analyzer execution, not collection coverage or analytical validity; collection
metadata, source-health reporting and report arguments retain their existing behavior.

## Host-aware ingestion (CO-PERF-001)

Worker counts resolve from CLI `--workers`, then YAML `defaults.workers`, then
application default **1**. Only actual integers from 1 through 16 are accepted;
YAML booleans, strings, floats and null are invalid. The registry default remains 1.
Indexed `FeedJob` objects reference the original source/feed configurations without
copying them. `FetchResult` contains that job, a parsed response or anticipated
retrieval error, retrieval duration and scheduling delay. `CollectionSummary` is unchanged.

```mermaid
flowchart LR
    R[Unchanged YAML registry] --> C[Collector / configuration resolver]
    C --> J[Indexed FeedJob metadata]
    J --> S["workers = 1: main-thread fetch_job"]
    J --> H["workers > 1: hostname scheduler"]
    H --> P[Bounded ThreadPoolExecutor: fetch_job only]
    P --> B[Ordered FetchResult buffer]
    S --> V[Main thread: validate / normalize]
    B --> V
    V --> W[Main thread: append JSONL / counters]
    W --> E[Main thread: complete flushed JSONL events]
    W --> U[CollectionSummary]
    U --> O[Orchestrator: publication gate / partial coverage]
```

The one-worker path still retrieves, processes, persists and sleeps after each feed.
The concurrent path uses [scheduler.py](ingest/scheduler.py): normalize case, IDNA,
trailing DNS dots and IP literals; group configured hostnames independently of ports
or HTTP/HTTPS scheme. Invalid hostname metadata raises a sanitized job-index error
before pool submission rather than silently omitting a feed.

```mermaid
sequenceDiagram
    participant Main as Collector / scheduler thread
    participant Pool as Retrieval pool
    participant A as Configured host A
    participant B as Configured host B
    Main->>Pool: Submit earliest eligible job for A
    Main->>Pool: Submit eligible job for B, within capacity
    Pool->>A: Requests GET / timeout / User-Agent
    Pool->>B: Requests GET / timeout / User-Agent
    B-->>Pool: Response parsed by feedparser
    Pool-->>Main: Later-index FetchResult completes first
    Main->>Main: Buffer result; set B cooldown deadline
    A-->>Pool: Response or anticipated request failure
    Pool-->>Main: Earlier-index FetchResult
    Main->>Main: Observe completion; set A cooldown deadline
    Main->>Main: Yield contiguous results in registry order
    Main->>Main: Validate, normalize, persist, count, emit events
    Main->>Pool: Admit next eligible hostname after completion/cooldown
    Main->>Pool: Join pool on completion or exception
```

Eligibility requires an available worker, no active job for that configured hostname,
an expired high-resolution monotonic `perf_counter` cooldown, and outstanding-result
capacity. The cooldown is
`max(--sleep, 0)` after observed retrieval completion, including expected failures.
Observing completion after main-thread work can conservatively extend the delay.
Unrelated eligible hosts proceed without a global sleep. `wait(FIRST_COMPLETED)`
blocks until completion or the next eligible cooldown deadline; an otherwise idle
scheduler sleeps until its next deadline. Worker threads do not wait on hostname locks.

```mermaid
flowchart TD
    A[Build and validate indexed host queues] --> Q{Jobs remain?}
    Q -->|No| Z[Join pool / finish]
    Q -->|Yes| B{Next ordered result buffered?}
    B -->|Yes| C[Yield result to main-thread processing]
    C --> Q
    B -->|No| D{Slot, host eligibility, and buffer capacity?}
    D -->|Yes| E[Submit eligible host head / record admission time]
    E --> D
    D -->|No| F{In-flight futures?}
    F -->|Yes| G[Block on FIRST_COMPLETED or next cooldown]
    F -->|No| H[Sleep until cooldown deadline]
    G --> I[Harvest results / set host cooldown / buffer by index]
    H --> B
    I --> B
    I -->|Unexpected exception| X[Join pool and propagate]
```

At most `workers` futures are in flight, and at most `2 * workers` submitted jobs
remain unyielded, including buffered results. One slot is reserved for the next
ordered job when it is still pending. This prevents a full buffer of later results
from deadlocking an earlier cooling host. Job metadata is O(feed count); parsed-result
retention is O(workers × response size), plus the caller's current result. The bound
limits result count, not individual production response size. A slow early feed can
temporarily reduce parallelism. Hostname throttling does not cover redirect targets,
shared infrastructure, multiple publisher domains, or separate collector processes.

Requests exceptions and anticipated encoding/namespace failures remain per-feed
failures. Usable bozo entries produce warnings; valid empty feeds succeed; invalid
empty responses raise `InvalidFeedResponse`. Expected I/O failures are reported.
Unexpected retrieval or processing exceptions propagate, and closing the result
generator joins the executor. A total outage or no sources still prevents downstream
publication; partial success and valid empty feeds retain existing summary semantics.

## Structured events and performance evidence

[events.py](ingest/events.py) serializes JSON plus LF in one stream write and flushes
before the collection thread can switch stdout/stderr. Success, failure, warning,
start and summary fields are retained. URL user information, query values and
fragments are redacted in diagnostics; raw records and registry URLs are unchanged.
The merged-pipe subprocess regression reproduces the former split text/newline
`print()` defect and verifies independently parseable physical lines after the fix.
This is single-process stream integrity, not coordination with unrelated writers.

`workers_effective` means configured pool capacity, not observed simultaneous work.
`peak_in_flight` counts submitted, unharvested futures. Concurrent summaries also report
peak outstanding work and distinct configured hostnames. Retrieval duration excludes
normalization, persistence and throttling; scheduling delay includes capacity,
cooldown and consumer backpressure before submission. Total ingestion duration includes
collection processing. [Benchmark tools](benchmarks/README.md) measure subprocess wall
time/resources separately and compare complete ordered raw and normalized records.
The implementation is unchanged during engineering closure. The supplied independent
Ubuntu evidence at `4b6948d` covers 20 measured controlled runs, four controlled
warm-ups and 12 measured live runs. Controlled equivalence and hostname/capacity
audits pass; invalid structured logs are zero in both modes. Live hostname/cooldown
audits were not measured. Eight workers is the preferred operational setting based
on observed performance/resource results; the application/registry default remains
one. Raw campaign import and per-run failure identity review are still pending.
See the [performance report](docs/performance/CO-PERF-001.md) for acceptance provenance
and operational instructions. Deployment approval and full-pipeline configuration
wiring remain separate; no architecture or application feature is added by closure.
