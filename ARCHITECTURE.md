# Architecture

Chaos Observatory watches and summarizes public signals. It does not predict events. This document describes the current design and the configuration boundaries audited for CO-004. Follow-up design work is tracked in the [roadmap](ROADMAP.md).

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
- External feed contents are untrusted data. Keep deterministic tests isolated from live feeds and use temporary storage. A fetch failure must not be interpreted as proof that a real-world signal went silent.

## Analytical text normalization (CO-DATA-002)

The raw collector remains unchanged. `normalize_row()` selects the first nonempty
string from the body-field precedence (`body_text`, `text`, `content`, nested item
content, collector-preserved raw Atom content, summary). Known feedparser content
lists contribute string `value` segments of type text/plain, text/html or
application/xhtml+xml, joined in order; unsupported segments are skipped.
Unexpected objects are skipped rather than converted
to Python representations. `summary` retains its existing original value and
precedence. `ingest/text_cleaning.py` uses only the standard library and performs
no network access.

HTMLParser extracts text with spaces at inline boundaries and single newlines at
paragraph, list and other block boundaries. Script, style, template and comment
contents are excluded, including unclosed hidden sections/comments. Recognized
HTML and paired custom tags lose their attributes; anchor display text survives.
CDATA wrappers are unpacked. Unknown marked declarations are retained as literal
text without allowing HTMLParser's malformed-declaration assertion to abort the row.
Unknown unpaired angle-bracket text and ambiguous attribute-free comparisons are
retained conservatively. NFC preserves accents and multilingual characters; repeated
horizontal whitespace, blank lines and spacing before closing punctuation collapse.

At most two `html.unescape` passes support ordinary and double-encoded feeds;
the parser does not perform a third implicit decode. Escaped recognizable HTML is
treated as markup, even in literal code examples. Deeper encodings may remain
encoded and are outside the idempotence guarantee. Plain/HTML/escaped fixtures
within the supported contract produce stable cleaned text on repeated cleaning.
Ambiguous mathematical expressions using HTML-tag-shaped angle brackets cannot
always be distinguished from actual markup. This is not a browser HTML sanitizer.

HTTP(S) URLs, including tracking parameters, are removed from analytical title/body
text, preserving surrounding punctuation and anchor labels. URL detection is lexical:
it does not fetch links, resolve redirects or implement a general URI grammar.
Document URL, feed URL, timestamps, source identifiers/labels, region and category
are unchanged. Titles use the same extraction but disable footer removal. A changed
title retains `original_title`; unchanged titles do not duplicate that field.

Exactly two body-footer removal rules apply to complete lines:

1. Two or more distinct labels from Privacy Policy, Terms of Service, Cookie Policy
   and California Privacy Notice, separated by `|` or `·`, each also encountered as
   an actual HTML anchor in the fragment.
2. `See Privacy Policy at URL and California Privacy Notice at URL.` with exactly
   two visible HTTP(S) URLs; label matching is case-insensitive and the final period
   is optional.

These rules retain isolated privacy headings/links and ordinary discussion of
privacy, subscriptions or advertising. Layouts outside these forms remain; there is
no publisher-wide boilerplate classifier or keyword blacklist.

Every normalized row adds `normalization_version: 2` and `normalization_quality`:

| Indicator | Meaning |
| --- | --- |
| `original_body_missing` | No usable string body was selected, or the selected string contained only whitespace |
| `html_encountered` | Recognized markup/comments or a marked declaration was encountered after bounded entity decoding |
| `embedded_url_encountered` | A lexical HTTP(S) URL occurred in decoded input, including attributes/hidden content |
| `boilerplate_removed` | At least one complete line matched a documented footer rule |
| `empty_body_after_cleaning` | Extracted body is empty, including originally missing bodies |

Missing bodies retain the previous `None` body/text contract. A selected whitespace
or nonempty contaminated body can clean to `""`; the flags distinguish missing from
cleaned-empty content. `text` remains identical to `body_text`. No extra copy of a
large original body is added. Metadata has no generated timestamp. Legacy rows
without a version remain unversioned; downstream loaders continue accepting them.
Do not mix versions when attributing frequency changes to real-world behavior.

JSONL processing remains row-at-a-time, with the existing per-file exact source/URL
identity set for deduplication. First-row precedence and document order are unchanged;
cleaned-empty and title-only documents are retained. Same raw input produces identical
output bytes. Historical reconstruction, corpus-wide validation, cross-day identity
and deployment replacement remain separate work; see [Testing](TESTING.md#historical-corpus-replay).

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

## Configuration and storage ownership (CO-004)

| Entry point | What actually controls it |
| --- | --- |
| `python run_pipeline.py` | Uses repository-relative `ingest/sources.yaml`, `data/raw`, `data/normalized` and `reports`. Passes the run's UTC date to analysis and reporting; the report gets explicit 7-day current and baseline windows. Each analyzer uses its own parser defaults for options not supplied by the runner. |
| Standalone collector | CLI chooses the registry and output directory. For workers and maximum items, explicit flags override registry defaults, then collector defaults apply if neither is set. Timeout and user agent come from registry defaults with code fallbacks; `--sleep` has its own 0.5-second parser default. Neither the runner nor the unit forwards worker or sleep flags. |
| Checked-in systemd oneshot template | Its inline shell selects the same paths and 7-day report windows, but calls collector, per-file normalization, standalone reporter and retention separately. It does not invoke the runner or its four analyzer CLIs. Retention is a dry run (7-day hold, 30-day keep; no `--apply`). The template is not a scheduler and does not establish which unit is deployed. |
| `config/chaos.yaml` | The health check reads this file under its project root and checks its configured directories. Neither runner nor service stage reads the `CHAOS_CONFIG` environment variable. Editing the template YAML does not redirect these jobs, change their report windows or install a timer. |

The checked-in unit template failed static verification under systemd 257 because
the inline `date` formats use unescaped percent signs in `ExecStart`. A scratch copy
with those percent signs doubled passed the static check; no installed service was
inspected or started. See [Testing](TESTING.md#configuration-audit-co-004).

When evaluated as shell, the inline command stops when collection exits nonzero,
but partial collection returns zero. The standalone reporter receives no collector
summary and cannot show the run-specific warning that the manual runner provides.
That is a difference between the checked-in entry points, not evidence of an
incident on any deployed host. The report computes its own summaries from JSONL
and writes `reports/<UTC day>/weekly_report.md` with the default paths.

**Storage boundary.** Neither default entry point requires a SQLite import. The
[DB wrapper](storage/db.py) defaults to `data/chaos_observatory.sqlite3` and uses
[its own schema](storage/schema.sql). The [import tool](scripts/import_normalized_to_db.py)
instead defaults to the tracked `storage/chaos.db` and creates its own document
table. The health check's connection probe against that tracked path does not
validate pipeline storage or schema compatibility. The semantic-similarity config
names a third SQLite path, `data/chaos_observatory.db`, and a separate FAISS index.
Do not assume these files have the same contents or that backing up one covers the
JSONL partitions and Markdown reports.

**Next decision.** Use one shared orchestration path for manual and scheduled runs
before expanding configuration overrides. Preserve current defaults, UTC date
handling, the partial-coverage warning, failure behavior and dry-run retention;
verify the scheduled path with offline partial- and total-outage fixtures before
changing a deployed unit. CO-004 remains open for that wiring.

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
one. The raw Ubuntu exports are available for schema validation and per-run
failure-identity review.
See the [performance report](docs/performance/CO-PERF-001.md) for acceptance provenance
and operational instructions. Deployment approval and full-pipeline configuration
wiring remain separate; no architecture or application feature is added by closure.
