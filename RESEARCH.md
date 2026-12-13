# Research

Experimental ML methods are for monitoring and human review, not prediction. The ML items below are hypotheses, not measured improvements. Keep this layer separate from production reporting until it clears explicit validation gates. The ingestion performance measurements in the later section concern systems behavior, not analytical accuracy.

| Experiment | Current implementation | Hypothesis and baseline |
| --- | --- | --- |
| Change-point detection | [ML detector](ml/ml_change_detection.py) applies offline PELT via ruptures to binned source or topic counts. | Compare against a rolling-count threshold and deterministic frequency drift. Measure precision at a fixed alert budget, false alarms and delay on labeled changes. |
| Semantic article linking | [Embedding helpers](ml/ml_embeddings.py), [vector store](ml/vector_store.py) and [semantic linker](ml/ml_semantic_linker.py) use embeddings and FAISS-based retrieval. | Compare with exact canonical-URL/title matching and lexical similarity. Measure precision and recall on labeled same-event versus different-event pairs, including hard negatives. |
| Topic convergence | [ML topic convergence](ml/ml_topic_convergence.py) reads SQLite documents, embeds text and clusters with HDBSCAN. | Compare cluster relevance and cross-source diversity with deterministic topic convergence. Track cluster noise, publisher concentration and reviewer agreement. |
| Tone monitoring | [ML-ready tone script](ml/ml_sentiment_shift.py) currently scores domain terms and detects shifts in grouped scores. | Compare with deterministic sentiment shift and a simple rolling lexicon baseline. Measure alert precision and consistency across sources; tone is not evidence of intent. |

## Evaluation protocol

- Freeze the dataset, source list, date windows, model version, thresholds and seed where applicable. Use chronological holdouts and keep duplicate or syndicated stories together to avoid leakage.
- Compare on the same input and alert budget. Record exclusions, data volume, latency and resource cost along with accuracy metrics. Evaluate source-outage artifacts separately from real shifts.
- Document the claim, metric, baseline, result and limitation for every run. A dry run, successful import or synthetic test proves code behavior only, not real-world accuracy.
- Require held-out evidence and human review before promoting any experiment to the main pipeline. See [Roadmap](ROADMAP.md).

## Analytical corpus integrity (CO-DATA-002)

The operator reports an independent Ubuntu audit of 6,841 documents: 3,744 with
potential contamination, including 3,499 with HTML tags, 1,993 with entities, 2,718
with embedded URLs, 2,628 with attributes, 763 with tracking parameters, 800 with
privacy boilerplate and 853 with empty bodies. Categories overlap. These are supplied
audit observations, not independently reproduced results or counts of repaired rows.

The prior normalizer copied content into analytical body text; the reporter and
four deterministic analyzers consume title/body fields. Version-2 normalization
changes corpus preparation, without changing formulas, tokenizers or models. In a
controlled podcast example, each of `href`, `noreferrer`, `noopener` and `nbsp`
occurred once before cleaning and zero times after, while `podcast` and `guest`
remained once. Full pipeline fixtures verify this behavior with both ingestion modes.
This demonstrates artifact removal, not a validated improvement in analytical accuracy.

Future comparisons must use the same raw snapshot, exact identity/deduplication
rules, date windows and normalization version for current and baseline partitions.
Audit meaningful-text loss, multilingual retention, footer false positives and
missing versus cleaned-empty bodies by source. Keep reconstruction and cross-day
deduplication separate. Existing operational outputs and archived CO-PERF-001 hashes
retain their historical meaning; the new corpus version must not replace that evidence.
Synthetic normalization overhead and an isolated replay procedure are recorded in
[Testing](TESTING.md#analytical-text-regressions-co-data-002). The supplied 6,841-document
corpus has not been reprocessed for this change; real-world improvement percentages,
production throughput and accuracy remain unvalidated.

## Ingestion performance study (CO-PERF-001)

The sequential collector combines HTTP wait time, parsing and intentional per-feed
delay. The operator's initial VM baseline used 15.84 seconds of process CPU against
65.26 seconds of wall time, consistent with substantial waiting rather than a purely
CPU-bound workload. That observation does not establish that every future workload
will be I/O-bound. Standard-library threads preserve Requests/feedparser integration
and avoid a new dependency. Multiprocessing would add serialization and process
memory costs; an async design would require a different HTTP execution model. Neither
alternative was benchmarked, so no comparative performance claim is made.

The implemented scheduler admits eligible configured hosts, limits outstanding work,
and buffers results by original index. Per-host exclusion/cooldown prevents a global
pool from concentrating simultaneous jobs on one hostname. The ordered main-thread
write path preserves source records and collection-health semantics. Redirect targets
and publisher domains sharing infrastructure remain outside hostname-level control.

### Method and evidence

The [harness](benchmarks/README.md) freezes inputs and settings, isolates every run,
records environment/code/source fingerprints, rotates configurations using a recorded
seed, excludes warm-ups from statistics, and retains failures. Controlled trials use
real local HTTP with RSS/Atom, queued/slow hosts, empty/invalid feeds, HTTP errors,
timeouts and bounded large responses. Complete raw and normalized record hashes
exclude ingestion timestamps but preserve within-source order and content.

At `3d06b06`, five measured Windows/Python 3.11.1 trials per worker configuration
produced the following results. All 24 runs including warm-ups returned the same
75-document partial collection with the four intended failures and identical ordered
hashes; no malformed structured records, same-host overlaps, cooldown violations,
worker-limit violations or unexpected summary discrepancies were observed.

| Workers | Median wall s | Sample SD s | Reduction vs 1 | Speedup | Median process CPU s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.732 | 0.021 | 0.0% | 1.000× | 0.359 |
| 2 | 1.914 | 0.014 | 29.9% | 1.427× | 0.359 |
| 4 | 1.566 | 0.007 | 42.7% | 1.745× | 0.344 |
| 8 | 1.391 | 0.011 | 49.1% | 1.963× | 0.344 |

These are measurements of one synthetic workload, not theoretical scalability or
production predictions. One deliberate one-second timeout imposes a substantial
runtime floor. More workers therefore have diminishing benefit: 4→8 improved local
median wall time by about 11.1%, while 2→4 improved it by about 18.2%.

The first Windows campaign at `e2c5ee4` failed its audit with five apparent short
sequential cooldowns. Its observation clock used 15.625 ms `GetTickCount64` ticks.
The original evidence remains unchanged. `3d06b06` uses monotonic high-resolution
`perf_counter` for scheduling and HTTP observations (100 ns reported local resolution),
and excludes abandoned timeout handlers when indicating client parallelism. The fresh
campaign—not a repair of the old logs—passed all integrity gates.

### Live observations and validity limits

The operator supplied one Ubuntu/VMware measurement at `3b43bad` for each of 1/2/4/8
workers: 65.26/30.13/28.63/24.83 seconds, with 39/40 successful feeds in each run.
The 8-worker comparison is 2.63× faster with about 39.4 MiB more peak memory than
sequential execution. Counts varied from 1097 to 1099 documents and merged logs were
malformed; the unhealthy video feed also failed sequentially. These are preliminary
single observations. The final repeated Ubuntu results are now supplied separately
below; the initial observations are retained as history, not pooled into that study.

Historical development-tool timings in the README concern changed Bandit scope,
not RSS throughput. Do not use them as an ingestion baseline. Local synthetic and VM
live results differ in hardware, inputs, feed count, network and failure mix and must
not be pooled. Other threats include content churn, caches, TLS/DNS, background load,
clock resolution, provider policy and small samples. No reliable tail-latency claim
is made. CPU/memory methods and unsupported swap counters are explicitly identified.

### Independent Ubuntu engineering acceptance

The operator supplied measured summaries for `4b6948d`, Ubuntu VMware/Python 3.12.16,
2 vCPUs and approximately 15 GiB RAM. Seed 20261211; 20 controlled measured trials
(five per configuration), four controlled warm-ups, and 12 live measured trials
(three per configuration). No new external campaign was run during closure.

| Workers | Controlled median s | Live median s | Live sample SD s | Live reduction | Live speedup | Peak live RSS KiB range |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.549 | 53.685 | 2.318 | 0% | 1.000× | 443140–443352 |
| 2 | 1.759 | 28.643 | 1.456 | 46.647% | 1.874× | 458476–462228 |
| 4 | 1.384 | 27.671 | 2.863 | 48.457% | 1.940× | 470108–497912 |
| 8 | 1.231 | 24.915 | 0.669 | 53.591% | 2.155× | 480644–487964 |

Controlled equivalence is reported true, with zero controlled host/cooldown, capacity,
buffer, summary and log violations. Its 75% success rate deliberately exercises
failure scenarios; it is not a production reliability decline. Live success is 97.5%
in every configuration. Live malformed records, summary/capacity/buffer violations
are reported zero, with no early stop. Live overlap/cooldown were unmeasured and
controlled-equivalence is inapplicable. Those metrics remain null. The raw exports
are available for a per-run failure-identity audit. Equal aggregate success rates
cannot establish which source failed in each run.

Eight workers is the **preferred measured operational configuration**, superseding
the earlier Windows-only four-worker trial guidance. It has the fastest medians in
both modes, the lowest observed live SD, equal observed live success, controlled
integrity and an eight-worker RSS maximum of 476.5 MiB below the 750 MiB target.
Median live CPU is 16.320 seconds versus 15.740 sequentially; this is primarily a
wall-time benefit, not a demonstrated CPU algorithm improvement. Three live samples
cannot establish tail latency or universal optimality, and 16 workers was not tested.
Windows, initial single-run Ubuntu and final repeated Ubuntu measurements remain
separate populations. Values preserve the supplied summary precision.

The [typed evidence](docs/performance/evidence/ubuntu-acceptance-summary.json) passes
its summary-specific Draft 2020-12 schema. Full raw campaign-schema validation
and the audit of failure identities across the twelve live runs remain pending.
Engineering validation used the permitted summary fallback. Production deployment
and integration require separate approval.
Default remains one. Publisher review is still required for operational changes. Future
work may investigate streaming response-size limits, timing distribution by publisher,
historical source-health tracking and cross-process throttling, each with separate
authorization and evidence. See the [report](docs/performance/CO-PERF-001.md).
