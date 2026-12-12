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
single observations. Repeated live trials after the logging fix are **pending**.

Historical development-tool timings in the README concern changed Bandit scope,
not RSS throughput. Do not use them as an ingestion baseline. Local synthetic and VM
live results differ in hardware, inputs, feed count, network and failure mix and must
not be pooled. Other threats include content churn, caches, TLS/DNS, background load,
clock resolution, provider policy and small samples. No reliable tail-latency claim
is made. CPU/memory methods and unsupported swap counters are explicitly identified.

Four workers is a provisional deployment-trial candidate, with 2 as a conservative
option and 8 a higher-throughput candidate. The default stays 1. Repeated reference-VM
measurements and publisher review must precede a deployment/default decision. Future
work may investigate streaming response-size limits, timing distribution by publisher,
historical source-health tracking and cross-process throttling, each with separate
authorization and evidence. See the [report](docs/performance/CO-PERF-001.md).
