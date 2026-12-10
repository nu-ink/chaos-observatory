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
