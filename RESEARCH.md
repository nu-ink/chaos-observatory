# Research

Experimental methods are for monitoring and human review, not prediction. The items below are hypotheses, not measured improvements. Keep this layer separate from production reporting until it clears explicit validation gates.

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
