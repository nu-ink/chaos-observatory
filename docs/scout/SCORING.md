# Scout v1 scoring and research interpretation

Scoring version `scout-1`; configuration version 1. Values describe technical
suitability and an explicit coverage objective, never credibility or political
neutrality. Unknown evidence is represented by null with state `unknown`.

## Components

Each measured component is in [0,1]. Weights are finite, nonnegative and total 100.

| Component | Weight | Definition |
| --- | ---: | --- |
| Retrieval reliability | 20 | Successful UTC observation dates / observed UTC dates, using live observations. A date fails if any check failed. |
| Metadata completeness | 15 | Fraction present among observed feed title, description, publisher name and language. Missing fields are observed absences, not inferred values. |
| Content cleanliness | 15 | Mean over sampled entries of `available / (1 + markup + entity + URL)`, with each contamination indicator binary and available 1 for nonempty broadly stripped text. Empty feed is unknown. |
| Content uniqueness | 15 | Unique sampled identity count / sampled entries, multiplied by `1 - overlapping content fingerprints / own content fingerprints`. Unknown if necessary evidence is absent. |
| Geographic contribution | 10 | `max(0, target - active_count) / target` for a provenance-backed candidate region and explicit positive region objective. Unknown without both. |
| Topical contribution | 10 | The same deficit fraction for category. |
| Stable document identity | 10 | Fraction of sampled entries with GUID/Atom ID, canonical article URL or audio enclosure ID; content-only fallback is excluded. |
| Publication consistency | 5 | `1 / (1 + CV)` of positive chronological intervals between unique sampled publication timestamps, requiring at least two intervals; CV is population SD / mean. Unknown with insufficient intervals. |

Content cleanliness is a broad contamination proxy, not the future CO-DATA-002
normalization contract or an estimate of readable-text accuracy. Publication age
produces a separate stale-content advisory. An infrequent publisher is not called
unreliable merely for having no recent entries. Valid empty feeds remain valid but
lack the entry-level evidence required for a normal recommendation.

Exact canonical URLs preserve query parameters, including edition/document IDs.
Only scheme/host normalization, default ports and fragments are normalized; HTTP
and HTTPS are not declared equivalent without observed redirect evidence. Full-content
fingerprints use SHA-256 over bounded NFC/casefolded title plus broadly stripped body.
Equality is exact over that configured representation (20,000 characters by default),
not proof that complete original articles are identical; common long prefixes can
overstate suspected overlap and require human review.
No fingerprint is made from a title alone. Content-only IDs are labeled fallbacks;
fingerprint agreement indicates possible overlap/syndication, not proven editorial
dependence. Semantic/near-duplicate matching is not implemented.

## Completeness and gates

Let w_i be a weight, x_i a measured component, and K the known components.
Evidence completeness is `sum(w_i for i in K) / 100`. At the default minimum 0.90,
less evidence produces UNSCORED. Overall score, when eligible, is
`Q = sum(w_i * x_i for i in K)`. Unknown weights are not renormalized upward.

The technical subscore uses the same known weighted numerator over the full
technical weight (80 by default), times 100, and reports technical completeness.
The diversity subscore uses geographic/topical weights (20 by default), times 100;
it is unknown if either needed component is unknown. Components retain value,
weight and measured/unknown state in every evaluation.

Before Q can support a recommendation, the feed must be valid, not an exact
production/observed-redirect duplicate, have no unresolved overlap at the configured
0.90 threshold, pass normal probation and have current live evidence. Same-domain
relationships alone are advisory. A provenance-backed human `duplicate_review`
classification can resolve suspected content overlap as `distinct_feed`, but cannot
override exact URL equivalence. See [governance](../../SOURCE_GOVERNANCE.md).

Probation requires actual observations spanning 14 days, ten independent observations
at least 24 hours apart, ten UTC dates, daily success >=0.95, stable identity coverage
>=0.95 and timestamp coverage >=0.90. Latest live retrieval evidence must be within
48 hours. The observation span is last observed time minus first observed time;
waiting after a burst of same-day checks does not count. Future-dated and offline
evidence cannot satisfy these gates. Non-live evidence cannot be approved by exception.

| Eligible Q | Recommendation |
| --- | --- |
| 90–100 | EXCELLENT |
| 80–<90 | RECOMMENDED |
| 70–<80 | EXTENDED_PROBATION |
| 50–<70 | MANUAL_INVESTIGATION |
| <50 | NOT_RECOMMENDED |
| Incomplete mandatory evidence or probation | UNSCORED; component measurements and reason codes remain visible |

High scores cannot override safety, validity, duplication or probation. Only an
explicit human review can produce APPROVED. Documented human exceptions are visible
decisions for unusual sources, not fabricated successful observations or full scores.

## Diversity and concentration

Registry composition reports known publisher, ownership, domain, region, country,
language, category and subcategory values with missing-source counts. Publisher names
and ownership are not guessed from domains. Domain counts represent memberships per
source; they do not prove independent publishers. Coverage gaps are positive target
deficits, not estimates of worldwide representation.

For positive known weights n_j, total N and p_j = n_j/N:

- HHI = sum(p_j^2), in fractional units (not the 0–10,000 convention).
- Effective number of sources = 1/HHI.
- Shannon entropy = -sum(p_j * ln(p_j)), in nats.

An empty known population yields null, not zero diversity. Unknown classifications
are excluded from these formulas and explicitly counted as missing; concentration
on known values can be biased. It must not be read as concentration of the entire
information environment.

Document/token/repeated-document volume concentration is computed only from an
explicit supplied measurement file, with provenance and timezone-aware observation
time. Source counts never stand in for document/token counts. Example input:

```json
{"provenance":"reviewed synthetic example", "observed_at_utc":"2026-12-01T00:00:00+00:00",
 "measurements":{"documents":{"source-a":10,"source-b":30},
                 "tokens":{"source-a":200,"source-b":1000}}}
```

Reproducibility requires the code/config/scoring versions, source-registry snapshot,
seed approvals and provenance, observation timestamps, origin labels, sample/byte
limits, all failures, review exceptions and complete component evidence. Real-world
discovery, classification validity and fourteen-day probation remain pending until
observed; synthetic tests do not establish these research claims.
