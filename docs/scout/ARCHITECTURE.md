# The Scout v1.0 architecture

Engineering ID: CO-SRC-002. Branch base: `origin/main` at `12c3bc7`. The independent
CO-DATA-002 branch is excluded. No Scout component is imported by `run_pipeline.py`.

```mermaid
flowchart LR
    S[Explicit approved seeds / OPML / URL lists] --> D[Bounded discovery]
    D --> F[Opt-in public-only pinned HTTP transport]
    F --> V[XML / feed validation and sampled metadata]
    V --> R[(Dedicated Scout SQLite history)]
    P[Read-only production registry] --> E[Technical scores / coverage / duplicates]
    R --> E
    E --> B[Longitudinal probation gates]
    B --> O[Markdown / JSON / CSV proposals]
    H[Explicit human decisions] --> R
    O --> H
    H -. separately reviewed change .-> P
```

## Boundaries and modules

| Module | Responsibility |
| --- | --- |
| `config`, `defaults.json` | Versioned packaged defaults, validated YAML/CLI overlays and explicit workspace paths |
| `models` | Candidate schema, UTC timestamps, safe reason codes and deterministic identifiers |
| `discovery` | HTML link parsing, explicit feed submissions, bounded conventional paths, OPML/URL import and provenance |
| `fetcher` | Live opt-in, domain approval, public DNS validation, pinned connections, TLS, robots, budgets, cooldown and size bounds |
| `validation` | Feed structure, identity, timestamps, limited fingerprints, contamination proxies and retrieval outcomes |
| `deduplication` | Conservative URL equivalence and inverted exact-fingerprint overlap |
| `diversity`, `scoring`, `probation` | Coverage/concentration, explainable component evidence and longitudinal gates |
| `registry` | Dedicated schema, transactional histories, nonoverlap lock, lifecycle and retirement decisions |
| `engine` | One bounded campaign; main-thread SQLite writes, injected fixture transport and interruption recovery |
| `recommendations`, `reporting` | Read-only ranking and vacancy matching, deterministic redacted review artifacts |
| `cli`, `__main__` | Explicit commands and nonzero fatal-error exits |
| `operations` | Reviewed operational preflight, scheduled-run outcome mapping and verified SQLite backups; reuses the existing engine |

CO-SRC-004 adds a systemd-only two-hour UTC activation of the existing oneshot
engine. Versioned read-only releases/configuration are separate from the persistent
workspace. Operational runs retain human holds and existing qualification gates;
no recurring daemon or second registry is introduced. See
[Behemoth operations](BEHEMOTH_OPERATIONS.md), [recovery](BEHEMOTH_RECOVERY.md) and
[actual validation/deployment status](CO-SRC-004.md).

Existing feedparser, PyYAML and filelock dependencies are reused and now declared
in wheel metadata because the installed Scout needs them. The scheduler's hostname
normalizer is reused without changing ingestion. Production retrieval was not reused:
its redirect, destination and response-size contracts do not meet Scout's boundary.
Content-quality proxies do not import or copy CO-DATA-002 text cleaning.

One new direct dependency, `defusedxml>=0.7.1`, supplies audited DTD/entity/external
reference rejection for untrusted feed and OPML XML. The initial standard-library
parser plus declaration precheck triggered Bandit B314. It was replaced with
defusedxml with all three forbids enabled, rather than suppressing the finding.
Wheel metadata, requirements and the existing CI install step declare it explicitly.

## Retrieval invariants

Only explicitly approved HTTP(S) hosts are fetched, with `--allow-live`. Direct URL
and OPML submissions can be imported offline without being fetched. Page discovery
checks robots.txt; 404 allows discovery, denial or unavailable robots conservatively
defers it. Crawl-delay/request-rate advice can extend cooldown. Terms are a human
preflight requirement, not an automatically inferred legal permission.

Every redirect target is independently canonicalized, approved and DNS-checked.
Every returned DNS address must be public. The socket connects directly to a checked
numeric sockaddr; it does not resolve the hostname again. The connected peer must
match. HTTPS keeps the original host for SNI and certificate/hostname verification
using the default verifying SSL context. Environment proxy settings are not used.
Credential-bearing URLs, non-HTTP schemes and nonpublic/reserved destinations fail
with safe reason codes; exception messages do not echo endpoints or query values.

All HTTP attempts, including robots, retries and redirects, consume one campaign
request budget. A global semaphore bounds active requests; per-host semaphores and
completion-based cooldown apply across schemes/ports for that hostname. Only selected
conditional headers are forwarded, and cross-origin redirects drop validators.
429, and 503 with Retry-After, block that host for the publisher's delay (or a conservative fallback for 429), without retrying
or shortening a long server delay. Authentication/permission errors are not retried.
Transient retrieval/5xx failures use bounded exponential backoff. Per-I/O timeouts
are complemented by an external campaign runtime limit; OS DNS timeout behavior is
platform-dependent and has not been validated against live slow publishers.

Wire bytes and decompressed bytes have separate caps. Identity, gzip and zlib deflate
are supported; other encodings, truncated streams and concatenated gzip members are
rejected. XML declarations containing DTDs/entities are rejected, including UTF-16/32
forms, before either parser runs. Downloaded active content is never executed.

## Persistence and recovery

Scout uses `data/scout/scout.db` and separate `reports/scout/` artifacts. Relative
paths resolve against an explicit workspace/config location; installed defaults use
`~/.chaos-observatory`, not an accidental CWD. Defaults and synthetic demo resources
ship in the wheel. Runtime path guards reject production corpus/storage outputs;
existing non-Scout databases are refused before schema writes.

SQLite application ID `SCOT` and user_version 1 identify the database. Tables store
publishers, candidate snapshots, unique discovery provenance, retrieval observations,
limited document identity/fingerprint metadata, evaluations, transitions, human
decisions, recommendations, vacancies and campaign metadata. No full articles are
retained. GUID/URL/enclosure identities are stable evidence; content fingerprints are
fallbacks. Title alone never establishes identity. Missing identity remains missing.

SQLite transactions/savepoints and uniqueness constraints provide rollback and
idempotence. A filelock protects writing campaigns and human decisions across
processes; readers use read-only connections. A process crash releases the OS lock;
the next campaign marks abandoned RUNNING records INTERRUPTED. Committed observations
survive, and a same-ID resume skips observations already recorded for that campaign.
Use a new campaign ID to make new observations. Campaign summaries and partial errors
are inspectable without retrieval. Do not delete locks to bypass a running process.

Requests run in a bounded worker pool; only the coordinator writes SQLite. Candidates
are selected least-recently checked first within the configured campaign cap so an
older cohort is not permanently starved. Discovery has a seed/candidate cap and never
follows arbitrary page links. Conventional paths are unverified proposals, restricted
to explicit publisher seeds, not invented observations.

## Scaling and limits

Feed entries and response bytes are bounded per retrieval. Exact overlap uses an
inverted fingerprint index, rather than scanning every pair of feeds. Cost is
O(entries + matching postings); genuinely shared content can produce dense postings.
Coverage/reporting are linear in selected registry/history data. History and limited
document metadata accumulate durably; long-term archival/retention and very large
multi-host deployments need a separate design. Registry history is local SQLite,
not a distributed coordination service.

Fixture transport is explicit and cannot fall back to live access. It is labeled
offline_fixture, cannot complete operational probation and cannot receive APPROVED,
even by exception. Synthetic scaling results are not live-network measurements.
