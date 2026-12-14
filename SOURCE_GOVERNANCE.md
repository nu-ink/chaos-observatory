# Source governance — The Scout v1.0 (CO-SRC-002)

The Scout researches candidate feeds. It never writes `ingest/sources.yaml`, enables
or disables a production feed, changes the production database, rewrites historical
documents or retrains a model. Candidate approval and production admission are two
separate human decisions. CO-DATA-002 is an independent branch and is not included.

## Evidence and authority

An approved seed authorizes bounded discovery, not publisher endorsement or feed
admission. Record the seed, discovery method, UTC time and every distinct discovery
origin. Unverified candidates remain DISCOVERED. Observed technical facts are stored
separately from human classifications; geographic, category, language and ownership
claims require provenance. Missing values remain unknown. Domain-based publisher
IDs are technical grouping keys, not proof of common ownership or editorial control.

Scoring describes technical suitability and configured coverage contribution. It
does not measure factual accuracy, political neutrality, credibility or editorial
integrity. Humans must assess publisher terms, lawful/public accessibility, research
relevance, selection bias and representation before authorizing live campaigns.
Authentication, paywalls, rate limits and other access restrictions are never bypassed.

## Candidate lifecycle

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED
    DISCOVERED --> VALIDATING: explicit validation campaign
    VALIDATING --> PROBATION: valid feed, including empty
    VALIDATING --> QUARANTINED: failed validation
    PROBATION --> RECOMMENDED: evidence, score and probation gates pass
    RECOMMENDED --> APPROVED: explicit human review
    PROBATION --> APPROVED: explicit documented human exception
    RECOMMENDED --> PROBATION: gates no longer pass
    PROBATION --> SUSPENDED: three consecutive failures
    RECOMMENDED --> SUSPENDED: three consecutive failures
    APPROVED --> SUSPENDED: three consecutive failures
    QUARANTINED --> VALIDATING: explicit reevaluation
    SUSPENDED --> VALIDATING: explicit reevaluation
    REJECTED --> VALIDATING: explicit reevaluation
    APPROVED --> RETIRED: human decision
```

The three-failure suspension value shown above is the configurable default.
Each new observation invalidates the prior score until reevaluation; approval
also checks evidence age at the time of the human decision.

Human review can reject, quarantine or retire a nonterminal candidate when the
transition is allowed; it can suspend candidates already under probation/recommendation
or approved. RETIRED is terminal in v1. The enforced transition map is in
`chaos_observatory/scout/registry.py`; every transition records previous/next state,
UTC time, reason and reviewer where applicable. Revalidation alone never produces
APPROVED. Scout suspension affects Scout state only, never a production source.

Normal probation requires at least fourteen days between actual observations, ten
independent checks, ten distinct UTC observation dates, at least 95% successful
dates, 95% stable identity coverage and 90% timestamp coverage. Independent checks
must be at least 24 hours apart. Any failed check makes its date unsuccessful, so
same-day success spam cannot conceal failures. Latest retrieval evidence must be no
older than 48 hours by default. Publication age is an advisory, not an availability
failure. Limits are configurable and recorded with each campaign.

Manual exceptions must name a human reviewer and document why the unusual source
is valuable. An exception can waive normal probation requirements; it cannot waive
feed validity, unsafe destinations, exact duplicates or unresolved critical overlap.
Offline fixture evidence cannot be approved, even with an exception. Approval never
creates a production registry change. An operator must submit and review that change
separately; retain the decision and original source history.

## Permanent retirement and replacement

Record permanent retirement with `scout vacancies --retire-source ... --kind permanent`
before or alongside the separately reviewed production change. The Scout cannot
detect the intent behind arbitrary external YAML edits; operators must register the
event. A permanent retirement creates an OPEN vacancy unless an explicit, justified
exception is supplied. Each vacancy retains:

- Original source ID, publisher label, category, geographic coverage and language.
- Retirement date, reason and reviewer; documented coverage requirements.
- Ranked candidate proposals, resolution status and the final human decision.
- Exception justification when a replacement is deliberately not required.

Temporary outages, URL migrations and experimental exclusions are audited maintenance
events and do not create vacancies. Duplicate retirement can be recorded with a
justified exception. Deliberate rebalancing of an overrepresented category uses
explicit replacement requirements and a reviewer explanation, not silent substitution.
No suitable candidate means the vacancy stays OPEN. Proposals must pass normal
recommendation gates; resolution requires an explicitly APPROVED, nonduplicate
candidate that matches the recorded requirements. Resolution still does not enable it.

Never replace source identities in historical reports. URL migration is identity
maintenance, not evidence that an old publisher was newly validated. Retain all
previous observations, failed evaluations, provenance and human decisions.

## Admission review checklist

Review technical observations, sample limits, uncertainty, classification provenance,
duplicate/syndication indicators, probation dates, missing component evidence and
incremental coverage. Domain similarity alone does not reject a feed; identical URLs
and observed redirect equivalence are stronger evidence than publisher relationships.
Review suspected full-content overlap explicitly before resolving it as a distinct
feed. Scores and diversity metrics are decision aids, not substitutes for this review.

See [scoring](docs/scout/SCORING.md), [architecture](docs/scout/ARCHITECTURE.md) and
[operations](docs/scout/OPERATIONS.md). Real live discovery and fourteen-day probation
validation remain pending; simulated regression histories are not field evidence.
