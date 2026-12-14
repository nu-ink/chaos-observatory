"""Versioned Scout records and UTC helpers; no production ingestion dependency."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

SCHEMA_VERSION = 1
SCORING_VERSION = "scout-1"
STATES = frozenset(
    {
        "DISCOVERED",
        "VALIDATING",
        "PROBATION",
        "RECOMMENDED",
        "APPROVED",
        "REJECTED",
        "QUARANTINED",
        "SUSPENDED",
        "RETIRED",
    }
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_stamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware UTC evidence is required")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_stamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    utc_stamp(parsed)
    return parsed.astimezone(timezone.utc)


def stable_id(*values: object) -> str:
    encoded = json.dumps(
        values, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32]


@dataclass
class Candidate:
    candidate_id: str
    publisher_id: str
    publisher_domain: str
    feed_url: str
    canonical_feed_url: str
    discovery_method: str
    discovery_seed: str
    discovered_at_utc: str
    schema_version: int = SCHEMA_VERSION
    publisher_name: str | None = None
    feed_type: str | None = None
    feed_title: str | None = None
    feed_description: str | None = None
    language: str | None = None
    country: str | None = None
    region: str | None = None
    category: str | None = None
    subcategory: str | None = None
    ownership_group: str | None = None
    classifications: dict = field(default_factory=dict)
    discovery_provenance: list[dict] = field(default_factory=list)
    last_checked_at_utc: str | None = None
    last_success_at_utc: str | None = None
    last_failure_at_utc: str | None = None
    last_http_status: int | None = None
    successful_checks: int = 0
    failed_checks: int = 0
    consecutive_failures: int = 0
    document_count: int = 0
    unique_document_count: int = 0
    identity_coverage: float | None = None
    timestamp_coverage: float | None = None
    content_quality: float | None = None
    novelty_score: float | None = None
    diversity_score: float | None = None
    quality_score: float | None = None
    evidence_completeness: float = 0.0
    recommendation: str = "UNSCORED"
    lifecycle_status: str = "DISCOVERED"
    reason_codes: list[str] = field(default_factory=list)
    scoring_version: str = SCORING_VERSION
    latest_validation: dict = field(default_factory=dict)
    latest_evaluation: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION or self.lifecycle_status not in STATES:
            raise ScoutError("unsupported_candidate_record")
        parse_stamp(self.discovered_at_utc)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Response:
    url: str
    status: int
    headers: dict
    body: bytes


class ScoutError(Exception):
    """Safe reason code, never a remote exception string or private URL."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)
