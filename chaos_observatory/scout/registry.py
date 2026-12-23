"""Dedicated transactional SQLite history and explicit human governance."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

from .models import Candidate, ScoutError, parse_stamp, stable_id, utc_stamp

APPLICATION_ID = 0x53434F54
_TRANSITIONS = {
    "DISCOVERED": {"VALIDATING", "REJECTED", "QUARANTINED", "RETIRED"},
    "VALIDATING": {"PROBATION", "QUARANTINED", "REJECTED", "SUSPENDED", "RETIRED"},
    "PROBATION": {
        "RECOMMENDED",
        "APPROVED",
        "SUSPENDED",
        "QUARANTINED",
        "REJECTED",
        "RETIRED",
        "VALIDATING",
    },
    "RECOMMENDED": {
        "APPROVED",
        "PROBATION",
        "SUSPENDED",
        "QUARANTINED",
        "REJECTED",
        "RETIRED",
        "VALIDATING",
    },
    "APPROVED": {"SUSPENDED", "QUARANTINED", "RETIRED"},
    "REJECTED": {"VALIDATING", "RETIRED"},
    "QUARANTINED": {"VALIDATING", "REJECTED", "RETIRED"},
    "SUSPENDED": {"VALIDATING", "REJECTED", "RETIRED", "QUARANTINED"},
    "RETIRED": set(),
}
_DDL = """
CREATE TABLE IF NOT EXISTS publishers(id TEXT PRIMARY KEY, domain TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, canonical_url TEXT NOT NULL UNIQUE,
 publisher_id TEXT NOT NULL REFERENCES publishers(id), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS provenance(id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS observations(campaign_id TEXT NOT NULL, candidate_id TEXT NOT NULL REFERENCES candidates(id),
 checked_at TEXT NOT NULL, success INTEGER NOT NULL, origin TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(campaign_id,candidate_id));
CREATE INDEX IF NOT EXISTS observations_history ON observations(candidate_id,checked_at);
CREATE TABLE IF NOT EXISTS documents(candidate_id TEXT NOT NULL REFERENCES candidates(id), document_id TEXT NOT NULL,
 fingerprint TEXT, payload TEXT NOT NULL, PRIMARY KEY(candidate_id,document_id));
CREATE INDEX IF NOT EXISTS documents_fingerprint ON documents(fingerprint);
CREATE TABLE IF NOT EXISTS evaluations(id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS transitions(id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id), payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS recommendations(campaign_id TEXT NOT NULL, candidate_id TEXT NOT NULL REFERENCES candidates(id),
 payload TEXT NOT NULL, PRIMARY KEY(campaign_id,candidate_id));
CREATE TABLE IF NOT EXISTS vacancies(id TEXT PRIMARY KEY, source_id TEXT NOT NULL, retirement_date TEXT NOT NULL, payload TEXT NOT NULL,
 UNIQUE(source_id,retirement_date));
CREATE TABLE IF NOT EXISTS campaigns(id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL);
"""


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class Registry:
    def __init__(self, path: Path, *, readonly=False):
        self.path = Path(path).resolve()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.connection = (
                sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
                if readonly
                else sqlite3.connect(self.path)
            )
            self.connection.row_factory = sqlite3.Row
            tables = {
                row[0]
                for row in self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            application = self.connection.execute("PRAGMA application_id").fetchone()[0]
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if tables and application != APPLICATION_ID:
                raise ScoutError("not_a_scout_database")
            if version not in (0, 1) or (readonly and version != 1):
                raise ScoutError("unsupported_database_version")
            if readonly and application != APPLICATION_ID:
                raise ScoutError("not_a_scout_database")
            if not readonly:
                self.connection.execute("PRAGMA foreign_keys=ON")
                self.connection.execute("PRAGMA journal_mode=WAL")
                self.connection.executescript(
                    "BEGIN IMMEDIATE;"
                    + _DDL
                    + f"PRAGMA application_id={APPLICATION_ID};PRAGMA user_version=1;COMMIT;"
                )
        except (sqlite3.Error, ScoutError):
            if hasattr(self, "connection"):
                self.connection.close()
            raise

    def close(self):
        self.connection.close()

    @contextmanager
    def transaction(self):
        nested = self.connection.in_transaction
        name = "scout_" + uuid.uuid4().hex
        self.connection.execute("SAVEPOINT " + name if nested else "BEGIN")
        try:
            yield self.connection
        except BaseException:
            if nested:
                self.connection.execute("ROLLBACK TO " + name)
                self.connection.execute("RELEASE " + name)
            else:
                self.connection.rollback()
            raise
        else:
            if nested:
                self.connection.execute("RELEASE " + name)
            else:
                self.connection.commit()

    @contextmanager
    def campaign_lock(self):
        lock = FileLock(str(self.path) + ".campaign.lock")
        try:
            with lock.acquire(timeout=0):
                yield
        except Timeout:
            raise ScoutError("campaign_already_running") from None

    def candidates(self) -> list[Candidate]:
        return [
            Candidate(**json.loads(row[0]))
            for row in self.connection.execute(
                "SELECT payload FROM candidates ORDER BY id"
            )
        ]

    def human_holds(self) -> set[str]:
        """The latest human hold remains until an explicit operator reevaluation."""
        decisions = {}
        for row in self.connection.execute(
            "SELECT payload FROM decisions ORDER BY rowid"
        ):
            payload = json.loads(row[0])
            if "candidate_id" in payload and "decision" in payload:
                decisions[payload["candidate_id"]] = payload["decision"]
        return {
            row.candidate_id
            for row in self.candidates()
            if row.lifecycle_status
            in {"REJECTED", "SUSPENDED", "QUARANTINED", "RETIRED"}
            and decisions.get(row.candidate_id) == row.lifecycle_status
        }

    def get(self, candidate_id: str) -> Candidate:
        row = self.connection.execute(
            "SELECT payload FROM candidates WHERE id=?", (candidate_id,)
        ).fetchone()
        if row is None:
            raise ScoutError("candidate_not_found")
        return Candidate(**json.loads(row[0]))

    def _save(self, candidate: Candidate):
        self.connection.execute(
            "INSERT INTO publishers(id,domain,payload) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (
                candidate.publisher_id,
                candidate.publisher_domain,
                _json(
                    {
                        "domain": candidate.publisher_domain,
                        "name": candidate.publisher_name,
                        "identity_basis": "technical domain group; not inferred ownership",
                    }
                ),
            ),
        )
        self.connection.execute(
            "INSERT INTO candidates(id,canonical_url,publisher_id,payload) VALUES(?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (
                candidate.candidate_id,
                candidate.canonical_feed_url,
                candidate.publisher_id,
                _json(candidate.to_dict()),
            ),
        )

    def discover(self, candidate: Candidate) -> Candidate:
        if candidate.lifecycle_status != "DISCOVERED":
            raise ScoutError("discovery_cannot_set_lifecycle")
        with self.transaction():
            row = self.connection.execute(
                "SELECT id FROM candidates WHERE canonical_url=?",
                (candidate.canonical_feed_url,),
            ).fetchone()
            existing = self.get(row[0]) if row else candidate
            if row is None:
                self._save(existing)
            provenance = candidate.discovery_provenance or [
                {
                    "method": candidate.discovery_method,
                    "seed": candidate.discovery_seed,
                    "discovered_at_utc": candidate.discovered_at_utc,
                    "classifications": candidate.classifications,
                }
            ]
            known = {
                stable_id(row["method"], row["seed"], row.get("input_provenance"))
                for row in existing.discovery_provenance
            }
            for record in provenance:
                key = stable_id(
                    record["method"], record["seed"], record.get("input_provenance")
                )
                if key not in known:
                    existing.discovery_provenance.append(record)
                    known.add(key)
                payload = {"candidate_id": existing.candidate_id, **record}
                self.connection.execute(
                    "INSERT OR IGNORE INTO provenance VALUES(?,?,?)",
                    (
                        stable_id(
                            existing.candidate_id,
                            record["method"],
                            record["seed"],
                            record.get("input_provenance"),
                        ),
                        existing.candidate_id,
                        _json(payload),
                    ),
                )
            self._save(existing)
        return existing

    def history(self, candidate_id: str) -> list[dict]:
        return [
            json.loads(row[0])
            for row in self.connection.execute(
                "SELECT payload FROM observations WHERE candidate_id=? ORDER BY checked_at,campaign_id",
                (candidate_id,),
            )
        ]

    def documents(self) -> list[dict]:
        return [
            {"candidate_id": row[0], **json.loads(row[1])}
            for row in self.connection.execute(
                "SELECT candidate_id,payload FROM documents ORDER BY candidate_id,document_id"
            )
        ]

    def _transition(
        self, candidate: Candidate, status: str, now, reason: str, reviewer=None
    ):
        previous = candidate.lifecycle_status
        if previous == status:
            return
        if status == "APPROVED" and not reviewer:
            raise ScoutError("approval_requires_human_review")
        if status not in _TRANSITIONS.get(previous, set()):
            raise ScoutError("invalid_lifecycle_transition")
        payload = {
            "previous": previous,
            "next": status,
            "at_utc": utc_stamp(now),
            "reason": reason,
            "reviewer": reviewer,
        }
        self.connection.execute(
            "INSERT OR IGNORE INTO transitions VALUES(?,?,?)",
            (
                stable_id(candidate.candidate_id, payload),
                candidate.candidate_id,
                _json(payload),
            ),
        )
        candidate.lifecycle_status = status

    def transition(self, candidate_id, status, now, reason):
        with self.transaction():
            candidate = self.get(candidate_id)
            self._transition(candidate, status, now, reason)
            self._save(candidate)

    def record_observation(
        self,
        candidate_id,
        campaign_id,
        now,
        validation,
        *,
        origin,
        headers=None,
        failure_threshold=3,
    ):
        if origin not in {"live", "offline_fixture"}:
            raise ScoutError("invalid_observation_origin")
        stamp = utc_stamp(now)
        candidate = self.get(candidate_id)
        payload = {
            "campaign_id": campaign_id,
            "checked_at_utc": stamp,
            "success": bool(validation.get("valid")),
            "origin": origin,
            "validation": {k: v for k, v in validation.items() if k != "documents"},
        }
        headers = headers or {}
        for key in ("etag", "last-modified"):
            value = headers.get(key)
            if (
                isinstance(value, str)
                and len(value) <= 1024
                and not any(char in value for char in "\r\n")
            ):
                payload[key] = value
        with self.transaction():
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?,?)",
                (
                    campaign_id,
                    candidate_id,
                    stamp,
                    int(payload["success"]),
                    origin,
                    _json(payload),
                ),
            )
            if not cursor.rowcount:
                return False
            for document in validation.get("documents", []):
                if document.get("document_id"):
                    self.connection.execute(
                        "INSERT OR IGNORE INTO documents VALUES(?,?,?,?)",
                        (
                            candidate_id,
                            document["document_id"],
                            document.get("fingerprint"),
                            _json(document),
                        ),
                    )
            history = self.history(candidate_id)
            candidate.successful_checks = sum(item["success"] for item in history)
            candidate.failed_checks = len(history) - candidate.successful_checks
            candidate.last_checked_at_utc = history[-1]["checked_at_utc"]
            candidate.last_http_status = validation.get("http_status")
            successes = [item for item in history if item["success"]]
            failures = [item for item in history if not item["success"]]
            candidate.last_success_at_utc = (
                successes[-1]["checked_at_utc"] if successes else None
            )
            candidate.last_failure_at_utc = (
                failures[-1]["checked_at_utc"] if failures else None
            )
            candidate.consecutive_failures = 0
            for item in reversed(history):
                if item["success"]:
                    break
                candidate.consecutive_failures += 1
            candidate.latest_validation = payload["validation"]
            candidate.latest_evaluation = {}
            candidate.quality_score = None
            candidate.evidence_completeness = 0.0
            candidate.recommendation = "UNSCORED"
            if candidate.lifecycle_status == "RECOMMENDED":
                self._transition(
                    candidate, "PROBATION", now, "new_observation_requires_reevaluation"
                )
            candidate.reason_codes = validation.get("reason_codes", [])
            for key in (
                "feed_type",
                "feed_title",
                "feed_description",
                "document_count",
                "identity_coverage",
                "timestamp_coverage",
                "content_quality",
            ):
                if key in validation:
                    setattr(candidate, key, validation[key])
            for key in ("publisher_name", "language"):
                if key not in candidate.classifications and validation.get(key):
                    setattr(candidate, key, validation[key])
            candidate.unique_document_count = self.connection.execute(
                "SELECT count(*) FROM documents WHERE candidate_id=?", (candidate_id,)
            ).fetchone()[0]
            if candidate.lifecycle_status == "DISCOVERED":
                self._transition(candidate, "VALIDATING", now, "retrieval_attempt")
            if validation.get("valid") and candidate.lifecycle_status == "VALIDATING":
                self._transition(candidate, "PROBATION", now, "valid_feed_structure")
            elif (
                not validation.get("valid")
                and candidate.lifecycle_status == "VALIDATING"
            ):
                self._transition(candidate, "QUARANTINED", now, "validation_failed")
            elif (
                candidate.consecutive_failures >= failure_threshold
                and candidate.lifecycle_status
                in {
                    "PROBATION",
                    "RECOMMENDED",
                    "APPROVED",
                }
            ):
                self._transition(candidate, "SUSPENDED", now, "consecutive_failures")
            self._save(candidate)
        return True

    def record_evaluation(self, candidate_id, campaign_id, now, evaluation):
        with self.transaction():
            candidate = self.get(candidate_id)
            candidate.latest_evaluation = evaluation
            candidate.quality_score = evaluation["quality_score"]
            candidate.evidence_completeness = evaluation["evidence_completeness"]
            candidate.diversity_score = evaluation["diversity_score"]
            candidate.novelty_score = evaluation["novelty_score"]
            candidate.recommendation = evaluation["recommendation"]
            candidate.reason_codes = sorted(
                set(
                    candidate.latest_validation.get("reason_codes", [])
                    + evaluation["reason_codes"]
                )
            )
            if (
                evaluation["recommendation"] in {"EXCELLENT", "RECOMMENDED"}
                and candidate.lifecycle_status == "PROBATION"
            ):
                self._transition(
                    candidate, "RECOMMENDED", now, "evidence_and_probation_passed"
                )
            elif (
                evaluation["recommendation"] not in {"EXCELLENT", "RECOMMENDED"}
                and candidate.lifecycle_status == "RECOMMENDED"
            ):
                self._transition(
                    candidate, "PROBATION", now, "recommendation_no_longer_eligible"
                )
            self._save(candidate)
            self.connection.execute(
                "INSERT OR REPLACE INTO evaluations VALUES(?,?,?)",
                (
                    stable_id(candidate_id, campaign_id),
                    candidate_id,
                    _json(
                        {
                            "campaign_id": campaign_id,
                            "at_utc": utc_stamp(now),
                            **evaluation,
                        }
                    ),
                ),
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO recommendations VALUES(?,?,?)",
                (campaign_id, candidate_id, _json(evaluation)),
            )

    def review(
        self,
        candidate_id,
        decision,
        reviewer,
        reason,
        now,
        *,
        exception=None,
        maximum_evidence_age_hours=48,
    ):
        if (
            not isinstance(reviewer, str)
            or not reviewer.strip()
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ScoutError("reviewer_and_reason_required")
        with self.transaction():
            candidate = self.get(candidate_id)
            evaluation = candidate.latest_evaluation
            if decision == "APPROVED":
                if not evaluation.get("mandatory_safe") or not evaluation.get(
                    "operational_evidence"
                ):
                    raise ScoutError("mandatory_approval_gate_failed")
                if not candidate.last_checked_at_utc:
                    raise ScoutError("missing_retrieval_evidence")
                age_seconds = (
                    now - parse_stamp(candidate.last_checked_at_utc)
                ).total_seconds()
                if age_seconds < 0:
                    raise ScoutError("future_observation_evidence")
                if age_seconds > maximum_evidence_age_hours * 3600 and not (
                    isinstance(exception, str) and exception.strip()
                ):
                    raise ScoutError("stale_retrieval_evidence")
                if not evaluation.get("probation", {}).get("eligible") and not (
                    isinstance(exception, str) and exception.strip()
                ):
                    raise ScoutError("probation_not_complete")
                if candidate.lifecycle_status not in {"RECOMMENDED", "PROBATION"}:
                    raise ScoutError("candidate_not_eligible_for_approval")
            payload = {
                "candidate_id": candidate_id,
                "decision": decision,
                "reviewer": reviewer,
                "reason": reason,
                "exception": exception,
                "at_utc": utc_stamp(now),
            }
            self._transition(candidate, decision, now, reason, reviewer=reviewer)
            self._save(candidate)
            self.connection.execute(
                "INSERT OR IGNORE INTO decisions VALUES(?,?)",
                (stable_id(payload), _json(payload)),
            )

    def retirement(
        self,
        source: dict,
        kind: str,
        reason: str,
        reviewer: str,
        now,
        *,
        exception=None,
        requirements=None,
    ):
        if not reason.strip() or not reviewer.strip() or not source.get("id"):
            raise ScoutError("retirement_provenance_required")
        if kind not in {
            "permanent",
            "temporary",
            "migration",
            "experimental",
            "duplicate_exception",
        }:
            raise ScoutError("invalid_retirement_kind")
        if kind == "duplicate_exception" and not exception:
            raise ScoutError("duplicate_exception_requires_justification")
        if exception is not None and (
            not isinstance(exception, str) or not exception.strip()
        ):
            raise ScoutError("exception_justification_required")
        if requirements is not None and (
            not isinstance(requirements, dict)
            or set(requirements)
            - {
                "region",
                "country",
                "category",
                "subcategory",
                "language",
                "ownership_group",
                "publisher_domain",
            }
        ):
            raise ScoutError("invalid_vacancy_requirements")
        stamp = utc_stamp(now)
        payload = {
            "original_source_id": source["id"],
            "retirement_date": stamp[:10],
            "retirement_reason": reason,
            "original_publisher": source.get("label"),
            "original_category": source.get("category"),
            "original_geographic_coverage": source.get("region"),
            "original_language": source.get("language"),
            "coverage_requirements": requirements
            or {key: source.get(key) for key in ("category", "region", "language")},
            "recommended_candidates": [],
            "resolution_status": "EXEMPT" if exception else "OPEN",
            "reviewer_decision": {"reviewer": reviewer, "reason": reason},
            "exception_justification": exception,
            "kind": kind,
        }
        with self.transaction():
            self.connection.execute(
                "INSERT OR IGNORE INTO decisions VALUES(?,?)",
                (stable_id(payload), _json(payload)),
            )
            if kind not in {"permanent", "duplicate_exception"}:
                return None
            vacancy_id = stable_id(source["id"], stamp[:10])
            payload["vacancy_id"] = vacancy_id
            self.connection.execute(
                "INSERT OR IGNORE INTO vacancies VALUES(?,?,?,?)",
                (vacancy_id, source["id"], stamp[:10], _json(payload)),
            )
            return vacancy_id

    def vacancies(self):
        return [
            json.loads(row[0])
            for row in self.connection.execute(
                "SELECT payload FROM vacancies ORDER BY id"
            )
        ]

    def resolve_vacancy(self, vacancy_id, candidate_id, reviewer, reason, now):
        if not reviewer.strip() or not reason.strip():
            raise ScoutError("reviewer_and_reason_required")
        candidate = self.get(candidate_id)
        if (
            candidate.lifecycle_status != "APPROVED"
            or not candidate.latest_evaluation.get("mandatory_safe")
        ):
            raise ScoutError("replacement_requires_approved_nonduplicate_candidate")
        with self.transaction():
            row = self.connection.execute(
                "SELECT payload FROM vacancies WHERE id=?", (vacancy_id,)
            ).fetchone()
            if row is None:
                raise ScoutError("vacancy_not_found")
            vacancy = json.loads(row[0])
            for key, value in vacancy["coverage_requirements"].items():
                if value is not None and getattr(candidate, key, None) != value:
                    raise ScoutError("replacement_coverage_mismatch")
            vacancy.update(
                {
                    "resolution_status": "RESOLVED",
                    "replacement_candidate_id": candidate_id,
                    "reviewer_decision": {
                        "reviewer": reviewer,
                        "reason": reason,
                        "at_utc": utc_stamp(now),
                    },
                }
            )
            self.connection.execute(
                "UPDATE vacancies SET payload=? WHERE id=?",
                (_json(vacancy), vacancy_id),
            )

    def start_campaign(self, campaign_id, now, config):
        existing = self.connection.execute(
            "SELECT status FROM campaigns WHERE id=?", (campaign_id,)
        ).fetchone()
        if existing and existing[0] in {"COMPLETE", "PARTIAL"}:
            return False
        with self.transaction():
            for row in self.connection.execute(
                "SELECT id,payload FROM campaigns WHERE status='RUNNING'"
            ).fetchall():
                payload = json.loads(row[1])
                payload["status"] = "INTERRUPTED"
                self.connection.execute(
                    "UPDATE campaigns SET status='INTERRUPTED',payload=? WHERE id=?",
                    (_json(payload), row[0]),
                )
            payload = {
                "campaign_id": campaign_id,
                "status": "RUNNING",
                "started_at_utc": utc_stamp(now),
                "configuration_version": config["schema_version"],
                "configuration": config.values,
                "scoring_version": "scout-1",
            }
            self.connection.execute(
                "INSERT OR REPLACE INTO campaigns VALUES(?,?,?)",
                (campaign_id, "RUNNING", _json(payload)),
            )
        return True

    def finish_campaign(self, campaign_id, now, summary, *, status="COMPLETE"):
        row = self.connection.execute(
            "SELECT payload FROM campaigns WHERE id=?", (campaign_id,)
        ).fetchone()
        payload = json.loads(row[0])
        payload.update(
            {"status": status, "completed_at_utc": utc_stamp(now), "summary": summary}
        )
        with self.transaction():
            self.connection.execute(
                "UPDATE campaigns SET status=?,payload=? WHERE id=?",
                (status, _json(payload), campaign_id),
            )

    def campaigns(self):
        return [
            json.loads(row[0])
            for row in self.connection.execute(
                "SELECT payload FROM campaigns ORDER BY id"
            )
        ]
