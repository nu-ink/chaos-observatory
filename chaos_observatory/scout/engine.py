"""One externally schedulable, bounded campaign with durable partial progress."""

import json
import os
import re
import socket
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from .deduplication import canonical_url, overlap_index
from .discovery import discover
from .diversity import active_sources, existing_feed_urls, registry_composition
from .models import Response, ScoutError, utc_now
from .operations import campaign_outcome
from .registry import Registry
from .scoring import evaluate
from .validation import inspect_feed


class FixtureFetcher:
    """Explicit local fixture transport; no DNS, sockets, or implicit live fallback."""

    def __init__(self, directory: Path, config):
        self.directory = Path(directory).resolve()
        manifest = self.directory / "manifest.json"
        if manifest.stat().st_size > config["max_response_bytes"]:
            raise ScoutError("fixture_manifest_limit")
        self.responses = json.loads(manifest.read_text(encoding="utf-8"))
        self.config = config
        self.requests = 0
        self._lock = threading.Lock()

    def fetch(self, url, *, headers=None, purpose="feed"):
        current = canonical_url(url)
        for _ in range(self.config["max_redirects"] + 1):
            with self._lock:
                if self.requests >= self.config["max_requests_per_campaign"]:
                    raise ScoutError("request_budget_exhausted")
                self.requests += 1
            data = self.responses.get(current)
            if data is None:
                raise ScoutError("offline_fixture_not_found")
            path = (
                (self.directory / data["file"]).resolve() if data.get("file") else None
            )
            if path and (
                not path.is_relative_to(self.directory)
                or path.stat().st_size > self.config["max_response_bytes"]
            ):
                raise ScoutError("unsafe_fixture_path_or_size")
            response = Response(
                current,
                data.get("status", 200),
                {k.lower(): v for k, v in data.get("headers", {}).items()},
                path.read_bytes() if path else b"",
            )
            if response.status not in {301, 302, 303, 307, 308}:
                return response
            from urllib.parse import urljoin

            current = canonical_url(
                urljoin(current, response.headers.get("location", ""))
            )
        raise ScoutError("redirect_limit")


class Engine:
    def __init__(self, config, *, fetcher=None, now=utc_now, fixture_mode=False):
        self.config = config
        self.fetcher = fetcher
        self.now = now
        self.origin = (
            "offline_fixture"
            if fixture_mode or isinstance(fetcher, FixtureFetcher)
            else "live"
        )

    def _retrieve(self, job):
        candidate, history = job
        headers = {}
        if history:
            for key, header in (
                ("etag", "If-None-Match"),
                ("last-modified", "If-Modified-Since"),
            ):
                if history[-1].get(key):
                    headers[header] = history[-1][key]
        try:
            response = self.fetcher.fetch(candidate.feed_url, headers=headers)
            result = inspect_feed(
                response, self.config, self.now(), cached=candidate.latest_validation
            )
            response_headers = dict(response.headers)
            if response.status == 304 and history:
                for key in ("etag", "last-modified"):
                    if history[-1].get(key):
                        response_headers.setdefault(key, history[-1][key])
            return candidate.candidate_id, result, response_headers
        except ScoutError as error:
            return (
                candidate.candidate_id,
                {
                    "valid": False,
                    "state": "temporary_failure",
                    "http_status": None,
                    "documents": [],
                    "reason_codes": [error.code],
                },
                {},
            )

    def campaign(
        self,
        action: str,
        *,
        seeds=None,
        candidate_id=None,
        campaign_id=None,
        operational=False,
    ):
        if action not in {"discover", "validate", "evaluate", "probation", "run"}:
            raise ScoutError("unsupported_campaign_action")
        campaign_id = campaign_id or uuid.uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", campaign_id):
            raise ScoutError("invalid_campaign_id")
        registry = Registry(self.config.path("database"))
        started = time.monotonic()
        initial_requests = self.fetcher.requests if self.fetcher is not None else 0
        release = os.environ.get("CHAOS_DEPLOYMENT_COMMIT", "")
        summary = {
            "approved_seeds": 0,
            "publisher_pages_examined": 0,
            "candidates_discovered": 0,
            "new_candidates": 0,
            "candidates_checked": 0,
            "validations_succeeded": 0,
            "validation_failures": 0,
            "retrievals_succeeded": 0,
            "hostname": socket.gethostname(),
            "deployment_commit": (
                release if re.fullmatch(r"[0-9a-f]{40}", release) else None
            ),
            "evaluated": 0,
            "errors": [],
            "origin": self.origin,
        }
        if action in {"evaluate", "probation"}:
            summary["origin"] = "stored_evidence"
        elif action == "discover" and not any(
            seed.get("kind", "page") == "page" for seed in (seeds or [])
        ):
            summary["origin"] = "offline_import"
        try:
            with registry.campaign_lock():
                if not registry.start_campaign(campaign_id, self.now(), self.config):
                    return campaign_id
                try:
                    if action in {"discover", "run"} and seeds:
                        candidates, discovery_summary = discover(
                            seeds, self.fetcher, self.config, self.now()
                        )
                        summary.update(discovery_summary)
                        known = {row.candidate_id for row in registry.candidates()}
                        for candidate in candidates:
                            registry.discover(candidate)
                            summary["new_candidates"] += (
                                candidate.candidate_id not in known
                            )
                        summary["candidates_discovered"] = len(candidates)
                    candidates = (
                        [registry.get(candidate_id)]
                        if candidate_id
                        else registry.candidates()
                    )
                    held = registry.human_holds() if operational else set()
                    summary["human_holds_skipped"] = len(held)
                    candidates = sorted(
                        (
                            candidate
                            for candidate in candidates
                            if candidate.lifecycle_status != "RETIRED"
                            and candidate.candidate_id not in held
                        ),
                        key=lambda row: (
                            row.last_checked_at_utc or "",
                            row.candidate_id,
                        ),
                    )[: self.config["max_candidates_per_campaign"]]
                    if action in {"validate", "run"}:
                        if self.fetcher is None:
                            raise ScoutError("retrieval_transport_required")
                        jobs = []
                        for candidate in candidates:
                            history = registry.history(candidate.candidate_id)
                            if any(
                                row["campaign_id"] == campaign_id for row in history
                            ):
                                continue
                            if candidate.lifecycle_status in {
                                "QUARANTINED",
                                "SUSPENDED",
                                "REJECTED",
                            }:
                                registry.transition(
                                    candidate.candidate_id,
                                    "VALIDATING",
                                    self.now(),
                                    "explicit_reevaluation",
                                )
                            jobs.append((registry.get(candidate.candidate_id), history))
                        # Workers never touch SQLite; bounded input is enforced before submission.
                        with ThreadPoolExecutor(
                            max_workers=self.config["workers"]
                        ) as pool:
                            for identifier, validation, headers in pool.map(
                                self._retrieve, jobs
                            ):
                                registry.record_observation(
                                    identifier,
                                    campaign_id,
                                    self.now(),
                                    validation,
                                    origin=self.origin,
                                    headers=headers,
                                    failure_threshold=self.config[
                                        "suspension_consecutive_failures"
                                    ],
                                )
                                summary["candidates_checked"] += 1
                                summary["retrievals_succeeded"] += validation.get(
                                    "http_status"
                                ) in {200, 304}
                                summary["validations_succeeded"] += bool(
                                    validation.get("valid")
                                )
                                if not validation.get("valid"):
                                    summary["validation_failures"] += 1
                                    summary["errors"].append(
                                        {
                                            "candidate_id": identifier,
                                            "reasons": validation["reason_codes"],
                                        }
                                    )
                    if action in {"evaluate", "probation", "run"}:
                        sources = active_sources(self.config.path("source_registry"))
                        production_urls = existing_feed_urls(sources)
                        composition = registry_composition(
                            sources, self.config["coverage_objectives"]
                        )
                        documents = registry.documents()
                        index = overlap_index(documents)
                        all_candidates = registry.candidates()
                        domains = {
                            row.candidate_id: row.publisher_domain
                            for row in all_candidates
                        }
                        aliases = defaultdict(set)
                        for row in all_candidates:
                            for url in (
                                row.canonical_feed_url,
                                row.latest_validation.get("resolved_feed_url"),
                            ):
                                if url:
                                    aliases[url].add(row.candidate_id)
                        by_candidate = defaultdict(list)
                        for document in documents:
                            by_candidate[document["candidate_id"]].append(document)
                        for candidate in candidates:
                            candidate = registry.get(candidate.candidate_id)
                            evaluation = evaluate(
                                candidate,
                                registry.history(candidate.candidate_id),
                                by_candidate[candidate.candidate_id],
                                index,
                                production_urls,
                                composition,
                                self.config,
                                self.now(),
                                candidate_domains=domains,
                                aliases=aliases,
                            )
                            registry.record_evaluation(
                                candidate.candidate_id,
                                campaign_id,
                                self.now(),
                                evaluation,
                            )
                            summary["evaluated"] += 1
                    summary["requests"] = (
                        self.fetcher.requests - initial_requests
                        if self.fetcher is not None
                        else 0
                    )
                    summary["duration_seconds"] = round(time.monotonic() - started, 6)
                    summary["probation_population"] = sum(
                        row.lifecycle_status == "PROBATION"
                        for row in registry.candidates()
                    )
                    summary["recommendation_count"] = sum(
                        row.lifecycle_status == "RECOMMENDED"
                        for row in registry.candidates()
                    )
                    registry.finish_campaign(
                        campaign_id,
                        self.now(),
                        summary,
                        status=(
                            campaign_outcome(summary)
                            if operational
                            else ("PARTIAL" if summary["errors"] else "COMPLETE")
                        ),
                    )
                except Exception as error:
                    summary["errors"].append(
                        {
                            "reason": (
                                error.code
                                if isinstance(error, ScoutError)
                                else "campaign_execution_failure"
                            )
                        }
                    )
                    summary["requests"] = (
                        self.fetcher.requests - initial_requests
                        if self.fetcher is not None
                        else 0
                    )
                    summary["duration_seconds"] = round(time.monotonic() - started, 6)
                    registry.finish_campaign(
                        campaign_id, self.now(), summary, status="FAILED"
                    )
                    raise
            return campaign_id
        finally:
            registry.close()


def approved_seed_domains(seeds: list[dict]) -> set:
    return {
        urlsplit(canonical_url(seed["url"])).hostname
        for seed in seeds
        if seed.get("approved")
    }
