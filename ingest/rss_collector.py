#!/usr/bin/env python3
"""
Chaos-Observatory RSS Collector (v1)

- Reads ingest/sources.yaml
- Fetches enabled RSS feeds
- Writes raw items to JSONL under data/raw/YYYY-MM-DD/<source_id>.jsonl
- Each line = one raw item (minimal transformation)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import feedparser
import requests
import yaml

if __package__:
    from .events import emit_event
    from .scheduler import SchedulerStats, schedule_fetches
else:
    from events import emit_event
    from scheduler import SchedulerStats, schedule_fetches

DEFAULT_WORKERS = 1
MIN_WORKERS = 1
MAX_WORKERS = 16


def resolve_workers(cli_workers: int | None, defaults: dict[str, Any]) -> int:
    """Resolve and validate configured workers without changing execution mode."""
    workers = (
        cli_workers
        if cli_workers is not None
        else defaults.get("workers", DEFAULT_WORKERS)
    )
    # bool is an int subclass, so require the exact integer type.
    if type(workers) is not int or not MIN_WORKERS <= workers <= MAX_WORKERS:
        origin = (
            "argument --workers:"
            if cli_workers is not None
            else "invalid YAML configuration: defaults.workers"
        )
        raise ValueError(
            f"{origin} must be an integer between {MIN_WORKERS} and {MAX_WORKERS} "
            "(booleans are not allowed)"
        )
    return workers


@dataclass
class FeedConfig:
    url: str


@dataclass
class SourceConfig:
    id: str
    label: str
    kind: str
    region: str
    category: str
    enabled: bool
    feeds: List[FeedConfig]


@dataclass(frozen=True)
class FeedJob:
    index: int
    source: SourceConfig
    feed: FeedConfig


@dataclass(frozen=True)
class FetchResult:
    job: FeedJob
    parsed: feedparser.FeedParserDict | None
    error: Exception | None
    fetch_seconds: float
    schedule_seconds: float = 0.0


class InvalidFeedResponse(ValueError):
    """A response has no entries and is not a valid empty RSS or Atom feed."""


@dataclass(frozen=True)
class CollectionSummary:
    day: str
    status: str
    attempted: int
    succeeded: int
    failed: int
    total_written: int

    @property
    def exit_code(self) -> int:
        return 0 if self.succeeded else 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_sources_yaml(path: Path) -> Tuple[Dict[str, Any], List[SourceConfig]]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    defaults = cfg.get("defaults", {})
    sources_raw = cfg.get("sources", [])

    sources: List[SourceConfig] = []
    for s in sources_raw:
        if not s.get("enabled", defaults.get("enabled", True)):
            continue

        feeds = [FeedConfig(url=f["url"]) for f in s.get("feeds", [])]
        sources.append(
            SourceConfig(
                id=s["id"],
                label=s.get("label", s["id"]),
                kind=s.get("kind", "rss"),
                region=s.get("region", "unknown"),
                category=s.get("category", "unknown"),
                enabled=True,
                feeds=feeds,
            )
        )

    return cfg, sources


def safe_get(d: Dict[str, Any], *keys: str) -> Optional[Any]:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def normalize_entry_minimal(entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep this *raw-ish*. Don't overthink.
    Full normalization happens in normalize.py.
    """
    # feedparser returns objects that behave like dicts; cast to dict carefully
    title = entry.get("title")
    link = entry.get("link")
    published = entry.get("published") or entry.get("updated")
    summary = entry.get("summary") or entry.get("description")

    return {
        "title": title,
        "link": link,
        "published": published,
        "summary": summary,
        "raw": dict(entry),
    }


def latest_published_utc(
    entries: Iterable[Dict[str, Any]], as_of: datetime
) -> str | None:
    """Return the latest usable publication time observed in the feed."""
    latest = None
    for entry in entries:
        # Read the actual parsed publication field, not parser aliases for updates.
        parsed = dict.get(entry, "published_parsed")
        if not isinstance(parsed, tuple) or len(parsed) != 9:
            continue
        try:
            published = datetime(*parsed[:6], tzinfo=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        if published <= as_of and (latest is None or published > latest):
            latest = published
    return latest.isoformat() if latest is not None else None


def fetch_feed(
    url: str, timeout_sec: int, user_agent: str
) -> feedparser.FeedParserDict:
    headers = {"User-Agent": user_agent}
    response = requests.get(url, headers=headers, timeout=timeout_sec)
    response.raise_for_status()
    return feedparser.parse(response.content)


def fetch_job(job: FeedJob, timeout_sec: int, user_agent: str) -> FetchResult:
    """Retrieve one feed, returning anticipated retrieval failures with timing."""
    started = time.perf_counter()
    parsed = None
    error = None
    try:
        parsed = fetch_feed(
            job.feed.url, timeout_sec=timeout_sec, user_agent=user_agent
        )
    except (
        requests.RequestException,
        UnicodeError,
        feedparser.CharacterEncodingUnknown,
        feedparser.UndeclaredNamespace,
    ) as exc:
        error = exc
    return FetchResult(job, parsed, error, time.perf_counter() - started)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def collect(argv=None) -> CollectionSummary | None:
    """Collect feeds, emitting CLI events and returning their run summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sources", default="ingest/sources.yaml", help="Path to sources.yaml"
    )
    ap.add_argument(
        "--outdir", default="data/raw", help="Base output directory for raw JSONL"
    )
    ap.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Override max_items_per_feed from YAML",
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Sequential delay or concurrent same-host cooldown (seconds)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Configured feed worker count (1-16); 1 keeps sequential execution",
    )
    args = ap.parse_args(argv)

    sources_path = Path(args.sources)
    if not sources_path.exists():
        print(f"ERROR: sources file not found: {sources_path}", file=sys.stderr)
        return None

    cfg, sources = load_sources_yaml(sources_path)
    defaults = cfg.get("defaults", {})
    try:
        workers = resolve_workers(args.workers, defaults)
    except ValueError as exc:
        if args.workers is not None:
            ap.error(str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return None
    timeout_sec = int(defaults.get("fetch_timeout_sec", 20))
    user_agent = str(defaults.get("user_agent", "Chaos-Observatory/0.1"))
    max_items_default = int(defaults.get("max_items_per_feed", 50))
    max_items = args.max_items if args.max_items is not None else max_items_default

    as_of = datetime.now(timezone.utc)
    day = as_of.strftime("%Y-%m-%d")
    out_base = Path(args.outdir) / day
    jobs = []
    for src in sources:
        if src.kind == "rss":
            for feed in src.feeds:
                jobs.append(FeedJob(index=len(jobs), source=src, feed=feed))
    stats = SchedulerStats()
    started = time.monotonic()
    retrieve = partial(fetch_job, timeout_sec=timeout_sec, user_agent=user_agent)
    results = (
        (retrieve(job) for job in jobs)
        if workers == 1
        else schedule_fetches(jobs, retrieve, workers, args.sleep, stats)
    )

    run_meta = {
        "run_started_utc": _utc_now_iso(),
        "sources_file": str(sources_path),
        "max_items_per_feed": max_items,
        "workers_configured": workers,
        "workers_effective": workers,
        "execution_mode": "sequential" if workers == 1 else "concurrent",
    }

    emit_event({"event": "collector_start", **run_meta})

    total_written = 0
    attempted = 0
    succeeded = 0

    # Closing joins the pool even if result processing fails on the main thread.
    with closing(results):
        for result in results:
            src, feed = result.job.source, result.job.feed
            attempted += 1
            parse_warning = False
            try:
                if result.error is not None:
                    raise result.error
                parsed = result.parsed

                parse_warning = bool(getattr(parsed, "bozo", False))
                if parse_warning:
                    # bozo_exception is often non-fatal but indicates parsing issues
                    bozo_exc = getattr(parsed, "bozo_exception", None)
                    emit_event(
                        {
                            "event": "feed_parse_warning",
                            "source_id": src.id,
                            "feed_url": feed.url,
                            "warning": str(bozo_exc),
                            "ts_utc": _utc_now_iso(),
                        },
                        error=True,
                    )

                parsed_entries = list(parsed.get("entries", []))
                if not parsed_entries and (
                    not parsed.get("version") or parse_warning
                ):
                    raise InvalidFeedResponse(
                        "Response is not a valid empty RSS or Atom feed"
                    )
                entries = parsed_entries[:max_items]

                rows = []
                for e in entries:
                    rows.append(
                        {
                            "ingested_at_utc": _utc_now_iso(),
                            "source": {
                                "id": src.id,
                                "label": src.label,
                                "region": src.region,
                                "category": src.category,
                                "feed_url": feed.url,
                            },
                            "item": normalize_entry_minimal(e),
                        }
                    )

                out_path = out_base / f"{src.id}.jsonl"
                written = write_jsonl(out_path, rows)
                total_written += written
                succeeded += 1

                emit_event(
                    {
                        "event": "feed_fetched",
                        "latest_published_utc": latest_published_utc(
                            parsed_entries, as_of
                        ),
                        "outcome": "entries_present" if parsed_entries else "valid_empty",
                        "parse_warning": parse_warning,
                        "fetch_seconds": round(result.fetch_seconds, 3),
                        "schedule_seconds": round(result.schedule_seconds, 3),
                        "source_id": src.id,
                        "feed_url": feed.url,
                        "items": len(entries),
                        "written": written,
                        "out": str(out_path),
                        "ts_utc": _utc_now_iso(),
                    },
                )

            except (
                OSError,
                UnicodeError,
                feedparser.CharacterEncodingUnknown,
                feedparser.UndeclaredNamespace,
                InvalidFeedResponse,
            ) as ex:
                if result.error is not None:
                    outcome = "fetch_error"
                elif isinstance(ex, InvalidFeedResponse):
                    outcome = "invalid_feed"
                else:
                    outcome = "processing_error"
                emit_event(
                    {
                        "event": "feed_fetch_error",
                        "latest_published_utc": None,
                        "outcome": outcome,
                        "parse_warning": parse_warning,
                        "fetch_seconds": round(result.fetch_seconds, 3),
                        "schedule_seconds": round(result.schedule_seconds, 3),
                        "source_id": src.id,
                        "feed_url": feed.url,
                        "error": repr(ex),
                        "ts_utc": _utc_now_iso(),
                    },
                    error=True,
                )

            if workers == 1:
                time.sleep(max(args.sleep, 0.0))

    failed = attempted - succeeded
    if not attempted:
        status = "no_sources"
    elif not succeeded:
        status = "failed"
    elif failed:
        status = "partial"
    elif not total_written:
        status = "empty"
    else:
        status = "ok"

    summary = CollectionSummary(
        day=day,
        status=status,
        attempted=attempted,
        succeeded=succeeded,
        failed=failed,
        total_written=total_written,
    )
    emit_event(
        {
            "event": "collector_done",
            "status": summary.status,
            "attempted": summary.attempted,
            "succeeded": summary.succeeded,
            "failed": summary.failed,
            "total_written": summary.total_written,
            "ingestion_seconds": round(time.monotonic() - started, 3),
            "peak_in_flight": (
                stats.peak_in_flight if workers > 1 else min(attempted, 1)
            ),
            **(
                {
                    "distinct_configured_hostnames": stats.distinct_hostnames,
                    "peak_outstanding": stats.peak_outstanding,
                }
                if workers > 1
                else {}
            ),
            "ts_utc": _utc_now_iso(),
        },
    )
    return summary


def main(argv=None) -> int:
    result = collect(argv)
    return 2 if result is None else result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
