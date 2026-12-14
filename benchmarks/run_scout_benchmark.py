"""Reproducible offline Scout scaling, not a live network performance claim."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

from chaos_observatory.scout.config import Config
from chaos_observatory.scout.engine import Engine, FixtureFetcher
from chaos_observatory.scout.registry import Registry
from chaos_observatory.scout.reporting import build_report, write_report


def trial(size: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="chaos-scout-benchmark-") as temporary:
        root = Path(temporary)
        fixtures = root / "fixtures"
        fixtures.mkdir()
        manifest, seeds = {}, []
        for number in range(size):
            group = (
                f"pair-{number // 10}" if number % 10 in (0, 1) else f"unique-{number}"
            )
            url = f"https://benchmark.fixture.invalid/feed/{number}"
            filename = f"feed-{number}.xml"
            entries = "".join(
                f"<item><guid>{group}-{entry}</guid><title>Event {group} {entry}</title>"
                f"<description>Distinct evidence for group {group} entry {entry}.</description>"
                f"<pubDate>{day}, 0{entry + 1} Dec 2026 12:00:00 GMT</pubDate></item>"
                for entry, day in enumerate(("Tue", "Wed"))
            )
            body = (
                f"<rss version='2.0'><channel><title>Fixture {number}</title>"
                "<description>Synthetic workload</description><language>en</language>"
                f"{entries}</channel></rss>"
            )
            (fixtures / filename).write_text(body, encoding="utf-8")
            manifest[url] = {
                "file": filename,
                "headers": {"content-type": "application/rss+xml"},
            }
            seeds.append({"url": url, "kind": "feed", "approved": True})
        (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        config = Config(
            {
                "max_candidates_per_campaign": size,
                "max_requests_per_campaign": size,
                "per_host_cooldown_seconds": 0,
            },
            workspace=root,
        )

        def clock():
            return datetime(2026, 12, 15, tzinfo=timezone.utc)

        transport = FixtureFetcher(fixtures, config)
        engine = Engine(config, fetcher=transport, now=clock)
        tracemalloc.start()
        started = time.perf_counter()
        engine.campaign("run", seeds=seeds, campaign_id="benchmark")
        registry = Registry(config.path("database"), readonly=True)
        try:
            report = build_report(registry, config, campaign_id="benchmark")
            write_report(report, config)
            first = json.dumps(
                [row.latest_evaluation for row in registry.candidates()], sort_keys=True
            )
        finally:
            registry.close()
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        calls = transport.requests
        engine.campaign("run", seeds=seeds, campaign_id="benchmark")
        assert transport.requests == calls
        engine.campaign("evaluate", campaign_id="consistency")
        registry = Registry(config.path("database"), readonly=True)
        try:
            repeated = json.dumps(
                [row.latest_evaluation for row in registry.candidates()], sort_keys=True
            )
            assert first == repeated
            observations = registry.connection.execute(
                "SELECT count(*) FROM observations"
            ).fetchone()[0]
            documents = registry.connection.execute(
                "SELECT count(*) FROM documents"
            ).fetchone()[0]
        finally:
            registry.close()
        database_bytes = sum(
            path.stat().st_size
            for path in config.path("database").parent.glob("scout.db*")
            if not path.name.endswith(".lock")
        )
        return {
            "candidates": size,
            "seconds": elapsed,
            "candidates_per_second": size / elapsed,
            "peak_python_heap_bytes": peak,
            "database_bytes_after_consistency_check": database_bytes,
            "retrieval_observations": observations,
            "document_fingerprints": documents,
            "suspected_overlap_candidates": report["registry_totals"][
                "suspected_duplicates"
            ],
            "unscored_fixture_candidates": report["registry_totals"]["unscored"],
            "idempotent_rerun": calls == transport.requests,
            "score_consistency": first == repeated,
            "score_digest": hashlib.sha256(first.encode()).hexdigest(),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[40, 100, 250, 500, 1000]
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.repetitions <= 10 or any(
        not 1 <= size <= 5000 for size in args.sizes
    ):
        parser.error("sizes must be 1..5000 and repetitions 1..10")
    results = []
    for size in args.sizes:
        runs = [trial(size) for _ in range(args.repetitions)]
        results.append(
            {
                "candidates": size,
                "median_seconds": statistics.median(row["seconds"] for row in runs),
                "median_candidates_per_second": statistics.median(
                    row["candidates_per_second"] for row in runs
                ),
                "max_peak_python_heap_bytes": max(
                    row["peak_python_heap_bytes"] for row in runs
                ),
                "runs": runs,
            }
        )
    report = {
        "schema_version": 1,
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "logical_processors": os.cpu_count(),
        },
        "configuration_version": 1,
        "scoring_version": "scout-1",
        "fixture_clock_utc": "2026-12-15T00:00:00+00:00",
        "workload": "synthetic offline fixtures; generation excluded; campaign, scoring, persistence and reports timed",
        "memory_measurement": "tracemalloc peak Python allocations, not process RSS",
        "warmups": 0,
        "repetitions": args.repetitions,
        "results": results,
    }
    body = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
