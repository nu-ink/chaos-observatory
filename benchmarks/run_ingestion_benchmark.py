"""Opt-in controlled or live ingestion campaigns, isolated from operational data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from benchmarks.analyze_ingestion_benchmark import markdown, summarize
from benchmarks.fixtures import FixtureServer
from benchmarks.resources import environment_metadata
from ingest.normalize import normalize_file
from ingest.rss_collector import load_sources_yaml
from ingest.scheduler import normalize_hostname

ROOT = Path(__file__).resolve().parents[1]


def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    executable = shutil.which("git")
    if executable is None:
        return None
    # An absolute Git binary and internal metadata arguments; never a shell command.
    result = subprocess.run(  # nosec B603
        [executable, "-c", f"safe.directory={ROOT.as_posix()}", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def read_events(path):
    events, invalid = [], 0
    for line in path.read_bytes().splitlines():
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or "event" not in event:
                raise ValueError("not a structured event")
            events.append(event)
        except (ValueError, TypeError):
            invalid += 1
    return events, invalid


def canonical_files(directory):
    """Sort filenames only; preserve every record's position and every other field."""
    files = []
    for path in sorted(directory.glob("*/*.jsonl")):
        digest = hashlib.sha256()
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                row.pop("ingested_at_utc", None)
                digest.update(
                    (
                        json.dumps(
                            row,
                            sort_keys=True,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    ).encode()
                )
                count += 1
        files.append(
            {"source_file": path.name, "rows": count, "sha256": digest.hexdigest()}
        )
    return {
        "files": files,
        "sha256": sha256(json.dumps(files, sort_keys=True).encode()),
    }


def execution_order(workers, repetitions, warmups, seed):
    # Seeded hash ordering is reproducible without using randomness for security.
    order = sorted(workers, key=lambda worker: sha256(f"{seed}:{worker}".encode()))
    runs = []
    for warmup, rounds in ((True, warmups), (False, repetitions)):
        for round_index in range(rounds):
            rotated = (
                order[round_index % len(order) :] + order[: round_index % len(order)]
            )
            runs.extend(
                {"workers": worker, "round": round_index + 1, "warmup": warmup}
                for worker in rotated
            )
    return runs


def prepare_output(path):
    path = path.resolve()
    protected = [ROOT / name for name in ("data", "reports", "logs", ".git", ".venv")]
    if path == ROOT or any(
        path == parent or parent in path.parents for parent in protected
    ):
        raise ValueError(
            "benchmark output must be isolated from operational directories"
        )
    path.mkdir(parents=True, exist_ok=False)
    return path


def registry_jobs(path):
    cfg, sources = load_sources_yaml(path)
    jobs = []
    for source in sources:
        if source.kind == "rss":
            for feed in source.feeds:
                parts = urlsplit(feed.url)
                if (
                    parts.username
                    or parts.password
                    or re.search(
                        r"(?:token|api[_-]?key|key|secret|auth|authorization|password|passwd|session|signature)=",
                        parts.query,
                        re.IGNORECASE,
                    )
                ):
                    raise ValueError(
                        "benchmark registry must not contain credentials or secret query parameters"
                    )
                jobs.append(
                    {
                        "source_id": source.id,
                        "feed_sha256": sha256(feed.url.encode()),
                        "hostname": normalize_hostname(feed.url),
                    }
                )
    return cfg, jobs


def measure_run(run, directory, registry, jobs, cooldown, mode):
    directory.mkdir()
    child_resources = directory / "resources.json"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "benchmarks.collect_once",
        "--resources",
        str(child_resources),
        "--sources",
        str(registry),
        "--outdir",
        str(directory / "raw"),
        "--workers",
        str(run["workers"]),
        "--sleep",
        str(cooldown),
    ]
    gnu_file = directory / "gnu-time.tsv"
    gnu = sys.platform.startswith("linux") and Path("/usr/bin/time").is_file()
    if gnu:
        command = [
            "/usr/bin/time",
            "-o",
            str(gnu_file),
            "-f",
            "%U\t%S\t%M\t%W",
            *command,
        ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if mode == "controlled":
        env["NO_PROXY"] = env["no_proxy"] = ",".join(
            f"127.0.0.{i}" for i in range(1, 11)
        )
    start_time = timestamp()
    started = time.perf_counter()
    with (directory / "events.jsonl").open("wb") as log:
        completed = subprocess.run(  # nosec B603
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    wall = time.perf_counter() - started
    end_time = timestamp()
    resources = (
        json.loads(child_resources.read_text(encoding="utf-8"))
        if child_resources.exists()
        else {
            "user_cpu_seconds": None,
            "system_cpu_seconds": None,
            "peak_rss_kib": None,
            "swap_count": None,
            "resource_method": "unavailable: collector did not write resource metrics",
        }
    )
    if gnu and gnu_file.exists():
        values = gnu_file.read_text().splitlines()[-1].split("\t")
        if len(values) == 4:
            resources.update(
                zip(
                    (
                        "user_cpu_seconds",
                        "system_cpu_seconds",
                        "peak_rss_kib",
                        "swap_count",
                    ),
                    map(float, values),
                )
            )
            resources["resource_method"] = "GNU Time (%U %S %M %W)"
    events, invalid = read_events(directory / "events.jsonl")
    summaries = [event for event in events if event["event"] == "collector_done"]
    summary = summaries[0] if len(summaries) == 1 else None
    feeds = [
        event
        for event in events
        if event["event"] in ("feed_fetched", "feed_fetch_error")
    ]
    failed = []
    per_feed = []
    for index, event in enumerate(feeds):
        identity = (
            {"feed_index": index, **jobs[index]}
            if index < len(jobs)
            else {"feed_index": index}
        )
        if event["event"] == "feed_fetch_error":
            failed.append(identity)
        per_feed.append(
            {
                **identity,
                "event": event["event"],
                "fetch_seconds": event.get("fetch_seconds"),
                "schedule_seconds": event.get("schedule_seconds"),
            }
        )
    for path in (directory / "raw").glob("*/*.jsonl"):
        normalize_file(path, directory / "normalized" / path.parent.name / path.name)
    documents = summary["total_written"] if summary else 0
    result = {
        **run,
        **resources,
        "start_utc": start_time,
        "end_utc": end_time,
        "wall_seconds": wall,
        "ingestion_seconds": summary.get("ingestion_seconds") if summary else None,
        "exit_code": completed.returncode,
        "collection": summary,
        "documents_per_second": documents / wall,
        "invalid_log_records": invalid,
        "valid_empty_feeds": sum(
            event["event"] == "feed_fetched" and event.get("items") == 0
            for event in feeds
        ),
        "parse_warnings": sum(
            event["event"] == "feed_parse_warning" for event in events
        ),
        "peak_in_flight": summary.get("peak_in_flight") if summary else None,
        "peak_outstanding": summary.get("peak_outstanding") if summary else None,
        "failed_feeds": failed,
        "per_feed": per_feed,
        "output_bytes": sum(
            path.stat().st_size for path in (directory / "raw").rglob("*.jsonl")
        ),
        "raw_canonical": canonical_files(directory / "raw"),
        "normalized_canonical": canonical_files(directory / "normalized"),
        "access_blocked": any(
            re.search(r"HTTPError\(['\"](?:401|403|429)\b", event.get("error", ""))
            for event in feeds
        ),
    }
    return result


def integrity_check(runs, mode):
    measured = [run for run in runs if not run["warmup"]]
    baseline = next(
        (run for run in measured if run["workers"] == 1),
        measured[0] if measured else None,
    )
    mismatches = []
    for index, run in enumerate(runs):
        if mode == "controlled" and baseline:
            for key in ("raw_canonical", "normalized_canonical", "failed_feeds"):
                if run[key] != baseline[key]:
                    mismatches.append({"run": index, "field": key})
            keys = ("status", "attempted", "succeeded", "failed", "total_written")
            if {key: (run["collection"] or {}).get(key) for key in keys} != {
                key: (baseline["collection"] or {}).get(key) for key in keys
            }:
                mismatches.append({"run": index, "field": "collection"})
    return {
        "controlled_equivalence": not mismatches if mode == "controlled" else None,
        "mismatches": mismatches,
        "invalid_log_records": sum(run["invalid_log_records"] for run in runs),
        "worker_capacity_violations": sum(
            (run["peak_in_flight"] or 0) > run["workers"] for run in runs
        ),
        "outstanding_limit_violations": sum(
            (run["peak_outstanding"] or 0) > 2 * run["workers"] for run in runs
        ),
        "same_host_overlaps": (
            sum(run.get("http_audit", {}).get("same_host_overlaps", 0) for run in runs)
            if mode == "controlled"
            else None
        ),
        "cooldown_violations": (
            sum(run.get("http_audit", {}).get("cooldown_violations", 0) for run in runs)
            if mode == "controlled"
            else None
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled", "live"), default="controlled")
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Explicitly authorize public feed requests",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New, isolated campaign directory"
    )
    parser.add_argument("--sources", type=Path, default=ROOT / "ingest/sources.yaml")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--sleep",
        type=float,
        default=None,
        help="Per-host cooldown; defaults: controlled .02, live .5",
    )
    parser.add_argument("--inter-run-cooldown", type=float, default=60)
    parser.add_argument("--workload", choices=("standard", "smoke"), default="standard")
    args = parser.parse_args(argv)
    if args.mode == "live" and not args.allow_live:
        parser.error("live benchmarking requires --allow-live")
    if (
        not args.workers
        or len(set(args.workers)) != len(args.workers)
        or any(not 1 <= worker <= 16 for worker in args.workers)
    ):
        parser.error("workers must be unique integers between 1 and 16")
    repetitions = (
        args.repetitions
        if args.repetitions is not None
        else (5 if args.mode == "controlled" else 3)
    )
    cooldown = (
        args.sleep
        if args.sleep is not None
        else (0.02 if args.mode == "controlled" else 0.5)
    )
    if (
        repetitions < 1
        or args.warmups < 0
        or cooldown < 0
        or args.inter_run_cooldown < 0
        or not math.isfinite(cooldown)
        or not math.isfinite(args.inter_run_cooldown)
    ):
        parser.error(
            "repetitions must be positive; warmups and delays must be nonnegative"
        )
    if args.mode == "live":
        # Reject credentials before creating an artifact directory or registry copy.
        registry_jobs(args.sources)
    output = prepare_output(args.output)
    source_bytes = args.sources.read_bytes()
    source_hash = sha256(source_bytes)
    context = (
        FixtureServer(args.workload) if args.mode == "controlled" else nullcontext(None)
    )
    campaign = {
        "schema_version": 1,
        "mode": args.mode,
        "seed": args.seed,
        "start_utc": timestamp(),
        "original_registry_sha256": source_hash,
        "runs": [],
        "stop_reason": None,
        "environment": {
            **environment_metadata(output),
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--porcelain")),
            "benchmark_code_sha256": sha256(
                b"".join(
                    path.read_bytes()
                    for path in sorted((ROOT / "benchmarks").glob("*.py"))
                )
            ),
        },
    }
    with context as fixture:
        registry = output / "sources.snapshot.yaml"
        registry.write_bytes(
            yaml.safe_dump(fixture.registry(), allow_unicode=True).encode()
            if fixture
            else source_bytes
        )
        cfg, jobs = registry_jobs(registry)
        campaign.update(
            {
                "registry_sha256": sha256(registry.read_bytes()),
                "feeds": len(jobs),
                "distinct_configured_hostnames": len({job["hostname"] for job in jobs}),
                "fetch_timeout_seconds": cfg.get("defaults", {}).get(
                    "fetch_timeout_sec", 20
                ),
                "same_host_cooldown_seconds": cooldown,
                "inter_run_cooldown_seconds": (
                    args.inter_run_cooldown if args.mode == "live" else 0
                ),
                "workload": args.workload if fixture else None,
            }
        )
        if fixture:
            write_json(output / "fixture-manifest.json", fixture.manifest())
        (output / "runs").mkdir()
        for index, spec in enumerate(
            execution_order(args.workers, repetitions, args.warmups, args.seed)
        ):
            if sha256(args.sources.read_bytes()) != source_hash:
                campaign["stop_reason"] = "source registry changed during campaign"
                break
            if index and args.mode == "live":
                time.sleep(args.inter_run_cooldown)
            if fixture:
                fixture.trace.clear()
            run_dir = (
                output
                / "runs"
                / f"{index:03}-{'warmup' if spec['warmup'] else 'measured'}-w{spec['workers']}"
            )
            result = measure_run(spec, run_dir, registry, jobs, cooldown, args.mode)
            if fixture:
                result["http_audit"] = fixture.audit(cooldown)
                result["expected_summary_matches"] = {
                    key: (result["collection"] or {}).get(key)
                    for key in fixture.expected_summary()
                } == fixture.expected_summary()
                write_json(run_dir / "http-trace.json", fixture.trace)
            write_json(run_dir / "result.json", result)
            campaign["runs"].append(result)
            print(
                f"{run_dir.name}: exit={result['exit_code']} wall={result['wall_seconds']:.3f}s",
                flush=True,
            )
            if (
                result["invalid_log_records"]
                or result["collection"] is None
                or result["exit_code"] not in (0, 1)
            ):
                campaign["stop_reason"] = (
                    "invalid logs, missing summary, or unexpected collector failure"
                )
                break
            if args.mode == "live" and result["access_blocked"]:
                campaign["stop_reason"] = (
                    "access restriction or throttling observed; no automatic retry"
                )
                break
    campaign["end_utc"] = timestamp()
    campaign["original_registry_sha256_end"] = sha256(args.sources.read_bytes())
    if campaign["original_registry_sha256_end"] != source_hash:
        campaign["stop_reason"] = "source registry changed during campaign"
    campaign["integrity"] = integrity_check(campaign["runs"], args.mode)
    campaign["integrity"]["expected_summary_discrepancies"] = sum(
        not run.get("expected_summary_matches", True) for run in campaign["runs"]
    )
    campaign["statistics"] = summarize(campaign["runs"])
    write_json(output / "campaign.json", campaign)
    (output / "summary.md").write_text(markdown(campaign), encoding="utf-8")
    checks = campaign["integrity"]
    return int(
        bool(
            campaign["stop_reason"]
            or checks["mismatches"]
            or checks["invalid_log_records"]
            or checks["worker_capacity_violations"]
            or checks["outstanding_limit_violations"]
            or checks["same_host_overlaps"]
            or checks["cooldown_violations"]
            or checks["expected_summary_discrepancies"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
