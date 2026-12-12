"""Summarize campaign evidence without repairing or rewriting original logs."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(runs):
    groups = {}
    for run in runs:
        if not run["warmup"]:
            groups.setdefault(run["workers"], []).append(run)
    baseline = (
        statistics.median(r["wall_seconds"] for r in groups.get(1, []))
        if 1 in groups
        else None
    )
    summary = []
    for workers, group in sorted(groups.items()):
        walls = [r["wall_seconds"] for r in group]
        memory = [r["peak_rss_kib"] for r in group if r["peak_rss_kib"] is not None]
        cpu = [
            r["user_cpu_seconds"] + r["system_cpu_seconds"]
            for r in group
            if r["user_cpu_seconds"] is not None and r["system_cpu_seconds"] is not None
        ]
        attempted = sum((r["collection"] or {}).get("attempted", 0) for r in group)
        succeeded = sum((r["collection"] or {}).get("succeeded", 0) for r in group)
        median = statistics.median(walls)
        summary.append(
            {
                "workers": workers,
                "runs": len(group),
                "min_seconds": min(walls),
                "median_seconds": median,
                "mean_seconds": statistics.mean(walls),
                "max_seconds": max(walls),
                "stdev_seconds": statistics.stdev(walls) if len(walls) > 1 else None,
                "peak_rss_kib_range": [min(memory), max(memory)] if memory else None,
                "median_cpu_seconds": statistics.median(cpu) if cpu else None,
                "feed_success_rate": succeeded / attempted if attempted else None,
                "median_documents_per_second": statistics.median(
                    r["documents_per_second"] for r in group
                ),
                "runtime_reduction_percent": (
                    (1 - median / baseline) * 100 if baseline else None
                ),
                "speedup": baseline / median if baseline else None,
                "failed_feed_sets": sorted(
                    {json.dumps(r["failed_feeds"], sort_keys=True) for r in group}
                ),
                "invalid_log_records": sum(r["invalid_log_records"] for r in group),
            }
        )
    return summary


def markdown(campaign):
    lines = [
        "# Ingestion benchmark summary",
        "",
        (
            f"Mode: {campaign['mode']}. Commit: `{campaign['environment']['commit']}`. "
            f"Measured runs exclude warm-ups. Seed: {campaign['seed']}."
        ),
        "",
        (
            "| Workers | n | Min s | Median s | Mean s | Max s | SD s | Peak RSS KiB range | "
            "CPU median s | Success | Docs/s | Reduction | Speedup |"
        ),
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in campaign["statistics"]:

        def number(key, row=row):
            value = row[key]
            return f"{value:.3f}" if value is not None else "pending"

        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["workers"]),
                    str(row["runs"]),
                    number("min_seconds"),
                    number("median_seconds"),
                    number("mean_seconds"),
                    number("max_seconds"),
                    number("stdev_seconds"),
                    str(row["peak_rss_kib_range"]),
                    number("median_cpu_seconds"),
                    number("feed_success_rate"),
                    number("median_documents_per_second"),
                    number("runtime_reduction_percent"),
                    number("speedup"),
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Integrity: `{json.dumps(campaign['integrity'], sort_keys=True)}`.",
        f"Campaign stopped: `{campaign.get('stop_reason')}`.",
        "",
        (
            "RSS/CPU provenance is stored per run. Missing resource values are null. "
            "Small samples do not establish tail latency. Live inputs can change; equal counts alone do not establish equivalence."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args(argv)
    campaign = json.loads((args.campaign / "campaign.json").read_text(encoding="utf-8"))
    campaign["statistics"] = summarize(campaign["runs"])
    print(markdown(campaign))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
