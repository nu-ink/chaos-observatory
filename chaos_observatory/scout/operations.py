"""Operational preflight and consistent backups; no scheduler or second engine."""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .config import Config, load_config
from .deduplication import canonical_url
from .discovery import load_seeds
from .diversity import active_sources, existing_feed_urls
from .models import ScoutError
from .registry import Registry

EXIT_CODES = {
    "COMPLETE": 0,
    "PARTIAL": 2,
    "DEFERRED": 75,
    "FAILED": 1,
    "INTERRUPTED": 1,
}
DEFERRED_REASONS = frozenset(
    {
        "request_budget_exhausted",
        "host_rate_limited",
        "publisher_cooldown_deferred",
        "rate_limited",
    }
)


def validate_inputs(config, seeds):
    """Approved page hosts must already occur in reviewed configuration."""
    if not seeds:
        raise ScoutError("reviewed_page_seeds_required")
    defaults = Config(workspace=config.workspace)
    if (
        any(
            value < defaults["probation"][key]
            for key, value in config["probation"].items()
        )
        or config["minimum_evidence_completeness"]
        < defaults["minimum_evidence_completeness"]
    ):
        raise ScoutError("operational_qualification_cannot_be_weakened")
    approved = set(config["approved_domains"])
    if not approved or any(
        canonical_url("https://" + host + "/") != "https://" + host + "/"
        for host in approved
    ):
        raise ScoutError("invalid_operational_approved_domains")
    for seed in seeds:
        if seed.get("kind", "page") != "page" or seed.get("approved") is not True:
            raise ScoutError("reviewed_page_seeds_required")
        if urlsplit(canonical_url(seed["url"])).hostname not in approved:
            raise ScoutError("unapproved_publisher_seed")
    for key, directory in (("database", "data/scout"), ("reports", "reports/scout")):
        if not config.path(key).is_relative_to(config.workspace / directory):
            raise ScoutError("operational_workspace_isolation_required")
    # Parse the actual read-only registry before any database or network work.
    existing_feed_urls(active_sources(config.path("source_registry")))


def check_inputs(config_path, seed_path, workspace):
    if config_path is None or seed_path is None or workspace is None:
        raise ScoutError("explicit_operational_inputs_required")
    config = load_config(Path(config_path), workspace=Path(workspace))
    seeds = load_seeds(Path(seed_path))
    validate_inputs(config, seeds)
    return config, seeds


def campaign_outcome(summary):
    errors = [
        {"reason": "rate_limited"} if error.get("http_status") == 429 else error
        for error in summary["errors"]
    ]
    reasons = {
        reason
        for error in errors
        for reason in (
            [error["reason"]] if "reason" in error else error.get("reasons", [])
        )
    } - {"no_feed_declarations"}
    if reasons and reasons <= DEFERRED_REASONS:
        return "DEFERRED"
    if reasons:
        if not summary.get("publisher_pages_succeeded", 0) and not summary.get(
            "retrievals_succeeded", 0
        ):
            return "FAILED"
        return "PARTIAL"
    if summary.get("candidate_limit_reached") or summary.get("seeds_deferred"):
        return "DEFERRED"
    return "COMPLETE"


def backup_database(source, destination):
    """Back up committed WAL data without overwriting an existing artifact."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ScoutError("backup_destination_is_source")
    registry = Registry(source, readonly=True)
    created = False
    try:
        if registry.connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ScoutError("database_integrity_failure")
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        created = True
        with sqlite3.connect(destination) as backup:
            registry.connection.backup(backup)
            if backup.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ScoutError("backup_integrity_failure")
        restored = Registry(destination, readonly=True)
        restored.close()
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
    finally:
        registry.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--seed-file", type=Path, required=True)
    check.add_argument("--workspace", type=Path, required=True)
    backup = commands.add_parser("backup")
    backup.add_argument("--database", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            _, seeds = check_inputs(args.config, args.seed_file, args.workspace)
            print(json.dumps({"preflight": "ok", "approved_page_seeds": len(seeds)}))
        else:
            backup_database(args.database, args.output)
            print(json.dumps({"backup": "verified"}))
        return 0
    except (ScoutError, OSError, ValueError, sqlite3.Error):
        error = sys.exception()
        print(
            json.dumps(
                {
                    "error": (
                        error.code
                        if isinstance(error, ScoutError)
                        else "operational_input_or_storage_error"
                    )
                }
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
