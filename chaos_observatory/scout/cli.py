"""The Scout CLI. Importing this module never starts retrieval or initialization."""

import argparse
import json
import sqlite3
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from .config import load_config
from .discovery import load_seeds
from .diversity import active_sources
from .engine import Engine, FixtureFetcher, approved_seed_domains
from .fetcher import Fetcher
from .models import ScoutError, stable_id, utc_now, utc_stamp
from .operations import EXIT_CODES, validate_inputs
from .recommendations import ranked_candidates, vacancy_proposals
from .registry import Registry
from .reporting import (
    build_report,
    export_candidates,
    protect_output,
    redact,
    write_report,
)


def parser():
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--config", type=Path)
    common.add_argument("--workspace", type=Path)
    common.add_argument("--database")
    common.add_argument("--reports-dir")
    common.add_argument("--source-registry")
    common.add_argument("--allow-live", action="store_true")
    common.add_argument("--fixture-dir", type=Path)
    root = argparse.ArgumentParser(
        prog="python -m chaos_observatory.scout", parents=[common]
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("discover", "validate", "evaluate", "probation", "run", "demo"):
        command = commands.add_parser(name, parents=[common])
        command.add_argument("--campaign-id")
        command.add_argument("--candidate-id")
        if name == "run":
            command.add_argument("--operational", action="store_true")
        if name in {"discover", "run", "demo"}:
            command.add_argument("--seed-file", "--candidate-file", type=Path)
            command.add_argument("--url", action="append", default=[])
            command.add_argument("--page", action="append", default=[])
    for name in ("status", "recommend", "report", "export"):
        command = commands.add_parser(name, parents=[common])
        command.add_argument("--candidate-id")
        if name == "report":
            command.add_argument("--campaign-id")
            command.add_argument("--historical-measurements", type=Path)
        if name == "recommend":
            command.add_argument("--limit", type=int, default=20)
        if name == "export":
            command.add_argument("--format", choices=("json", "csv"), default="json")
            command.add_argument("--output", type=Path)
    review = commands.add_parser("review", parents=[common])
    review.add_argument("--candidate-id", required=True)
    review.add_argument(
        "--decision",
        choices=("APPROVED", "REJECTED", "QUARANTINED", "SUSPENDED", "RETIRED"),
        required=True,
    )
    review.add_argument("--reviewer", required=True)
    review.add_argument("--reason", required=True)
    review.add_argument("--exception")
    classify = commands.add_parser("classify", parents=[common])
    classify.add_argument("--candidate-id", required=True)
    classify.add_argument(
        "--field",
        choices=(
            "region",
            "country",
            "category",
            "subcategory",
            "language",
            "ownership_group",
            "publisher_name",
            "duplicate_review",
        ),
        required=True,
    )
    classify.add_argument("--value", required=True)
    classify.add_argument("--provenance", required=True)
    classify.add_argument("--reviewer", required=True)
    classify.add_argument("--reason", required=True)
    vacancies = commands.add_parser("vacancies", parents=[common])
    vacancies.add_argument("--retire-source")
    vacancies.add_argument(
        "--kind",
        choices=(
            "permanent",
            "temporary",
            "migration",
            "experimental",
            "duplicate_exception",
        ),
        default="permanent",
    )
    vacancies.add_argument("--reason")
    vacancies.add_argument("--reviewer")
    vacancies.add_argument("--exception")
    vacancies.add_argument("--requirements", type=json.loads)
    vacancies.add_argument("--vacancy-id")
    vacancies.add_argument("--resolve-with")
    return root


def _print(value):
    print(json.dumps(redact(value), ensure_ascii=False, sort_keys=True, indent=2))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        workspace = getattr(args, "workspace", None)
        if args.command == "demo" and workspace is None:
            workspace = Path(tempfile.mkdtemp(prefix="chaos-scout-demo-"))
        config = load_config(
            getattr(args, "config", None),
            workspace=workspace,
            overrides={
                "database": getattr(args, "database", None),
                "reports": getattr(args, "reports_dir", None),
                "source_registry": getattr(args, "source_registry", None),
            },
        )
        if args.command in {
            "discover",
            "validate",
            "evaluate",
            "probation",
            "run",
            "demo",
        }:
            seeds = (
                load_seeds(args.seed_file) if getattr(args, "seed_file", None) else []
            )
            seeds.extend(
                {"url": url, "kind": "feed", "approved": True}
                for url in getattr(args, "url", [])
            )
            seeds.extend(
                {"url": url, "kind": "page", "approved": True}
                for url in getattr(args, "page", [])
            )
            operational = getattr(args, "operational", False)
            if operational:
                if (
                    not getattr(args, "config", None)
                    or not getattr(args, "seed_file", None)
                    or workspace is None
                    or args.url
                    or args.page
                    or args.candidate_id
                    or args.campaign_id
                ):
                    raise ScoutError("explicit_operational_inputs_required")
                validate_inputs(config, seeds)
            fixture_dir = getattr(args, "fixture_dir", None)
            if args.command == "demo":
                fixture_dir = Path(str(files(__package__).joinpath("demo")))
                seeds = load_seeds(fixture_dir / "seeds.json")
            allow_live = getattr(args, "allow_live", False)
            needs_retrieval = args.command in {"validate", "run"} or any(
                seed.get("kind", "page") == "page" and seed.get("approved")
                for seed in seeds
            )
            if needs_retrieval and not fixture_dir and not allow_live:
                raise ScoutError("live_access_requires_allow_live")
            fetcher = (
                FixtureFetcher(fixture_dir, config)
                if fixture_dir
                else Fetcher(
                    config,
                    allow_live=allow_live,
                    approved_domains=approved_seed_domains(seeds),
                )
            )
            engine = Engine(
                config, fetcher=fetcher, fixture_mode=fixture_dir is not None
            )
            campaign_id = engine.campaign(
                "run" if args.command == "demo" else args.command,
                seeds=seeds,
                candidate_id=args.candidate_id,
                campaign_id=args.campaign_id,
                operational=operational,
            )
            registry = Registry(config.path("database"), readonly=True)
            try:
                report = build_report(registry, config, campaign_id=campaign_id)
                paths = (
                    write_report(report, config)
                    if args.command in {"run", "demo"}
                    else []
                )
                _print(
                    {
                        "campaign_id": campaign_id,
                        "registry_totals": report["registry_totals"],
                        "reports": [str(path) for path in paths],
                        "workspace": str(config.workspace),
                        "campaign": report["campaign"],
                    }
                )
            finally:
                registry.close()
            return EXIT_CODES.get(report["campaign"]["status"], 1) if operational else 0
        writable = args.command in {"review", "classify"} or (
            args.command == "vacancies" and (args.retire_source or args.resolve_with)
        )
        registry = Registry(config.path("database"), readonly=not writable)
        try:
            if args.command == "review":
                with registry.campaign_lock():
                    registry.review(
                        args.candidate_id,
                        args.decision,
                        args.reviewer,
                        args.reason,
                        utc_now(),
                        exception=args.exception,
                        maximum_evidence_age_hours=config["maximum_evidence_age_hours"],
                    )
                _print(registry.get(args.candidate_id).to_dict())
            elif args.command == "classify":
                if not all(
                    value.strip()
                    for value in (
                        args.value,
                        args.provenance,
                        args.reviewer,
                        args.reason,
                    )
                ):
                    raise ScoutError("classification_review_provenance_required")
                with registry.campaign_lock(), registry.transaction():
                    candidate = registry.get(args.candidate_id)
                    evidence = {
                        "value": args.value,
                        "provenance": args.provenance,
                        "reviewer": args.reviewer,
                        "reason": args.reason,
                        "recorded_at_utc": utc_stamp(utc_now()),
                    }
                    candidate.classifications[args.field] = evidence
                    if args.field != "duplicate_review":
                        setattr(candidate, args.field, args.value)
                    # Classification changes invalidate an old approval rationale until reevaluation.
                    candidate.latest_evaluation = {}
                    candidate.quality_score = None
                    candidate.recommendation = "UNSCORED"
                    registry._save(candidate)
                    registry.connection.execute(
                        "INSERT OR IGNORE INTO decisions VALUES(?,?)",
                        (
                            stable_id(args.candidate_id, evidence),
                            json.dumps(
                                {
                                    "candidate_id": args.candidate_id,
                                    "field": args.field,
                                    **evidence,
                                },
                                sort_keys=True,
                            ),
                        ),
                    )
                _print(candidate.to_dict())
            elif args.command == "vacancies":
                if writable:
                    with registry.campaign_lock():
                        if not args.reviewer or not args.reason:
                            raise ScoutError("reviewer_and_reason_required")
                        if args.retire_source:
                            source = next(
                                (
                                    source
                                    for source in active_sources(
                                        config.path("source_registry"),
                                        include_disabled=True,
                                    )
                                    if source["id"] == args.retire_source
                                ),
                                None,
                            )
                            if source is None:
                                raise ScoutError("original_source_not_found")
                            registry.retirement(
                                source,
                                args.kind,
                                args.reason,
                                args.reviewer,
                                utc_now(),
                                exception=args.exception,
                                requirements=args.requirements,
                            )
                        if args.resolve_with:
                            if not args.vacancy_id:
                                raise ScoutError("vacancy_id_required")
                            registry.resolve_vacancy(
                                args.vacancy_id,
                                args.resolve_with,
                                args.reviewer,
                                args.reason,
                                utc_now(),
                            )
                _print(vacancy_proposals(registry.vacancies(), registry.candidates()))
            elif args.command == "export":
                body = export_candidates(registry.candidates(), args.format)
                if args.output:
                    path = protect_output(args.output, config)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(body, encoding="utf-8")
                else:
                    print(body, end="")
            elif args.command == "recommend":
                if args.limit < 1:
                    raise ScoutError("invalid_recommendation_limit")
                _print(
                    [
                        candidate.to_dict()
                        for candidate in ranked_candidates(
                            registry.candidates(), limit=args.limit
                        )
                    ]
                )
            elif args.command == "report":
                historical = None
                if args.historical_measurements:
                    if (
                        args.historical_measurements.stat().st_size
                        > config["max_response_bytes"]
                    ):
                        raise ScoutError("historical_measurement_file_limit")
                    historical = json.loads(
                        args.historical_measurements.read_text(encoding="utf-8")
                    )
                report = build_report(
                    registry,
                    config,
                    campaign_id=args.campaign_id,
                    historical=historical,
                )
                _print(
                    {"reports": [str(path) for path in write_report(report, config)]}
                )
            elif args.candidate_id:
                candidate = registry.get(args.candidate_id)
                _print(
                    {
                        "candidate": candidate.to_dict(),
                        "observations": registry.history(args.candidate_id),
                    }
                )
            else:
                report = build_report(registry, config)
                _print(
                    {
                        "registry_totals": report["registry_totals"],
                        "campaign": report["campaign"],
                    }
                )
        finally:
            registry.close()
        return 0
    except (ScoutError, OSError, ValueError, sqlite3.Error):
        error = sys.exception()
        code = (
            error.code
            if isinstance(error, ScoutError)
            else "scout_input_or_storage_error"
        )
        print(json.dumps({"error": code}), file=sys.stderr)
        return (
            75
            if code == "campaign_already_running"
            and getattr(args, "operational", False)
            else 1
        )
