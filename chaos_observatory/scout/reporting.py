"""Deterministic, redacted review artifacts and read-only exports."""

import csv
import html
import io
import json
from pathlib import Path

from .deduplication import redacted_url
from .diversity import active_sources, registry_composition
from .models import SCORING_VERSION, ScoutError
from .recommendations import ranked_candidates, vacancy_proposals

_URL_FIELDS = frozenset(
    {
        "seed",
        "feed_url",
        "canonical_feed_url",
        "discovery_seed",
        "resolved_feed_url",
        "article_url",
    }
)


def redact(value):
    if isinstance(value, dict):
        return {
            key: (
                redacted_url(item)
                if key in _URL_FIELDS and isinstance(item, str)
                else redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def build_report(registry, config, *, campaign_id=None, historical=None):
    candidates = registry.candidates()
    campaigns = registry.campaigns()
    selected = [
        row
        for row in campaigns
        if campaign_id is None or row["campaign_id"] == campaign_id
    ]
    if campaign_id is not None and not selected:
        raise ScoutError("campaign_not_found")
    campaign = (
        max(selected, key=lambda row: (row["started_at_utc"], row["campaign_id"]))
        if selected
        else None
    )
    sources = active_sources(config.path("source_registry"))
    composition = registry_composition(
        sources, config["coverage_objectives"], historical=historical
    )
    totals = {
        "candidates": len(candidates),
        "valid": sum(bool(row.latest_validation.get("valid")) for row in candidates),
        "duplicates": sum(
            bool(
                row.latest_evaluation.get("duplicate_indicators", {}).get(
                    "exact_production_feed"
                )
            )
            for row in candidates
        ),
        "suspected_duplicates": sum(
            bool(
                row.latest_evaluation.get("duplicate_indicators", {}).get(
                    "suspected_content_overlap"
                )
            )
            for row in candidates
        ),
        "rejected": sum(row.lifecycle_status == "REJECTED" for row in candidates),
        "in_probation": sum(row.lifecycle_status == "PROBATION" for row in candidates),
        "probation_completed": sum(
            bool(row.latest_evaluation.get("probation", {}).get("eligible"))
            for row in candidates
        ),
        "unscored": sum(row.quality_score is None for row in candidates),
        "retrieval_failures": sum(row.failed_checks for row in candidates),
    }
    return redact(
        {
            "schema_version": 1,
            "configuration_version": config["schema_version"],
            "scoring_version": SCORING_VERSION,
            "campaign_id": campaign["campaign_id"] if campaign else None,
            "execution_timestamp": (
                (campaign.get("completed_at_utc") or campaign["started_at_utc"])
                if campaign
                else None
            ),
            "campaign": campaign,
            "registry_totals": totals,
            "recommendations": [
                row.to_dict()
                for row in ranked_candidates(candidates, limit=len(candidates))
            ],
            "candidates": [row.to_dict() for row in candidates],
            "coverage": composition,
            "replacement_vacancies": vacancy_proposals(
                registry.vacancies(), candidates
            ),
            "limitations": [
                "Scores do not assess factual accuracy, neutrality or credibility.",
                "Offline fixtures cannot satisfy live probation.",
                "Source counts are not measured document or token volume.",
                "Approval never edits the production registry.",
                "Real live discovery and fourteen-day probation validation remain pending.",
            ],
        }
    )


def _cell(value):
    value = html.escape(str(value) if value is not None else "unknown", quote=False)
    for character in ("\\", "`", "[", "]", "|", "*"):
        value = value.replace(character, "\\" + character)
    return " ".join(value.splitlines())


def markdown(report):
    lines = [
        "# The Scout — review report",
        "",
        f"Campaign: {_cell(report['campaign_id'])}",
        f"Execution timestamp: {_cell(report['execution_timestamp'])}",
        f"Configuration/scoring: {report['configuration_version']} / {report['scoring_version']}",
        "",
        "## Campaign and registry totals",
        "",
    ]
    if report["campaign"]:
        lines.append("Campaign status: " + report["campaign"]["status"])
        lines.append(
            "Campaign counters: `"
            + _cell(json.dumps(report["campaign"].get("summary", {}), sort_keys=True))
            + "`"
        )
    lines.extend(
        [
            "Registry totals: `"
            + json.dumps(report["registry_totals"], sort_keys=True)
            + "`",
            "",
            "## Candidate evidence",
            "",
            "| ID / publisher | Feed / classification | Quality / reliability | Status / rationale |",
            "| --- | --- | --- | --- |",
        ]
    )
    for candidate in report["candidates"]:
        evaluation = candidate["latest_evaluation"]
        reliability = evaluation.get("probation", {}).get("daily_success_rate")
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in (
                    candidate["candidate_id"]
                    + " / "
                    + (candidate["publisher_name"] or candidate["publisher_domain"]),
                    f"{candidate['feed_url']} / {candidate['category']} / {candidate['region']} / {candidate['language']}",
                    f"{candidate['quality_score']} / {reliability}",
                    f"{candidate['lifecycle_status']} / {candidate['recommendation']} / {', '.join(candidate['reason_codes'])}",
                )
            )
            + " |"
        )
        if evaluation:
            lines.extend(
                [
                    "",
                    "Component evidence: `"
                    + _cell(json.dumps(evaluation, sort_keys=True))
                    + "`",
                    "",
                ]
            )
    lines.extend(
        [
            "",
            "## Coverage and vacancies",
            "",
            "Registry composition (not volume): `"
            + _cell(json.dumps(report["coverage"], sort_keys=True))
            + "`",
            "",
            "Vacancies: `"
            + _cell(json.dumps(report["replacement_vacancies"], sort_keys=True))
            + "`",
            "",
            "## Limits",
            "",
        ]
    )
    lines.extend("- " + value for value in report["limitations"])
    return "\n".join(lines) + "\n"


def protect_output(path: Path, config):
    path = path.resolve()
    if path == config.path("source_registry"):
        raise ScoutError("production_registry_is_read_only")
    for root in (
        config.workspace / "data",
        config.workspace / "reports",
        config.workspace / "storage",
        config.workspace / "ingest",
    ):
        if path.is_relative_to(root) and not (
            path.is_relative_to(config.workspace / "data/scout")
            or path.is_relative_to(config.workspace / "reports/scout")
        ):
            raise ScoutError("protected_operational_output_path")
    return path


def write_report(report, config):
    directory = protect_output(config.path("reports"), config)
    directory.mkdir(parents=True, exist_ok=True)
    identifier = report["campaign_id"] or "registry"
    # The identifier comes from a validated persisted campaign; still constrain paths.
    from .models import stable_id

    basename = "scout-" + stable_id(identifier)
    paths = [directory / (basename + suffix) for suffix in (".json", ".md")]
    for path, body in zip(
        paths,
        (
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            markdown(report),
        ),
        strict=True,
    ):
        path.write_text(body, encoding="utf-8")
    return paths


def export_candidates(candidates, format="json"):
    records = redact([candidate.to_dict() for candidate in candidates])
    if format == "json":
        return json.dumps(records, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    fields = [
        "candidate_id",
        "publisher_name",
        "publisher_domain",
        "feed_url",
        "category",
        "region",
        "language",
        "quality_score",
        "evidence_completeness",
        "recommendation",
        "lifecycle_status",
        "reason_codes",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for record in records:
        # Prevent spreadsheet formula execution in human review exports.
        row = {
            key: (
                json.dumps(record[key])
                if isinstance(record[key], list)
                else record[key]
            )
            for key in fields
        }
        row = {
            key: (
                "'" + value
                if isinstance(value, str)
                and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                else value
            )
            for key, value in row.items()
        }
        writer.writerow(row)
    return output.getvalue()
