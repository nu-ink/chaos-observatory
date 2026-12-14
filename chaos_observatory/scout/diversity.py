"""Registry composition and separately supplied volume concentration."""

import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .deduplication import canonical_url
from .models import ScoutError, parse_stamp


def active_sources(path: Path, *, include_disabled=False) -> list[dict]:
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict) or not isinstance(
        content.get("sources", []), list
    ):
        raise ScoutError("invalid_production_registry")
    return [
        row
        for row in content.get("sources", [])
        if include_disabled
        or row.get("enabled", content.get("defaults", {}).get("enabled", True))
    ]


def existing_feed_urls(sources: list[dict]) -> set[str]:
    urls = set()
    for source in sources:
        for feed in source.get("feeds", []):
            if feed.get("enabled", True):
                urls.add(canonical_url(feed["url"]))
    return urls


def concentration(counts: dict) -> dict:
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in counts.values()
    ):
        raise ScoutError("invalid_concentration_measurements")
    total = sum(counts.values())
    shares = (
        {key: value / total for key, value in sorted(counts.items()) if value > 0}
        if total
        else {}
    )
    hhi = sum(value * value for value in shares.values())
    return {
        "total": total,
        "shares": shares,
        "hhi_fraction": hhi if total else None,
        "effective_sources": 1 / hhi if hhi else None,
        "shannon_entropy_nats": (
            -sum(value * math.log(value) for value in shares.values())
            if total
            else None
        ),
    }


def registry_composition(
    sources: list[dict], objectives: dict, *, historical=None
) -> dict:
    dimensions = {
        name: Counter()
        for name in (
            "publisher",
            "ownership_group",
            "domain",
            "region",
            "country",
            "language",
            "category",
            "subcategory",
        )
    }
    missing = Counter()
    for source in sources:
        for name in dimensions:
            if name == "domain":
                domains = {
                    urlsplit(canonical_url(feed["url"])).hostname
                    for feed in source.get("feeds", [])
                    if feed.get("enabled", True)
                }
                dimensions[name].update(domains)
                missing[name] += int(not domains)
            else:
                value = source.get("publisher_name" if name == "publisher" else name)
                if value:
                    dimensions[name][value] += 1
                else:
                    missing[name] += 1
    result = {
        "basis": "active registry source counts; domain membership is per source, not document volume",
        "active_source_count": len(sources),
        "dimensions": {
            name: {
                "counts": dict(sorted(counts.items())),
                "missing_sources": missing[name],
                "concentration_on_known_values": concentration(counts),
            }
            for name, counts in dimensions.items()
        },
        "gaps": {
            name: {
                value: max(0, target - dimensions[name][value])
                for value, target in sorted(targets.items())
            }
            for name, targets in objectives.items()
        },
        "historical_volume": None,
    }
    if historical is not None:
        if not historical.get("provenance") or not historical.get("observed_at_utc"):
            raise ScoutError("historical_measurement_provenance_required")
        parse_stamp(historical["observed_at_utc"])
        result["historical_volume"] = {
            "provenance": historical["provenance"],
            "observed_at_utc": historical["observed_at_utc"],
            "measurements": {
                name: concentration(values)
                for name, values in historical.get("measurements", {}).items()
                if name in {"documents", "tokens", "repeated_documents"}
            },
        }
    return result


def contribution(candidate, composition: dict, objectives: dict) -> dict:
    output = {}
    for dimension, component in (("region", "geographic"), ("category", "topical")):
        value = getattr(candidate, dimension)
        target = objectives[dimension].get(value) if value is not None else None
        count = composition["dimensions"][dimension]["counts"].get(value, 0)
        output[component] = (
            min(1, max(0, (target - count) / target)) if target else None
        )
    return output
