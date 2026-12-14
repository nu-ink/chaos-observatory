"""Measured components, explicit unknowns, and mandatory recommendation gates."""

from urllib.parse import urlsplit

from .deduplication import canonical_url, overlap
from .diversity import contribution
from .models import SCORING_VERSION
from .probation import assess_probation


def evaluate(
    candidate,
    history,
    documents,
    index,
    production_urls,
    composition,
    config,
    now,
    *,
    candidate_domains=None,
    aliases=None,
) -> dict:
    measured = candidate.latest_validation
    own = documents
    fingerprints = {row["fingerprint"] for row in own if row.get("fingerprint")}
    duplication = overlap(candidate.candidate_id, fingerprints, index)
    exact = (
        candidate.canonical_feed_url in production_urls
        or measured.get("resolved_feed_url") in production_urls
    )
    equivalent = set()
    for url in (candidate.canonical_feed_url, measured.get("resolved_feed_url")):
        equivalent.update((aliases or {}).get(url, set()) - {candidate.candidate_id})
    suspected = (duplication["maximum_overlap"] or 0) >= config["overlap_threshold"]
    reviewed = (
        candidate.classifications.get("duplicate_review", {}).get("value")
        == "distinct_feed"
    )
    unresolved = suspected and not reviewed
    production_domains = {
        urlsplit(canonical_url(url)).hostname for url in production_urls
    }
    reasons = []
    if exact:
        reasons.append("exact_production_feed_duplicate")
    if unresolved:
        reasons.append("unresolved_content_overlap")
    if equivalent:
        reasons.append("equivalent_candidate_feed_url")
    same_domain = [
        identifier
        for identifier in duplication["matching_candidates"]
        if (candidate_domains or {}).get(identifier) == candidate.publisher_domain
    ]
    cross_domain = [
        identifier
        for identifier in duplication["matching_candidates"]
        if (candidate_domains or {}).get(identifier)
        not in {None, candidate.publisher_domain}
    ]
    if same_domain:
        reasons.append("possible_duplicate_publisher_feed")
    if cross_domain:
        reasons.append("possible_syndication_indicator")
    if candidate.publisher_domain in production_domains:
        reasons.append("existing_publisher_domain_advisory")
    if not measured.get("valid"):
        reasons.append("invalid_or_unverified_feed")
    live_history = [row for row in history if row["origin"] == "live"]
    probation = assess_probation(history, measured, config, now)
    novelty = (
        1 - duplication["overlapping_documents"] / len(fingerprints)
        if fingerprints
        else None
    )
    count = measured.get("document_count", 0)
    unique_fraction = (
        measured.get("unique_document_count", 0) / count if count else None
    )
    components = {
        "reliability": probation["daily_success_rate"],
        "metadata": (
            sum(
                bool(measured.get(key))
                for key in (
                    "feed_title",
                    "feed_description",
                    "publisher_name",
                    "language",
                )
            )
            / 4
            if measured.get("valid")
            else None
        ),
        "cleanliness": measured.get("content_quality"),
        "uniqueness": (
            unique_fraction * novelty
            if unique_fraction is not None and novelty is not None
            else None
        ),
        **contribution(candidate, composition, config["coverage_objectives"]),
        "identity": measured.get("identity_coverage"),
        "consistency": measured.get("publication_consistency"),
    }
    weights = config["weights"]
    completeness = (
        sum(weights[key] for key, value in components.items() if value is not None)
        / 100
    )
    mandatory_safe = (
        bool(measured.get("valid")) and not exact and not equivalent and not unresolved
    )
    if not fingerprints:
        reasons.append("missing_content_fingerprint_evidence")
    if completeness < config["minimum_evidence_completeness"]:
        reasons.append("insufficient_component_evidence")
    if not history or history[-1]["origin"] != "live":
        reasons.append("offline_or_missing_latest_observation")
    reasons.extend(probation["reason_codes"])
    ready = (
        mandatory_safe
        and probation["eligible"]
        and completeness >= config["minimum_evidence_completeness"]
        and bool(live_history)
        and history[-1]["origin"] == "live"
    )
    score = (
        round(
            sum(
                weights[key] * value
                for key, value in components.items()
                if value is not None
            ),
            6,
        )
        if ready
        else None
    )
    technical_keys = [key for key in components if key not in {"geographic", "topical"}]
    technical_known = sum(
        weights[key] for key in technical_keys if components[key] is not None
    )
    technical_denominator = sum(weights[key] for key in technical_keys)
    technical = (
        sum(
            weights[key] * components[key]
            for key in technical_keys
            if components[key] is not None
        )
        / technical_denominator
        * 100
        if technical_known and technical_denominator
        else None
    )
    diversity = (
        sum(weights[key] * components[key] for key in ("geographic", "topical"))
        / (weights["geographic"] + weights["topical"])
        * 100
        if all(components[key] is not None for key in ("geographic", "topical"))
        and weights["geographic"] + weights["topical"]
        else None
    )
    recommendation = "UNSCORED"
    if score is not None:
        recommendation = "NOT_RECOMMENDED"
        for key, label in (
            ("excellent", "EXCELLENT"),
            ("recommended", "RECOMMENDED"),
            ("extended", "EXTENDED_PROBATION"),
            ("investigate", "MANUAL_INVESTIGATION"),
        ):
            if score >= config["thresholds"][key]:
                recommendation = label
                break
    return {
        "scoring_version": SCORING_VERSION,
        "quality_score": score,
        "recommendation": recommendation,
        "components": {
            key: {
                "value": value,
                "weight": weights[key],
                "state": "measured" if value is not None else "unknown",
            }
            for key, value in components.items()
        },
        "technical_quality_score": (
            round(technical, 6) if technical is not None else None
        ),
        "technical_evidence_completeness": (
            technical_known / technical_denominator if technical_denominator else None
        ),
        "diversity_score": round(diversity, 6) if diversity is not None else None,
        "novelty_score": novelty,
        "evidence_completeness": completeness,
        "mandatory_safe": mandatory_safe,
        "operational_evidence": bool(live_history) and history[-1]["origin"] == "live",
        "duplicate_indicators": {
            "exact_production_feed": exact,
            "suspected_content_overlap": suspected,
            "human_resolved_overlap": reviewed,
            **duplication,
        },
        "probation": probation,
        "reason_codes": sorted(set(reasons)),
        "interpretation": "technical suitability and configured coverage, not factual accuracy or editorial credibility",
    }
