"""Longitudinal gates use observed dates, never repeated campaign counts alone."""

from datetime import timedelta

from .models import parse_stamp


def assess_probation(history: list[dict], validation: dict, config, now) -> dict:
    limits = config["probation"]
    daily = {}
    future = False
    for observation in history:
        if observation["origin"] != "live":
            continue
        at = parse_stamp(observation["checked_at_utc"])
        if at > now:
            future = True
            continue
        bucket = daily.setdefault(at.date(), {"at": at, "success": True})
        bucket["at"] = min(bucket["at"], at)
        bucket["success"] = bucket["success"] and observation["success"]
    independent = []
    for bucket in sorted(daily.values(), key=lambda value: value["at"]):
        if not independent or bucket["at"] - independent[-1]["at"] >= timedelta(
            hours=limits["minimum_interval_hours"]
        ):
            independent.append(bucket)
    span = (
        (independent[-1]["at"] - independent[0]["at"]).total_seconds() / 86400
        if independent
        else 0
    )
    success_rate = (
        sum(bucket["success"] for bucket in daily.values()) / len(daily)
        if daily
        else None
    )
    reasons = []
    if future:
        reasons.append("future_observation_evidence")
    if len(independent) < limits["minimum_observations"]:
        reasons.append("insufficient_independent_observations")
    if len(daily) < limits["minimum_distinct_dates"]:
        reasons.append("insufficient_observation_dates")
    if span < limits["days"]:
        reasons.append("probation_period_incomplete")
    latest = max(
        (
            parse_stamp(row["checked_at_utc"])
            for row in history
            if row["origin"] == "live"
        ),
        default=None,
    )
    if latest is None or now - latest > timedelta(
        hours=config["maximum_evidence_age_hours"]
    ):
        reasons.append("stale_or_missing_retrieval_evidence")
    if success_rate is None or success_rate < limits["minimum_success_rate"]:
        reasons.append("insufficient_reliability")
    for field, threshold in (
        ("identity_coverage", "minimum_identity_coverage"),
        ("timestamp_coverage", "minimum_timestamp_coverage"),
    ):
        measured = validation.get(field)
        if measured is None or measured < limits[threshold]:
            reasons.append("insufficient_" + field)
    return {
        "eligible": not reasons,
        "independent_observations": len(independent),
        "distinct_observation_dates": len(daily),
        "observed_span_days": span,
        "daily_success_rate": success_rate,
        "reason_codes": reasons,
    }
