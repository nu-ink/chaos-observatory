"""Simulated history proves gates; it does not constitute live validation."""

import math
from datetime import timedelta

import pytest

from chaos_observatory.scout.config import Config
from chaos_observatory.scout.deduplication import overlap_index
from chaos_observatory.scout.diversity import concentration, registry_composition
from chaos_observatory.scout.models import ScoutError, utc_stamp
from chaos_observatory.scout.probation import assess_probation
from chaos_observatory.scout.recommendations import vacancy_proposals
from chaos_observatory.scout.scoring import evaluate
from chaos_observatory.scout.validation import inspect_feed


def history(clock, *, days=(0, 1, 2, 3, 4, 5, 6, 7, 8, 14), origin="live"):
    return [
        {
            "campaign_id": str(index),
            "checked_at_utc": utc_stamp(clock.now() + timedelta(days=day)),
            "success": True,
            "origin": origin,
        }
        for index, day in enumerate(days)
    ]


def scoring_inputs(discovered, response, config, clock):
    now = clock.now() + timedelta(days=14)
    observed = inspect_feed(response, config, now)
    discovered.latest_validation = observed
    documents = [
        {"candidate_id": discovered.candidate_id, **document}
        for document in observed["documents"]
    ]
    composition = registry_composition([], config["coverage_objectives"])
    return now, documents, composition


def test_default_probation_requires_real_observation_span_and_dates(
    config, clock, response
):
    measured = inspect_feed(response, config, clock.now())
    rapid = history(clock, days=[0] * 100)
    result = assess_probation(rapid, measured, config, clock.now() + timedelta(days=30))
    assert not result["eligible"] and result["independent_observations"] == 1
    assert "probation_period_incomplete" in result["reason_codes"]
    assert "stale_or_missing_retrieval_evidence" in result["reason_codes"]
    qualified = assess_probation(
        history(clock), measured, config, clock.now() + timedelta(days=14)
    )
    assert qualified["eligible"] and qualified["independent_observations"] == 10
    assert qualified["observed_span_days"] == 14


def test_success_spam_cannot_hide_failure_on_same_day(config, clock, response):
    records = history(clock)
    records.append({**records[0], "success": False})
    records.extend({**records[0], "success": True} for _ in range(100))
    result = assess_probation(
        records,
        inspect_feed(response, config, clock.now()),
        config,
        clock.now() + timedelta(days=14),
    )
    assert result["daily_success_rate"] == 0.9
    assert not result["eligible"]


def test_clock_skew_and_offline_observations_never_complete_probation(
    config, clock, response
):
    measured = inspect_feed(response, config, clock.now())
    result = assess_probation(history(clock), measured, config, clock.now())
    assert "future_observation_evidence" in result["reason_codes"]
    assert not assess_probation(
        history(clock, origin="offline_fixture"),
        measured,
        config,
        clock.now() + timedelta(days=14),
    )["eligible"]


def test_incomplete_component_evidence_is_unknown_not_success(
    discovered, response, config, clock
):
    now, documents, composition = scoring_inputs(discovered, response, config, clock)
    discovered.region = None
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        set(),
        composition,
        config,
        now,
    )
    assert result["components"]["geographic"] == {
        "value": None,
        "weight": 10,
        "state": "unknown",
    }
    # The configurable minimum is 90%; making another component unknown crosses it.
    discovered.latest_validation["publication_consistency"] = None
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        set(),
        composition,
        config,
        now,
    )
    assert result["quality_score"] is None and result["recommendation"] == "UNSCORED"


@pytest.mark.parametrize(
    "cleanliness,label",
    [
        (1, "EXCELLENT"),
        (0.9, "EXCELLENT"),
        (0.89, "RECOMMENDED"),
        (0.8, "RECOMMENDED"),
        (0.79, "EXTENDED_PROBATION"),
        (0.7, "EXTENDED_PROBATION"),
        (0.69, "MANUAL_INVESTIGATION"),
        (0.5, "MANUAL_INVESTIGATION"),
        (0.49, "NOT_RECOMMENDED"),
        (0, "NOT_RECOMMENDED"),
    ],
)
def test_score_thresholds_boundaries_and_explanations(
    discovered, response, config, clock, cleanliness, label
):
    weights = {key: 0 for key in config["weights"]}
    weights["cleanliness"] = 100
    config = Config({"weights": weights}, workspace=config.workspace)
    now, documents, composition = scoring_inputs(discovered, response, config, clock)
    discovered.latest_validation["content_quality"] = cleanliness
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        set(),
        composition,
        config,
        now,
    )
    assert result["recommendation"] == label
    assert result["quality_score"] == cleanliness * 100
    assert 0 <= result["quality_score"] <= 100
    assert result == evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        set(),
        composition,
        config,
        now,
    )
    assert result["components"]["cleanliness"]["weight"] == 100


def test_mandatory_duplicate_and_validity_gates_override_scores(
    discovered, response, config, clock
):
    now, documents, composition = scoring_inputs(discovered, response, config, clock)
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        {discovered.feed_url},
        composition,
        config,
        now,
    )
    assert not result["mandatory_safe"] and result["quality_score"] is None
    assert "exact_production_feed_duplicate" in result["reason_codes"]
    discovered.latest_validation["valid"] = False
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        set(),
        composition,
        config,
        now,
    )
    assert result["quality_score"] is None


def test_same_domain_alone_does_not_reject(discovered, response, config, clock):
    now, documents, composition = scoring_inputs(discovered, response, config, clock)
    result = evaluate(
        discovered,
        history(clock),
        documents,
        overlap_index(documents),
        {"https://public.example/another-feed"},
        composition,
        config,
        now,
    )
    assert result["mandatory_safe"]
    assert result["recommendation"] == "EXCELLENT"
    assert "existing_publisher_domain_advisory" in result["reason_codes"]


def test_overlap_requires_review_and_redirect_alias_is_a_critical_duplicate(
    discovered, response, config, clock
):
    now, documents, composition = scoring_inputs(discovered, response, config, clock)
    other = [{**row, "candidate_id": "other"} for row in documents]
    index = overlap_index(documents + other)
    result = evaluate(
        discovered,
        history(clock),
        documents,
        index,
        set(),
        composition,
        config,
        now,
        candidate_domains={"other": "other.example"},
    )
    assert (
        not result["mandatory_safe"]
        and "possible_syndication_indicator" in result["reason_codes"]
    )
    discovered.classifications["duplicate_review"] = {
        "value": "distinct_feed",
        "provenance": "manual research review",
    }
    result = evaluate(
        discovered, history(clock), documents, index, set(), composition, config, now
    )
    assert result["mandatory_safe"]
    result = evaluate(
        discovered,
        history(clock),
        documents,
        index,
        set(),
        composition,
        config,
        now,
        aliases={discovered.feed_url: {discovered.candidate_id, "other"}},
    )
    assert (
        not result["mandatory_safe"]
        and "equivalent_candidate_feed_url" in result["reason_codes"]
    )


def test_concentration_formulas_and_unknowns():
    result = concentration({"a": 1, "b": 1})
    assert result["hhi_fraction"] == 0.5 and result["effective_sources"] == 2
    assert result["shannon_entropy_nats"] == pytest.approx(math.log(2))
    assert concentration({})["hhi_fraction"] is None
    with pytest.raises(ScoutError):
        concentration({"bad": -1})


def test_registry_counts_are_not_invented_token_volumes(config):
    sources = [
        {"id": "a", "category": "news", "feeds": [{"url": "https://a.example/feed"}]},
        {"id": "b", "category": "news", "feeds": [{"url": "https://b.example/feed"}]},
    ]
    result = registry_composition(sources, {"region": {"missing": 2}, "category": {}})
    assert (
        result["historical_volume"] is None and result["gaps"]["region"]["missing"] == 2
    )
    assert result["dimensions"]["country"]["missing_sources"] == 2
    historical = {
        "provenance": "synthetic recorded counts",
        "observed_at_utc": "2026-12-01T00:00:00+00:00",
        "measurements": {"tokens": {"a": 100, "b": 300}, "documents": {"a": 1, "b": 1}},
    }
    result = registry_composition(
        sources, {"region": {}, "category": {}}, historical=historical
    )
    assert (
        result["historical_volume"]["measurements"]["tokens"]["hhi_fraction"] == 0.625
    )
    assert (
        result["historical_volume"]["measurements"]["documents"]["hhi_fraction"] == 0.5
    )


def qualify(registry, discovered, response, config, clock):
    measured = inspect_feed(response, config, clock.now())
    for index, day in enumerate((0, 1, 2, 3, 4, 5, 6, 7, 8, 14)):
        registry.record_observation(
            discovered.candidate_id,
            str(index),
            clock.now() + timedelta(days=day),
            measured,
            origin="live",
        )
    now = clock.now() + timedelta(days=14)
    value = registry.get(discovered.candidate_id)
    documents = registry.documents()
    evaluation = evaluate(
        value,
        registry.history(value.candidate_id),
        documents,
        overlap_index(documents),
        set(),
        registry_composition([], config["coverage_objectives"]),
        config,
        now,
    )
    registry.record_evaluation(value.candidate_id, "qualified", now, evaluation)
    return now


def test_only_explicit_human_review_approves(
    registry, discovered, response, config, clock
):
    now = qualify(registry, discovered, response, config, clock)
    assert registry.get(discovered.candidate_id).lifecycle_status == "RECOMMENDED"
    with pytest.raises(ScoutError, match="approval_requires_human_review"):
        registry.transition(discovered.candidate_id, "APPROVED", now, "automatic")
    with pytest.raises(ScoutError, match="reviewer_and_reason_required"):
        registry.review(discovered.candidate_id, "APPROVED", "", "reason", now)
    registry.review(
        discovered.candidate_id, "APPROVED", "reviewer", "evidence reviewed", now
    )
    assert registry.get(discovered.candidate_id).lifecycle_status == "APPROVED"
    assert (
        registry.connection.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1
    )


def test_approval_rechecks_evidence_age_at_review_time(
    registry, discovered, response, config, clock
):
    now = qualify(registry, discovered, response, config, clock)
    with pytest.raises(ScoutError, match="stale_retrieval_evidence"):
        registry.review(
            discovered.candidate_id,
            "APPROVED",
            "reviewer",
            "old evidence",
            now + timedelta(days=3),
        )
    assert registry.get(discovered.candidate_id).lifecycle_status == "RECOMMENDED"


@pytest.mark.parametrize("threshold", [2, 3])
def test_suspension_failure_threshold_is_configurable(
    registry, discovered, response, config, clock, threshold
):
    now = qualify(registry, discovered, response, config, clock)
    for index in range(threshold):
        registry.record_observation(
            discovered.candidate_id,
            f"failure-{index}",
            now + timedelta(days=index + 1),
            {"valid": False, "http_status": 503, "reason_codes": ["temporary_failure"]},
            origin="live",
            failure_threshold=threshold,
        )
        expected = "SUSPENDED" if index + 1 == threshold else "PROBATION"
        assert registry.get(discovered.candidate_id).lifecycle_status == expected


def test_new_failure_invalidates_a_previous_recommendation(
    registry, discovered, response, config, clock
):
    now = qualify(registry, discovered, response, config, clock)
    assert registry.get(discovered.candidate_id).lifecycle_status == "RECOMMENDED"
    registry.record_observation(
        discovered.candidate_id,
        "failed-after-qualification",
        now + timedelta(days=1),
        {"valid": False, "http_status": 503, "reason_codes": ["temporary_failure"]},
        origin="live",
    )
    value = registry.get(discovered.candidate_id)
    assert value.recommendation == "UNSCORED" and value.quality_score is None
    assert value.lifecycle_status == "PROBATION" and not value.latest_evaluation
    with pytest.raises(ScoutError, match="mandatory_approval_gate_failed"):
        registry.review(
            value.candidate_id,
            "APPROVED",
            "reviewer",
            "old score is stale",
            now + timedelta(days=1),
        )


def test_offline_fixture_approval_cannot_use_manual_exception(
    registry, discovered, response, config, clock
):
    measured = inspect_feed(response, config, clock.now())
    registry.record_observation(
        discovered.candidate_id,
        "fixture",
        clock.now(),
        measured,
        origin="offline_fixture",
    )
    value = registry.get(discovered.candidate_id)
    docs = registry.documents()
    assessment = evaluate(
        value,
        registry.history(value.candidate_id),
        docs,
        overlap_index(docs),
        set(),
        registry_composition([], config["coverage_objectives"]),
        config,
        clock.now(),
    )
    registry.record_evaluation(value.candidate_id, "fixture", clock.now(), assessment)
    with pytest.raises(ScoutError, match="mandatory_approval_gate_failed"):
        registry.review(
            value.candidate_id,
            "APPROVED",
            "human",
            "request",
            clock.now(),
            exception="not live evidence",
        )


@pytest.mark.parametrize(
    "kind,exception,created",
    [
        ("permanent", None, True),
        ("temporary", None, False),
        ("migration", None, False),
        ("experimental", None, False),
        ("duplicate_exception", "Equivalent duplicate removed", True),
    ],
)
def test_retirement_vacancy_policy(registry, clock, kind, exception, created):
    source = {
        "id": "original",
        "label": "Publisher",
        "category": "fixture-topic",
        "region": "fixture-region",
        "language": "en",
    }
    identifier = registry.retirement(
        source, kind, "documented reason", "reviewer", clock.now(), exception=exception
    )
    assert bool(identifier) is created
    if created:
        vacancy = registry.vacancies()[0]
        assert vacancy["original_source_id"] == "original"
        assert vacancy["resolution_status"] == ("EXEMPT" if exception else "OPEN")
        registry.retirement(
            source,
            kind,
            "documented reason",
            "reviewer",
            clock.now(),
            exception=exception,
        )
        assert len(registry.vacancies()) == 1


def test_vacancy_stays_open_without_qualified_replacement(registry, discovered, clock):
    identifier = registry.retirement(
        {"id": "original", "region": "fixture-region"},
        "permanent",
        "retired",
        "reviewer",
        clock.now(),
    )
    assert (
        vacancy_proposals(registry.vacancies(), registry.candidates())[0][
            "recommended_candidates"
        ]
        == []
    )
    with pytest.raises(
        ScoutError, match="replacement_requires_approved_nonduplicate_candidate"
    ):
        registry.resolve_vacancy(
            identifier, discovered.candidate_id, "reviewer", "replace", clock.now()
        )
    assert registry.vacancies()[0]["resolution_status"] == "OPEN"


def test_approved_replacement_must_match_coverage(
    registry, discovered, response, config, clock
):
    now = qualify(registry, discovered, response, config, clock)
    registry.review(discovered.candidate_id, "APPROVED", "reviewer", "qualified", now)
    identifier = registry.retirement(
        {"id": "original", "region": "other-region"},
        "permanent",
        "retired",
        "reviewer",
        now,
    )
    with pytest.raises(ScoutError, match="replacement_coverage_mismatch"):
        registry.resolve_vacancy(
            identifier, discovered.candidate_id, "reviewer", "replace", now
        )
    second = registry.retirement(
        {"id": "matched", "region": "fixture-region"},
        "permanent",
        "retired",
        "reviewer",
        now,
    )
    registry.resolve_vacancy(
        second, discovered.candidate_id, "reviewer", "preserve coverage", now
    )
    resolved = next(row for row in registry.vacancies() if row["vacancy_id"] == second)
    assert resolved["resolution_status"] == "RESOLVED"
