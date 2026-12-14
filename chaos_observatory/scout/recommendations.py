"""Read-only ranked proposals and vacancy matches; never edits production YAML."""


def ranked_candidates(candidates, *, limit=20):
    eligible = [
        candidate
        for candidate in candidates
        if candidate.recommendation in {"EXCELLENT", "RECOMMENDED"}
        and candidate.lifecycle_status in {"RECOMMENDED", "APPROVED"}
        and candidate.latest_evaluation.get("mandatory_safe")
    ]
    return sorted(
        eligible, key=lambda row: (-(row.quality_score or 0), row.candidate_id)
    )[:limit]


def vacancy_proposals(vacancies, candidates, *, limit=20):
    ranked = ranked_candidates(candidates, limit=len(candidates))
    result = []
    for vacancy in vacancies:
        proposals = []
        if vacancy["resolution_status"] == "OPEN":
            for candidate in ranked:
                if all(
                    value is None or getattr(candidate, key, None) == value
                    for key, value in vacancy["coverage_requirements"].items()
                ):
                    proposals.append(
                        {
                            "candidate_id": candidate.candidate_id,
                            "quality_score": candidate.quality_score,
                            "rationale": "meets recorded coverage requirements and mandatory recommendation gates",
                        }
                    )
        result.append({**vacancy, "recommended_candidates": proposals[:limit]})
    return result
