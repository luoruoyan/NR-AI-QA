"""Separate planned, exercised and verified coverage denominators."""

from collections import defaultdict

from nr_ai_qa.coverage_v2.models import CoverageType, ObligationState
from nr_ai_qa.coverage_v2.obligations import classify_obligation

CATEGORIES = [x.value for x in CoverageType]
EXCLUDED_STATES = {ObligationState.OUT_OF_SCOPE.value, ObligationState.PENDING_SPEC_REVIEW.value}


def summarize_coverage(obligations: list[dict], evidence_by_obligation: dict[str, list[dict]] | None = None,
                       blocked: dict[str, str] | None = None,
                       planned_obligations: set[str] | None = None) -> dict:
    evidence_by_obligation = evidence_by_obligation or {}
    blocked = blocked or {}
    output = {}
    for category in CATEGORIES:
        rows = [o for o in obligations if o["coverage_type"] == category and o.get("status") not in EXCLUDED_STATES]
        counts = {"NOT_EXERCISED": 0, "EXERCISED_UNQUALIFIED": 0, "VERIFIED_PASS": 0,
                  "VERIFIED_FAIL": 0, "INCONCLUSIVE": 0, "BLOCKED": 0,
                  "PENDING_SPEC_REVIEW": 0, "OUT_OF_SCOPE": 0}
        exercised = verified = passed = failed = 0
        gaps = []
        for obligation in rows:
            oid = obligation["obligation_id"]
            result = classify_obligation(evidence_by_obligation.get(oid, []), blocked.get(oid))
            state = result["state"]
            counts[state] += 1
            exercised += int(result.get("exercised", False))
            verified += int(state in {"VERIFIED_PASS", "VERIFIED_FAIL"})
            passed += int(state == "VERIFIED_PASS")
            failed += int(state == "VERIFIED_FAIL")
            if state != "VERIFIED_PASS":
                gaps.append(oid)
        denominator = len(rows)
        planned = sum(o["obligation_id"] in (planned_obligations or set()) for o in rows)
        output[category] = {
            "target_count": denominator, "exercised_count": exercised,
            "verified_pass_count": passed, "verified_fail_count": failed,
            "inconclusive_count": counts["INCONCLUSIVE"], "blocked_count": counts["BLOCKED"],
            "unqualified_count": counts["EXERCISED_UNQUALIFIED"], "not_exercised_count": counts["NOT_EXERCISED"],
            "planned_count": planned,
            "planned_coverage": planned / denominator if denominator else None,
            "exercised_coverage": exercised / denominator if denominator else None,
            "verified_coverage": passed / denominator if denominator else None,
            "state_counts": counts, "unsatisfied_obligation_ids": gaps,
            "denominator_definition": f"Applicable {category} obligation targets in pusch_v2_1.yaml after explicit pending/out-of-scope exclusion",
        }
    return {"coverage_scope": "Declared V2.1 PUSCH test domain only; not complete 5G NR PUSCH conformance.",
            "categories": output}
