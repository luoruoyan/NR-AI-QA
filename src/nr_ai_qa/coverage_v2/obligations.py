"""Load and expand the auditable V2 obligation definitions."""

from pathlib import Path
from itertools import combinations, product

import yaml

from nr_ai_qa.coverage_v2.combinatorial import FACTOR_VALUES, THREE_WAY_SCOPE
from nr_ai_qa.coverage_v2.models import CoverageObligation, ObligationState
from nr_ai_qa.coverage_v2.partitions import parameter_targets


def load_obligations(path: Path) -> tuple[dict, list[CoverageObligation]]:
    model = yaml.safe_load(path.read_text(encoding="utf-8"))
    obligations = []
    for req in model["requirements"]:
        for target in req["targets"]:
            condition = target["condition"]
            kind = req["coverage_type"]
            expanded = []
            if kind == "PARAMETER":
                parameter = condition["parameter"]
                expanded = [(f"{target['id']}-{v}", condition | {"value": v}) for v in condition["values"]]
            elif kind == "PAIRWISE":
                factors = condition["factors"]
                expanded = [(f"PAIR-{a}-{av}__{b}-{bv}", {"factors": [a, b], "values": [av, bv]})
                            for a, b in combinations(factors, 2)
                            for av, bv in product(FACTOR_VALUES[a], FACTOR_VALUES[b])]
            elif kind == "THREE_WAY":
                names = condition["factors"]
                expanded = [(f"TRIPLE-{m}-{p}-{d}", {"factors": names, "values": [m, p, d]})
                            for m, p, d in product(THREE_WAY_SCOPE["mcs"], THREE_WAY_SCOPE["num_prbs"],
                                                   THREE_WAY_SCOPE["dmrs_id"])]
            elif kind == "RULE" and "branch" in condition:
                expanded = [(target["id"], condition)]
            elif kind == "RULE" and "regions" in condition:
                expanded = [(f"AWGN-{v}", {"region": v}) for v in condition["regions"]]
            elif kind == "FAULT_DETECTION":
                expanded = [(target["id"], condition)]
            else:
                expanded = [(target["id"], condition)]
            for oid, expanded_condition in expanded:
                status = ObligationState(req.get("status", "NOT_EXERCISED"))
                obligations.append(CoverageObligation(
                    obligation_id=oid, requirement_id=req["requirement_id"], category=req["category"],
                    specification=req["specification"], version=str(req["version"]), clause=req["clause"],
                    preconditions=list(req["preconditions"]), coverage_type=kind,
                    target_condition=expanded_condition, applicable_domain=req["applicable_domain"],
                    required_oracle_checks=list(target.get("required_oracle_checks", req["required_oracle_checks"])),
                    evidence_policy_id=target.get("evidence_policy_id", req["evidence_policy_id"]), priority=req["priority"],
                    status=status, pending_reason=req.get("pending_reason"),
                ))
    return model, obligations


def classify_obligation(evidence: list[dict], blocked_reason: str | None = None) -> dict:
    if blocked_reason:
        return {"state": ObligationState.BLOCKED.value, "exercised": False, "verified": False,
                "reason": blocked_reason}
    exercised_rows = [r for r in evidence if r.get("exercised")]
    if not exercised_rows:
        return {"state": ObligationState.NOT_EXERCISED.value, "exercised": False, "verified": False}
    if any(r.get("inconclusive") for r in exercised_rows):
        return {"state": ObligationState.INCONCLUSIVE.value, "exercised": True, "verified": False}
    qualified = [r for r in exercised_rows if r.get("verified")]
    if not qualified:
        return {"state": ObligationState.EXERCISED_UNQUALIFIED.value, "exercised": True, "verified": False}
    if any(r.get("passed") is False for r in qualified):
        return {"state": ObligationState.VERIFIED_FAIL.value, "exercised": True, "verified": True}
    return {"state": ObligationState.VERIFIED_PASS.value, "exercised": True, "verified": True}


def get_uncovered_obligations(obligations: list[CoverageObligation], *, evidence: dict | None = None) -> list[dict]:
    evidence = evidence or {}
    result = []
    for obligation in obligations:
        classified = classify_obligation(evidence.get(obligation.obligation_id, []),
                                         blocked_reason=obligation.pending_reason if obligation.status == ObligationState.PENDING_SPEC_REVIEW else None)
        if classified["state"] not in {ObligationState.VERIFIED_PASS.value, ObligationState.OUT_OF_SCOPE.value}:
            result.append({"obligation_id": obligation.obligation_id,
                           "requirement_id": obligation.requirement_id,
                           "missing_condition": obligation.target_condition,
                           "legal_parameter_domain": obligation.applicable_domain,
                           "required_oracle": obligation.required_oracle_checks,
                           "risk_priority": obligation.priority,
                           "eligible_parent_cases": [], "state": classified["state"]})
    return result
