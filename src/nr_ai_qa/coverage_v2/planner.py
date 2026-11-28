"""Build deterministic plans from coverage gaps without changing PuschCase."""

import json
from hashlib import sha256
from itertools import combinations

from nr_ai_qa.coverage_v2.combinatorial import generate_covering_rows, to_cases, trusted_golden_rows
from nr_ai_qa.coverage_v2.domains import PRB_REPRESENTATIVES, THREE_WAY_DMRS, THREE_WAY_MCS, THREE_WAY_PRB
from nr_ai_qa.coverage_v2.models import CoverageGain
from nr_ai_qa.coverage_v2.partitions import build_case, generate_parameter_cases
from nr_ai_qa.coverage_v2.rule_generator import generate_rule_cases, search_rule_candidates
from nr_ai_qa.coverage_v2.fault_model import FAULT_MODELS
from nr_ai_qa.qa.pusch_oracle import validate_case
from nr_ai_qa.qa.oracle import mcs_parameters, scheduled_tbs
import math


def _json(case) -> dict:
    return case.model_dump(mode="json")


def _signature(case: dict) -> str:
    fields = {k: v for k, v in case.items() if k not in {"case_id", "seed", "risk_tags"}}
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def candidate_obligations(case: dict) -> list[str]:
    result = []
    test_type = case["test_type"]
    if test_type in {"dmrs_fault", "noise_fault", "config_contract", "iq_contract"}:
        fault_ids = {"dmrs_fault": "F01-DMRS-MISMATCH", "noise_fault": "F02-NOISE-VARIANCE-BIAS",
                     "config_contract": "F03-INVALID-TBS", "iq_contract": "F04-INVALID-IQ-SHAPE"}
        return [fault_ids[test_type]]
    for mcs in range(10):
        if case["mcs"] == mcs:
            result.append(f"MCS-VALUES-{mcs}")
    for prb in PRB_REPRESENTATIVES:
        if case["num_prbs"] == prb:
            result.append(f"PRB-PARTITIONS-{prb}")
    dmrs = case["dmrs_config"]["scrambling_id"]
    result.append(f"DMRS-SCRAMBLING-ID-{dmrs}")
    result.append(f"RX-ANTENNAS-{case['num_rx_ant']}")
    for a, b in combinations(("mcs", "num_prbs", "dmrs_id", "num_rx_ant"), 2):
        values = {"mcs": case["mcs"], "num_prbs": case["num_prbs"],
                  "dmrs_id": dmrs, "num_rx_ant": case["num_rx_ant"]}
        allowed = {"mcs": [0, 2, 4, 9], "num_prbs": list(PRB_REPRESENTATIVES),
                   "dmrs_id": [41, 42], "num_rx_ant": [1, 2]}
        if values[a] in allowed[a] and values[b] in allowed[b]:
            result.append(f"PAIR-{a}-{values[a]}__{b}-{values[b]}")
    if case["mcs"] in THREE_WAY_MCS and case["num_prbs"] in THREE_WAY_PRB and dmrs in THREE_WAY_DMRS:
        result.append(f"TRIPLE-{case['mcs']}-{case['num_prbs']}-{dmrs}")
    qm, rate = mcs_parameters(case["mcs"])
    n_info = 132 * case["num_prbs"] * qm * rate
    if n_info <= 3824:
        branch = "SMALL_TBS"
    else:
        quantum = 2 ** (math.floor(math.log2(n_info - 24)) - 5)
        n_prime = max(3840, quantum * math.floor((n_info - 24) / quantum + 0.5))
        branch = ("LARGE_LOW_RATE" if rate <= .25 else
                  "LARGE_HIGH_INFORMATION" if n_prime > 8424 else "LARGE_NORMAL_QUANTIZATION")
    rule_ids = {"SMALL_TBS": "RULE-TBS-SMALL", "LARGE_LOW_RATE": "RULE-TBS-LARGE-LOW-RATE",
                "LARGE_NORMAL_QUANTIZATION": "RULE-TBS-LARGE-NORMAL",
                "LARGE_HIGH_INFORMATION": "RULE-TBS-LARGE-HIGH-INFO"}
    result.append(rule_ids[branch])
    if n_info > 3824:
        result.append("RULE-TBS-QUANTIZATION")
    if test_type == "golden":
        result.extend(["ULSCH-TB-RECOVERY", "IO-INPUT-CONTRACT"])
    if n_info < 3824:
        result.append("RULE-NINFO-3824-BELOW")
    elif n_info > 3824:
        result.append("RULE-NINFO-3824-ABOVE")
    if test_type == "consistency":
        result.append("IO-FUSED-SEPARABLE")
    if test_type == "awgn":
        snr = case["snr_db"]
        result.append("AWGN-LOW" if snr <= -7 else "AWGN-HIGH" if snr >= -3 else "AWGN-TRANSITION")
    return result


def evaluate_candidate_coverage_gain(candidate: dict, uncovered: list[dict] | set[str]) -> dict:
    try:
        validated = validate_case(candidate)
    except Exception as exc:
        return CoverageGain(valid=False, target_obligations=[], predicted_new_obligations=[],
                            estimated_execution_cost=0, rejection_reason=f"INVALID_CASE: {type(exc).__name__}: {exc}").model_dump()
    eligible = {x["obligation_id"] for x in uncovered} if not isinstance(uncovered, set) else uncovered
    targets = candidate_obligations(validated.model_dump(mode="json"))
    predicted = sorted(set(targets) & eligible)
    return CoverageGain(valid=True, target_obligations=sorted(set(targets)),
                        predicted_new_obligations=predicted,
                        estimated_execution_cost=max(1.0, validated.num_transport_blocks * 0.7),
                        rejection_reason=None if predicted else "NO_MEASURABLE_GAIN").model_dump()


def _fault_cases() -> list:
    return [build_case(case_id=f"V21-{f['fault_model_id']}", mcs=4, num_prbs=32,
                       test_type=f["test_type"], seed=5100 + i,
                       snr_db=20.0, samples=f["sample_count"],
                       requirement_ids=["SDK-PUSCH-IO"] if f["category"] == "SDK_INTERFACE_CONTRACT"
                       else ["MODEL-PUSCH-FAULTS"])
            for i, f in enumerate(FAULT_MODELS)]


def _awgn_cases() -> list:
    return [build_case(case_id=f"V21-AWGN-{label}", mcs=4, num_prbs=32,
                       test_type="awgn", seed=6100 + index, snr_db=snr, samples=64,
                       requirement_ids=["MODEL-PUSCH-AWGN"])
            for index, (label, snr) in enumerate((("LOW", -7.0), ("TRANSITION", -5.5), ("HIGH", -3.0)))]


def generate_cases(strategy: str = "all", *, seed: int = 0, max_cases: int = 45) -> dict:
    if strategy not in {"RULE", "PARAMETER", "PAIRWISE", "THREE_WAY", "FAULT", "ALL"}:
        raise ValueError("Unknown strategy")
    raw = []
    if strategy in {"RULE", "ALL"}:
        raw.extend(_json(c) for c in generate_rule_cases())
    if strategy in {"PARAMETER", "ALL"}:
        raw.extend(_json(c) for c in generate_parameter_cases())
    if strategy in {"PAIRWISE", "ALL", "THREE_WAY"}:
        strength = 3 if strategy == "THREE_WAY" else 2
        raw.extend(_json(c) for c in to_cases(generate_covering_rows(
            strength=strength, seed=seed, initial_rows=trusted_golden_rows())))
        if strategy == "ALL":
            rows3 = generate_covering_rows(strength=3, seed=seed, initial_rows=trusted_golden_rows())
            for case in to_cases(rows3, seed=seed + 5000):
                raw.append(_json(case) | {"case_id": "V21-THREE-" + case.case_id.rsplit("-", 1)[-1]})
    if strategy in {"FAULT", "ALL"}:
        raw.extend(_json(c) for c in _fault_cases())
    if strategy == "ALL":
        raw.extend(_json(c) for c in _awgn_cases())
    unique = {}
    for case in raw:
        unique.setdefault(_signature(case), case)
    cases = list(unique.values())
    uncovered = {"MCS-VALUES-" + str(i) for i in range(10)}
    uncovered |= {f"PRB-PARTITIONS-{v}" for v in PRB_REPRESENTATIVES}
    uncovered |= {f"DMRS-SCRAMBLING-ID-{v}" for v in (41, 42)}
    uncovered |= {f"RX-ANTENNAS-{v}" for v in (1, 2)}
    plans = []
    seen = set()
    for index, case in enumerate(cases):
        gain = evaluate_candidate_coverage_gain(case, uncovered)
        targets = gain["target_obligations"]
        new = sorted(set(targets) - seen)
        gain_kind = "NO_MEASURABLE_GAIN" if not new else "PARAMETER_COVERAGE_GAIN" if any(x.startswith(("MCS", "PRB", "DMRS", "RX")) for x in new) else "COMBINATION_GAIN"
        seen.update(new)
        plans.append({"case_id": case["case_id"], "input_path": f"cases/{case['case_id']}/input.json",
                      "input": case, "target_obligation_ids": targets,
                      "expected_coverage_gain": gain_kind, "predicted_new_obligations": new,
                      "estimated_execution_cost": gain["estimated_execution_cost"],
                      "static_validity": "STATIC_VALID" if gain["valid"] else "STATIC_INVALID",
                      "rejection_reason": gain["rejection_reason"]})
    def selection_priority(item):
        case = item["input"]
        cid = item["case_id"]
        if case["test_type"] in {"dmrs_fault", "noise_fault", "config_contract", "iq_contract"}:
            return (0, cid)
        rule_case_ids = {"V21-SMALL_TBS", "V21-LARGE_HIGH_INFORMATION", "V21-LARGE_LOW_RATE",
                         "V21-LARGE_NORMAL_QUANTIZATION", "V21-TBS-QUANTIZATION",
                         "V21-N_INFO_3824_BELOW", "V21-N_INFO_3824_ABOVE"}
        if cid in rule_case_ids:
            return (1, cid)
        if case["test_type"] == "awgn":
            return (2, cid)
        if cid.startswith("V21-THREE-"):
            return (3, cid)
        if cid.startswith("V21-2WAY-"):
            return (4, cid)
        return (5, cid)
    plans.sort(key=selection_priority)
    # Assign generation sequence after deterministic risk ordering.
    for index, item in enumerate(plans):
        item["plan_order"] = index
    selected = plans[:max_cases]
    return {"strategy": strategy, "seed": seed, "case_count": len(selected),
            "candidate_count": len(plans), "budget_max_cases": max_cases,
            "remaining_planned_cases": max(0, len(plans) - len(selected)),
            "model_sha256": None, "cases": selected,
            "rule_candidates": search_rule_candidates() if strategy in {"RULE", "ALL"} else []}
