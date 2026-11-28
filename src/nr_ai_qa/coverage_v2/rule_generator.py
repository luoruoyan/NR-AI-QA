"""Search the actual independent TBS decision conditions for legal cases."""

from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.qa.oracle import mcs_parameters, scheduled_tbs


def classify_tbs_branch(n_info: float, code_rate: float) -> str:
    if n_info <= 3824:
        return "SMALL_TBS"
    quantum = 2 ** (__import__("math").floor(__import__("math").log2(n_info - 24)) - 5)
    n_prime = max(3840, quantum * __import__("math").floor((n_info - 24) / quantum + 0.5))
    if code_rate <= 0.25:
        return "LARGE_LOW_RATE"
    if n_prime > 8424:
        return "LARGE_HIGH_INFORMATION"
    return "LARGE_NORMAL_QUANTIZATION"


def _candidate_rows():
    import math
    rows = []
    for mcs in range(10):
        q, rate = mcs_parameters(mcs)
        for prbs in range(1, 274):
            n_info = 132 * prbs * q * rate
            branch = classify_tbs_branch(n_info, rate)
            rows.append({"mcs": mcs, "num_prbs": prbs, "dmrs_id": 41, "num_rx_ant": 2,
                         "computed_n_info": n_info, "code_rate": rate,
                         "expected_tbs": scheduled_tbs(132 * prbs * q, rate),
                         "expected_branch": branch})
    return rows


def search_rule_candidates(boundary: float = 3824.0) -> list[dict]:
    rows = _candidate_rows()
    result = []
    branch_samples = {}
    for row in rows:
        branch_samples.setdefault(row["expected_branch"], row)
    for branch, row in sorted(branch_samples.items()):
        cid = f"V21-RULE-{branch}"
        result.append({"boundary_id": branch, "expected_branch": branch,
                       "candidate_parameters": {k: row[k] for k in ("mcs", "num_prbs", "dmrs_id", "num_rx_ant")},
                       "computed_n_info": row["computed_n_info"], "distance_to_boundary": None,
                       "expected_tbs": row["expected_tbs"], "required_oracle": "scheduled_tbs branch + SDK allocation agreement",
                       "specification_clause": "TS 38.214 V17.13.0 §5.1.3.2"})
    large_row = next((r for r in rows if r["computed_n_info"] > 3824), None)
    if large_row:
        result.append({"boundary_id": "TBS-QUANTIZATION", "expected_branch": large_row["expected_branch"],
                       "candidate_parameters": {k: large_row[k] for k in ("mcs", "num_prbs", "dmrs_id", "num_rx_ant")},
                       "computed_n_info": large_row["computed_n_info"], "distance_to_boundary": None,
                       "expected_tbs": large_row["expected_tbs"],
                       "required_oracle": "independent large-TBS quantization + SDK TBS agreement",
                       "specification_clause": "TS 38.214 V17.13.0 §5.1.3.2"})
    below = [r for r in rows if r["computed_n_info"] < boundary]
    above = [r for r in rows if r["computed_n_info"] > boundary]
    for name, candidates, selector in (
        ("N_INFO_3824_BELOW", below, min), ("N_INFO_3824_ABOVE", above, min),
    ):
        if not candidates:
            result.append({"boundary_id": name, "expected_branch": "UNREACHABLE_IN_DECLARED_DOMAIN",
                           "candidate_parameters": None, "computed_n_info": None,
                           "distance_to_boundary": None, "expected_tbs": None,
                           "required_oracle": "none", "specification_clause": "TS 38.214 V17.13.0 §5.1.3.2"})
            continue
        row = selector(candidates, key=lambda r: abs(r["computed_n_info"] - boundary))
        result.append({"boundary_id": name, "expected_branch": row["expected_branch"],
                       "candidate_parameters": {k: row[k] for k in ("mcs", "num_prbs", "dmrs_id", "num_rx_ant")},
                       "computed_n_info": row["computed_n_info"],
                       "distance_to_boundary": abs(row["computed_n_info"] - boundary),
                       "expected_tbs": row["expected_tbs"], "required_oracle": "independent TBS + SDK allocation agreement",
                       "specification_clause": "TS 38.214 V17.13.0 §5.1.3.2"})
    return result


def generate_rule_cases() -> list:
    cases = []
    for index, row in enumerate(search_rule_candidates()):
        params = row["candidate_parameters"]
        if not params:
            continue
        cases.append(build_case(case_id=f"V21-{row['boundary_id']}", mcs=params["mcs"],
                                num_prbs=params["num_prbs"], dmrs_id=params["dmrs_id"],
                                num_rx_ant=params["num_rx_ant"], seed=3100 + index))
    return cases
