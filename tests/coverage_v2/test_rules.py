from nr_ai_qa.coverage_v2.rule_generator import classify_tbs_branch, search_rule_candidates


def test_current_scheduled_tbs_branches_are_found_in_declared_domain():
    rows = search_rule_candidates()
    branches = {row["expected_branch"] for row in rows}
    assert branches == {"SMALL_TBS", "LARGE_LOW_RATE", "LARGE_NORMAL_QUANTIZATION", "LARGE_HIGH_INFORMATION"}
    assert all(row["candidate_parameters"] and row["required_oracle"] for row in rows)


def test_small_and_large_tbs_decision_uses_actual_oracle_boundary():
    assert classify_tbs_branch(3824.0, 0.3) == "SMALL_TBS"
    assert classify_tbs_branch(3824.0001, 0.3).startswith("LARGE_")


def test_boundary_search_records_distance_without_claiming_exact_hit():
    rows = search_rule_candidates(boundary=3824.0)
    lower = next(row for row in rows if row["boundary_id"] == "N_INFO_3824_BELOW")
    upper = next(row for row in rows if row["boundary_id"] == "N_INFO_3824_ABOVE")
    assert lower["distance_to_boundary"] > 0
    assert upper["distance_to_boundary"] > 0
    assert lower["computed_n_info"] < 3824 < upper["computed_n_info"]
    assert lower["distance_to_boundary"] < 20
    assert upper["distance_to_boundary"] < 20


def test_unreachable_boundary_is_explicit():
    rows = search_rule_candidates(boundary=1e9)
    upper = next(row for row in rows if row["boundary_id"] == "N_INFO_3824_ABOVE")
    assert upper["expected_branch"] == "UNREACHABLE_IN_DECLARED_DOMAIN"
    assert upper["candidate_parameters"] is None
