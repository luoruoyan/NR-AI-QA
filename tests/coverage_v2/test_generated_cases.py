from nr_ai_qa.coverage_v2.obligations import get_uncovered_obligations, load_obligations
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.planner import evaluate_candidate_coverage_gain
from nr_ai_qa.coverage_v2.cli import select_smoke_cases


def test_generated_case_is_strict_pusch_schema_and_has_deterministic_tbs():
    case = build_case(case_id="v21-test", mcs=4, num_prbs=32, dmrs_id=41, num_rx_ant=2)
    assert case.model_config["extra"] == "forbid"
    assert case.tb_size == 2536
    assert case.requirement_ids


def test_invalid_generated_candidate_is_rejected_without_schema_relaxation():
    case = build_case(case_id="v21-test", mcs=4, num_prbs=32).model_dump(mode="json")
    case["rv"] = 2
    result = evaluate_candidate_coverage_gain(case, set())
    assert result["valid"] is False
    assert result["rejection_reason"].startswith("INVALID_CASE:")


def test_gain_reports_actual_new_pair_and_deduplicates_known_targets():
    case = build_case(case_id="v21-test", mcs=4, num_prbs=32, dmrs_id=41, num_rx_ant=2).model_dump(mode="json")
    ids = {"PAIR-mcs-4__num_prbs-32", "PAIR-mcs-4__num_rx_ant-2"}
    result = evaluate_candidate_coverage_gain(case, ids)
    assert result["valid"] is True
    assert set(result["predicted_new_obligations"]) == ids


def test_model_expands_pairwise_and_threeway_denominators():
    _, obligations = load_obligations(__import__("pathlib").Path("specs/coverage_models/pusch_v2_1.yaml"))
    assert sum(o.coverage_type.value == "PAIRWISE" for o in obligations) == 60
    assert sum(o.coverage_type.value == "THREE_WAY" for o in obligations) == 18


def test_uncovered_obligation_api_includes_missing_conditions():
    _, obligations = load_obligations(__import__("pathlib").Path("specs/coverage_models/pusch_v2_1.yaml"))
    result = get_uncovered_obligations(obligations)
    assert any(row["obligation_id"] == "RULE-TBS-SMALL" and "missing_condition" in row for row in result)


def test_smoke_selector_keeps_both_3824_boundary_sides_and_rule_representatives():
    ids = ["V21-SMALL_TBS", "V21-LARGE_HIGH_INFORMATION", "V21-LARGE_LOW_RATE",
           "V21-LARGE_NORMAL_QUANTIZATION",
           "V21-N_INFO_3824_BELOW", "V21-N_INFO_3824_ABOVE"]
    cases = [{"case_id": case_id, "input": {"test_type": "golden"}} for case_id in ids]
    selected = select_smoke_cases(cases)
    assert {case["case_id"] for case in selected} == set(ids)
