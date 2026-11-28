"""Historical evidence integration tests are opt-in; never present as passed in portable CI."""
import pytest

HISTORICAL = {
    ('tests/ai/test_coverage.py', 'test_model_cannot_invent_coverage_or_requirements'),
    ('tests/ai/test_coverage.py', 'test_unexecuted_candidate_does_not_fill_the_scenario_gap'),
    ('tests/ai/test_coverage.py', 'test_verified_coverage_has_bounded_denominators_and_gap'),
    ('tests/ai/test_defect_analysis.py', 'test_known_evidence_retains_distinct_native_outcomes'),
    ('tests/ai/test_defect_analysis.py', 'test_model_cannot_escalate_or_invent_a_clause'),
    ('tests/ai/test_generation.py', 'test_generation_repairs_at_most_twice_and_does_not_fallback'),
    ('tests/ai/test_generation.py', 'test_live_model_sets_requirement_ids_once_and_keeps_parent_constraints'),
    ('tests/ai/test_regression.py', 'test_host_only_contract_is_not_reported_as_gpu_regression'),
    ('tests/ai/test_regression.py', 'test_mandatory_budget_shortfall_blocks'),
    ('tests/ai/test_regression.py', 'test_noise_regression_and_unknown_id'),
    ('tests/ai/test_regression.py', 'test_pusch_configuration_selects_matching_receiver_and_parameter_checks'),
    ('tests/ai/test_regression.py', 'test_regression_prioritizes_known_case_and_golden'),
    ('tests/ai/test_risk_analysis.py', 'test_risk_order_is_explainable_and_does_not_count_faults_as_bugs'),
    ('tests/ai/test_validation.py', 'test_invalid_and_oracle_override_are_rejected'),
    ('tests/ai/test_validation.py', 'test_pusch_budget_rejects_valid_but_large_case'),
    ('tests/ai/test_validation.py', 'test_semantic_duplicates_not_evaded_by_id_or_tags'),
    ('tests/ai/test_workflow.py', 'test_invalid_generation_stops_before_any_execution'),
    ('tests/ai/test_workflow.py', 'test_replay_workflow_is_repeatable_without_credentials'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_candidate_cannot_expand_domain_or_change_oracle'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_gaps_requalified_and_independent_predicate_coverage'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_mock_candidates_validate_and_duplicate_is_rejected'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_model_and_oracle_tampering_rejected'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_replay_uses_recorded_response_without_live_transport'),
    ('tests/coverage_v2/test_v22_planner.py', 'test_unknown_candidate_and_requirement_are_rejected'),
    ('tests/investigation/test_investigation.py', 'test_historical_classification_requires_observed_injection'),
}

def pytest_collection_modifyitems(items):
    for item in items:
        path = str(item.path)
        for filename, name in HISTORICAL:
            if path.endswith("/" + filename) and item.originalname == name:
                item.add_marker(pytest.mark.historical_evidence)
                break
