from nr_ai_qa.coverage_v2.detection_matrix import fault_detection_summary, qualify_detection
from nr_ai_qa.coverage_v2.fault_model import FAULT_MODELS


def _fault(test_type):
    return next(x for x in FAULT_MODELS if x["test_type"] == test_type)


def test_fault_id_without_observed_change_is_not_a_detection():
    row = {"case_id": "x", "fault_id": "F01-DMRS-MISMATCH",
           "test_parameters": {"test_type": "dmrs_fault"}, "actual_result": {}}
    result = qualify_detection(_fault("dmrs_fault"), row)
    assert result["qualification_status"] == "INCONCLUSIVE"
    assert result["injection_succeeded"] is False


def test_dmrs_fault_requires_clean_control_and_repeated_output_delta():
    row = {"case_id": "dmrs", "test_parameters": {"test_type": "dmrs_fault"},
           "actual_result": {"clean_input": {"dmrs_scrambling_id": 41},
                             "injected_input": {"dmrs_scrambling_id": 777},
                             "frames": [{"clean_pass": True, "detected": True, "iq_sha256": "x",
                                         "payload_difference": {"count": 1}}] * 8}}
    result = qualify_detection(_fault("dmrs_fault"), row)
    assert result["qualification_status"] == "QUALIFIED_DETECTION"
    assert result["detection_count"] == 8


def test_noise_llr_effect_does_not_claim_bler_regression():
    row = {"case_id": "noise", "test_parameters": {"test_type": "noise_fault"},
           "actual_result": {"clean_input": {"equalizer_noise_offset_db": 0},
                             "injected_input": {"equalizer_noise_offset_db": 36},
                             "frames": [{"clean_pass": True, "detected": True, "iq_sha256": "a" * 64,
                                         "llr_difference": {"comparable": True, "fraction_changed": 0.5},
                                         "clean_repeat_llr_difference": {"comparable": True, "fraction_changed": 0.0},
                                         "measured_noise_delta_db": [36.0]}] * 8,
                             "bler_inference": "INCONCLUSIVE"}}
    result = qualify_detection(_fault("noise_fault"), row)
    assert result["qualification_status"] == "QUALIFIED_DETECTION"
    assert "bler" not in result


def test_unsuccessful_or_undetected_fault_is_not_in_mutation_denominator():
    rows = [{"case_id": "not-injected", "test_parameters": {"test_type": "dmrs_fault"},
             "actual_result": {"frames": []}}]
    result = fault_detection_summary(rows)
    assert result["fault_detection_rate"]["denominator"] == 0


def test_invalid_input_contract_is_explicitly_not_a_gpu_fault():
    fault = next(x for x in FAULT_MODELS if x["fault_model_id"] == "F03-INVALID-TBS")
    row = {"case_id": "bad-tbs", "test_parameters": {"test_type": "config_contract"},
           "actual_result": {"gpu_execution_started": False,
                             "invalid_input_status": "CONFIGURATION_ERROR"}}
    result = qualify_detection(fault, row)
    assert result["qualification_status"] == "QUALIFIED_DETECTION"
    assert result["category"] == "SDK_INTERFACE_CONTRACT"
    assert result["injection_succeeded"] is None
