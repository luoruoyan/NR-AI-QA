"""Qualification logic for controlled fault and interface rejection evidence."""

from nr_ai_qa.coverage_v2.fault_model import FAULT_MODELS


def dmrs_difference_detector(payload_difference, crc_changed):
    """The existing paired payload/CRC anomaly condition, independent of labels."""
    return bool(payload_difference or crc_changed)


def noise_llr_difference_detector(observed, baseline):
    """Existing fixed numerical criterion; injection verification is a separate gate."""
    return bool(observed.get('comparable') and baseline.get('comparable') and
                baseline.get('fraction_changed', 1) <= .01 and
                observed.get('fraction_changed', 0) >= .10 and
                observed.get('fraction_changed', 0) >= 10 * baseline.get('fraction_changed', 0))


def qualify_detection(fault: dict, row: dict | None) -> dict:
    if not row:
        return fault | {"detection_count": 0, "false_alarm_count": None,
                        "valid_clean_control_count": 0, "false_alarm_rate": None,
                        "qualification_status": "NOT_EXERCISED", "evidence_ids": []}
    actual = row.get("actual_result", {})
    test_type = row.get("test_parameters", {}).get("test_type")
    detected = False
    clean_valid = False
    injected = False
    independent_hits = 0
    count = int(actual.get("samples", len(actual.get("frames", []))))
    if fault["fault_model_id"] == "F01-DMRS-MISMATCH" and test_type == "dmrs_fault":
        frames = actual.get("frames", [])
        clean_valid = bool(frames) and all(f.get("clean_pass") for f in frames)
        inputs = (actual.get("clean_input", {}), actual.get("injected_input", {}))
        injected = (isinstance(inputs[0].get("dmrs_scrambling_id"), int) and
                    isinstance(inputs[1].get("dmrs_scrambling_id"), int) and
                    inputs[0]["dmrs_scrambling_id"] != inputs[1]["dmrs_scrambling_id"] and
                    all(f.get("iq_sha256") for f in frames))
        hits = sum(dmrs_difference_detector(f.get("payload_difference"), f.get("crc_changed")) for f in frames)
        independent_hits = hits
        detected = len(frames) >= 3 and hits >= 3 and hits * 4 >= len(frames) * 3
        count = len(frames)
    elif fault["fault_model_id"] == "F02-NOISE-VARIANCE-BIAS" and test_type == "noise_fault":
        frames = actual.get("frames", [])
        clean_valid = bool(frames) and all(f.get("clean_pass") for f in frames)
        inputs = (actual.get("clean_input", {}), actual.get("injected_input", {}))
        injected = (isinstance(inputs[0].get("equalizer_noise_offset_db"), (int, float)) and
                    isinstance(inputs[1].get("equalizer_noise_offset_db"), (int, float)) and
                    inputs[0]["equalizer_noise_offset_db"] != inputs[1]["equalizer_noise_offset_db"] and
                    bool(frames) and all(f.get("iq_sha256") and
                    f.get("llr_difference", {}).get("comparable") for f in frames))
        def llr_detected(frame):
            injected = frame.get("llr_difference", {})
            baseline = frame.get("clean_repeat_llr_difference", {})
            delta = frame.get("measured_noise_delta_db", [])
            return (isinstance(inputs[1].get("equalizer_noise_offset_db"), (int, float)) and
                    injected.get("comparable") and baseline.get("comparable") and bool(delta) and
                    abs(float(delta[0]) - float(inputs[1]["equalizer_noise_offset_db"])) <= 1e-3 and
                    noise_llr_difference_detector(injected, baseline))
        hits = sum(bool(llr_detected(f)) for f in frames)
        independent_hits = hits
        detected = len(frames) >= 3 and hits >= 3 and hits * 4 >= len(frames) * 3
        count = len(frames)
    elif fault["fault_model_id"] == "F03-INVALID-TBS" and test_type == "config_contract":
        clean_valid = actual.get("gpu_execution_started") is False
        detected = actual.get("invalid_input_status") == "CONFIGURATION_ERROR" and clean_valid
        count = 1
    elif fault["fault_model_id"] == "F04-INVALID-IQ-SHAPE" and test_type == "iq_contract":
        clean_valid = actual.get("gpu_execution_started") is False
        detected = actual.get("invalid_input_status") == "CONFIGURATION_ERROR" and clean_valid
        count = 1
    controlled = fault["category"] == "INJECTED_DEFECT"
    qualified = detected and clean_valid and count >= 1 and (injected if controlled else True)
    detection_count = independent_hits if fault["fault_model_id"] in {
        "F01-DMRS-MISMATCH", "F02-NOISE-VARIANCE-BIAS"} else int(detected)
    clean_count = sum(f.get("clean_pass") is True and bool(f.get("iq_sha256"))
                      for f in actual.get("frames", [])) if controlled else 0
    return fault | {"detection_count": detection_count, "false_alarm_count": None,
                    "valid_clean_control_count": clean_count, "false_alarm_rate": None,
                    "false_alarm_qualification": "INSUFFICIENT_EVIDENCE",
                    "clean_baseline_valid": clean_valid, "injection_succeeded": injected if controlled else None,
                    "sample_count": count, "qualification_status":
                    "QUALIFIED_DETECTION" if qualified else "INCONCLUSIVE",
                    "evidence_ids": [row.get("case_id")]}


def fault_detection_summary(rows: list[dict]) -> dict:
    matrix = []
    for fault in FAULT_MODELS:
        match = next((row for row in rows if row.get("test_parameters", {}).get("test_type") == fault["test_type"]), None)
        matrix.append(qualify_detection(fault, match))
    injected = [r for r in matrix if r["category"] == "INJECTED_DEFECT" and
                r.get("injection_succeeded") and r.get("clean_baseline_valid") and r.get("sample_count", 0) > 0]
    detected = sum(r["qualification_status"] == "QUALIFIED_DETECTION" for r in injected)
    return {"fault_model_coverage": {"target_count": len(FAULT_MODELS),
                                     "exercised_count": sum(r.get("evidence_ids") != [] for r in matrix)},
            "fault_detection_rate": {"numerator": detected, "denominator": len(injected),
                               "value": detected / len(injected) if injected else None,
                               "definition": "Detected successfully injected faults with valid clean controls and observations / such injected faults"},
            "matrix": matrix}
