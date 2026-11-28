"""Evidence binding and integrity checks for PUSCH V2.1."""

from hashlib import sha256
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.models import EvidenceQualification
from nr_ai_qa.qa.runner import PINNED_COMMIT

IMAGE_DIGEST = "sha256:fe79b31fe1703d6dbca78c72fa4463b0192804c97fb45f97d8ce740513affa24"


def canonical_sha256(value: dict) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return sha256(raw).hexdigest()


def qualify_record(row: dict, run_root: Path, obligation_ids: list[str], *,
                   input_case: dict | None = None, model_sha256: str | None = None,
                   obligations: list[dict] | None = None) -> dict:
    root = Path(run_root).resolve()
    failed = []
    paths = []
    case_id = row.get("case_id", "UNKNOWN")
    actual = row.get("actual_result", {})
    params = row.get("test_parameters", {})
    binding = row.get("v2_binding", {})
    legacy = not binding or not obligation_ids
    host_contract = (params.get("test_type") in {"config_contract", "iq_contract"} and
                     actual.get("gpu_execution_started") is False and
                     actual.get("invalid_input_status") == "CONFIGURATION_ERROR")
    # A completed CLI can return 1 when its oracle reports FAIL; that is a
    # legitimate result, not evidence that the container failed to start.
    returncode = row.get("container_returncode")
    expected_exit = 1 if row.get("status") == "FAIL" else 0
    log_rel = row.get("container_log_path")
    project = root.parents[2] if len(root.parents) >= 3 else root
    log_file = (project / log_rel).resolve() if log_rel else None
    e1 = (returncode == expected_exit and bool(log_file) and
          log_file.is_relative_to(root) and log_file.is_file())
    if not e1:
        failed.append("container_process_provenance_missing")
    if not host_contract and (row.get("SDK_commit") != PINNED_COMMIT or
                              actual.get("environment", {}).get("commit") != PINNED_COMMIT):
        failed.append("sdk_commit_mismatch"); e1 = False
    if not host_contract and actual.get("environment", {}).get("image_digest") != IMAGE_DIGEST:
        failed.append("image_digest_mismatch"); e1 = False
    if not host_contract and actual.get("gpu_execution_started") is not True:
        failed.append("gpu_execution_not_started"); e1 = False
    env = actual.get("environment", {})
    if not host_contract and (env.get("GPU") != "NVIDIA H20" or
                              env.get("compute_capability") != "9.0" or row.get("CUDA_version") != "13.3"):
        failed.append("gpu_cuda_provenance_mismatch"); e1 = False
    if row.get("error_class") in {"ENVIRONMENT_ERROR", "SDK_ERROR"}:
        failed.append("execution_environment_error"); e1 = False

    e2 = True
    if row.get("case_id") != params.get("case_id"):
        failed.append("case_id_mismatch"); e2 = False
    if input_case is None or params != input_case:
        failed.append("input_result_mismatch"); e2 = False
    expected_input_hash = canonical_sha256(input_case) if input_case else None
    if not expected_input_hash or binding.get("input_sha256") != expected_input_hash:
        failed.append("input_sha256_mismatch"); e2 = False
    if binding.get("model_sha256") != model_sha256:
        failed.append("coverage_model_sha256_mismatch"); e2 = False
    evidence_rel = row.get("evidence_path")
    if evidence_rel:
        candidate = (root / evidence_rel).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            failed.append("evidence_path_out_of_scope"); e2 = False
        else:
            paths.append(candidate.relative_to(root).as_posix())
            try:
                if json.loads(candidate.read_text()) != row:
                    failed.append("evidence_report_mismatch"); e2 = False
                runner_root = candidate.parent.parent
                runner_results = runner_root / "results.json"
                original = json.loads(runner_results.read_text())
                comparable = {k: v for k, v in row.items()
                              if k not in {"v2_binding", "container_log_path", "container_returncode"}}
                comparable["evidence_path"] = candidate.relative_to(runner_root).as_posix()
                if not isinstance(original, list) or len(original) != 1 or original[0] != comparable:
                    failed.append("runner_result_mismatch"); e2 = False
            except (OSError, json.JSONDecodeError):
                failed.append("evidence_json_invalid"); e2 = False
    else:
        failed.append("evidence_path_missing"); e2 = False

    e3 = bool(row.get("expected_result") and actual)
    if not e3:
        failed.append("oracle_observation_missing")
    if row.get("status") == "PASS" and not (actual.get("frames") or actual.get("invalid_input_status")):
        e3 = False; failed.append("required_observation_missing")
    if e3 and input_case:
        frame_observations = actual.get("frames", [])
        for obligation in obligations or []:
            oid = obligation.get("obligation_id")
            checks = obligation.get("required_oracle_checks", [])
            condition = obligation.get("target_condition", {})
            category = obligation.get("coverage_type")
            if category == "PARAMETER":
                name = condition.get("parameter", "")
                value = input_case.get("dmrs_config", {}).get("scrambling_id") if name == "dmrs_config.scrambling_id" else input_case.get(name)
                if value != condition.get("value"):
                    e3 = False; failed.append(f"{oid}:parameter_target_not_exercised")
            if category in {"PAIRWISE", "THREE_WAY"}:
                fields = {"mcs": input_case.get("mcs"), "num_prbs": input_case.get("num_prbs"),
                          "dmrs_id": input_case.get("dmrs_config", {}).get("scrambling_id"),
                          "num_rx_ant": input_case.get("num_rx_ant")}
                if any(fields.get(k) != v for k, v in zip(condition.get("factors", []), condition.get("values", []))):
                    e3 = False; failed.append(f"{oid}:combination_target_not_exercised")
            if category == "RULE" and "branch" in condition:
                from nr_ai_qa.coverage_v2.rule_generator import classify_tbs_branch
                from nr_ai_qa.qa.oracle import mcs_parameters
                qm, rate = mcs_parameters(input_case["mcs"])
                branch = classify_tbs_branch(132 * input_case["num_prbs"] * qm * rate, rate)
                if branch != condition["branch"]:
                    e3 = False; failed.append(f"{oid}:rule_branch_not_exercised")
            if category == "RULE" and condition.get("rule") == "quantized_large_info":
                from nr_ai_qa.qa.oracle import mcs_parameters
                qm, rate = mcs_parameters(input_case["mcs"])
                if 132 * input_case["num_prbs"] * qm * rate <= 3824:
                    e3 = False; failed.append(f"{oid}:large_tbs_quantization_not_exercised")
            if category == "RULE" and "boundary" in condition:
                from nr_ai_qa.qa.oracle import mcs_parameters
                qm, rate = mcs_parameters(input_case["mcs"])
                n_info = 132 * input_case["num_prbs"] * qm * rate
                direction_ok = (n_info < 3824 if condition["boundary"].endswith("BELOW") else n_info > 3824)
                if not direction_ok:
                    e3 = False; failed.append(f"{oid}:boundary_side_not_exercised")
            if category == "FAULT_DETECTION":
                expected_type = condition.get("test_type")
                if expected_type and input_case.get("test_type") != expected_type:
                    e3 = False; failed.append(f"{oid}:fault_target_not_exercised")
            if "independent_tbs" in checks or "sdk_mcs_rate_tbs_agreement" in checks:
                from nr_ai_qa.qa.oracle import mcs_parameters
                q, rate = mcs_parameters(input_case["mcs"])
                allocation = actual.get("allocation", {})
                if not (allocation.get("tbs_bits") == input_case["tb_size"] and
                        allocation.get("Qm") == q and allocation.get("target_code_rate") == rate):
                    e3 = False; failed.append(f"{oid}:independent_tbs_observation_missing")
            if "payload_crc" in checks or "payload_bit_comparison" in checks or "tb_crc" in checks:
                if not frame_observations or any(not f.get("valid_output") or
                        f.get("bit_errors") is None or f.get("crc") is None for f in frame_observations):
                    e3 = False; failed.append(f"{oid}:payload_crc_observation_missing")
            if "resource_geometry" in checks:
                expected_re = 132 * input_case["num_prbs"]
                observed_re = actual.get("allocation", {}).get("allocated_data_re")
                frames_match = bool(frame_observations) and all(
                    f.get("data_re_count", expected_re if observed_re == expected_re else None) == expected_re
                    for f in frame_observations)
                if not frames_match and observed_re != expected_re:
                    e3 = False; failed.append(f"{oid}:resource_geometry_observation_missing")
            if "receiver_consistency" in checks:
                consistent = all(f.get("bit_exact") and f.get("output_shapes_match") and
                                 all(x.get("within_tolerance") for x in f.get("separable_repeat_numeric", {}).values())
                                 for f in frame_observations)
                if not frame_observations or not consistent:
                    e3 = False; failed.append(f"{oid}:receiver_intermediate_oracle_missing")
    statistical = None
    if params.get("test_type") == "awgn":
        ci = actual.get("bler_ci95_wilson")
        statistical = bool(actual.get("samples", 0) >= 64 and ci and len(ci) == 2 and
                           ci[1] - ci[0] <= 0.28 and params.get("seed") is not None and
                           actual.get("snr_definition"))
        if not statistical:
            failed.append("statistical_evidence_insufficient")
    detection = None
    if params.get("test_type") in {"dmrs_fault", "noise_fault"}:
        frames = actual.get("frames", [])
        detection = bool(len(frames) >= 3 and all(f.get("clean_pass") for f in frames) and
                         any(f.get("detected") for f in frames))
        if not detection:
            failed.append("fault_detection_evidence_insufficient")
    qualified = e1 and e2 and e3 and statistical is not False and detection is not False
    integrity_failure = ("evidence_path_out_of_scope" in failed or
                         (not legacy and any(x in failed for x in {
                             "evidence_report_mismatch", "evidence_json_invalid", "case_id_mismatch",
                             "input_result_mismatch", "input_sha256_mismatch",
                             "coverage_model_sha256_mismatch", "runner_result_mismatch"})))
    status = ("REJECTED" if integrity_failure else
              "LEGACY_EVIDENCE_INSUFFICIENT" if legacy else "QUALIFIED" if qualified else "REJECTED")
    return EvidenceQualification(case_id=case_id, obligation_ids=obligation_ids,
                                 source_type="LEGACY" if legacy else "HOST_CONTRACT" if host_contract else "V2_GPU",
                                 execution_valid=e1, observation_valid=e2,
                                 oracle_qualified=e3, statistically_adequate=statistical,
                                 detection_qualified=detection, qualification_status=status,
                                 failed_checks=failed, supporting_evidence_paths=paths).model_dump()
