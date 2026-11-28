from nr_ai_qa.coverage_v2.evidence import qualify_record
from nr_ai_qa.coverage_v2.qualification import qualify_statistical


def test_legacy_pass_is_not_automatically_qualified(tmp_path):
    result = qualify_record({"case_id": "P01-GOLDEN", "status": "PASS"}, tmp_path, [])
    assert result["qualification_status"] == "LEGACY_EVIDENCE_INSUFFICIENT"
    assert result["execution_valid"] is False


def test_evidence_path_escape_is_rejected(tmp_path):
    row = {"case_id": "x", "status": "PASS", "evidence_path": "../outside.json"}
    result = qualify_record(row, tmp_path, [])
    assert result["qualification_status"] == "REJECTED"
    assert "evidence_path_out_of_scope" in result["failed_checks"]


def test_missing_commit_and_image_digest_fail_provenance(tmp_path):
    row = {"case_id": "x", "status": "PASS", "actual_result": {"gpu_execution_started": True}}
    result = qualify_record(row, tmp_path, [])
    assert result["execution_valid"] is False
    assert "sdk_commit_mismatch" in result["failed_checks"]
    assert "image_digest_mismatch" in result["failed_checks"]


def test_statistical_interval_width_is_part_of_evidence_adequacy():
    row = {"samples": 64, "bler": .5, "bler_ci95_wilson": [.2, .8],
           "seed": 1, "snr_definition": "data-RE SNR"}
    result = qualify_statistical(row)
    assert result["status"] == "INCONCLUSIVE"
    assert result["performance_pass"] is None
