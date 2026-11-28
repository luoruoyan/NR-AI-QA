from nr_ai_qa.coverage_v2.combinatorial import (
    enumerate_legal_matrix, generate_combined_rows, trusted_golden_rows, verify_pairwise,
)
from nr_ai_qa.coverage_v2.hardening import awgn_transition, tbs_trace
from nr_ai_qa.coverage_v2.obligations import load_obligations
from pathlib import Path


def test_combined_array_independently_covers_declared_domain():
    rows, meta = generate_combined_rows(seed=0, initial_rows=trusted_golden_rows())
    assert len(enumerate_legal_matrix()) == 80
    assert len(rows) <= 29
    assert meta['initial_pairwise_rows'] == 20
    assert verify_pairwise(rows)['covered_count'] == 60
    assert verify_pairwise(rows, strength=3)['covered_count'] == 18
    assert generate_combined_rows(seed=0, initial_rows=trusted_golden_rows())[0] == rows
    assert any(verify_pairwise(rows[:i] + rows[i+1:])['uncovered'] or
               verify_pairwise(rows[:i] + rows[i+1:], strength=3)['uncovered']
               for i in range(len(rows)))


def test_duplicate_golden_row_is_removed_without_losing_coverage():
    golden = trusted_golden_rows()
    rows, _ = generate_combined_rows(seed=0, initial_rows=golden + golden)
    keys = [(r['mcs'], r['num_prbs'], r['dmrs_id'], r['num_rx_ant']) for r in rows]
    assert len(keys) == len(set(keys))
    assert not verify_pairwise(rows)['uncovered']
    assert not verify_pairwise(rows, strength=3)['uncovered']


def test_constraints_recompute_target_denominator():
    exclude = lambda r: 'excluded' if r['mcs'] == 0 and r['num_prbs'] == 1 else None
    rows, _ = generate_combined_rows(seed=0, constraints=(exclude,))
    result = verify_pairwise(rows, constraints=(exclude,))
    assert result['target_count'] < 60 and not result['uncovered']
    assert all(not (r['mcs'] == 0 and r['num_prbs'] == 1) for r in rows)


def test_tbs_quantization_and_branch_evidence():
    trace = tbs_trace(4, 106)
    assert trace['N_info'] == 8417.0625
    assert trace['N_info_prime'] == 8448
    assert trace['selected_branch'] == 'LARGE_HIGH_INFORMATION'
    assert tbs_trace(0, 1)['selected_branch'] == 'SMALL_TBS'
    assert tbs_trace(0, 124)['selected_branch'] == 'LARGE_LOW_RATE'
    assert tbs_trace(4, 49)['selected_branch'] == 'LARGE_NORMAL_QUANTIZATION'


def test_transition_requires_observed_mixed_outcomes_and_precision():
    base = {'samples': 64, 'bler_ci95_wilson': [.01, .20], 'snr_definition': 'data RE', 'ber': 0.0}
    assert not awgn_transition(base | {'tb_errors': 0, 'bler': 0.0}, 1)['transition_region_qualified']
    assert not awgn_transition(base | {'tb_errors': 64, 'bler': 1.0}, 1)['transition_region_qualified']
    mixed = awgn_transition(base | {'tb_errors': 4, 'bler': .0625}, 1)
    assert mixed['observed'] == 'OBSERVED_MIXED_OUTCOMES'
    assert mixed['transition_region_qualified']
    assert awgn_transition(base | {'tb_errors': 4, 'samples': 8, 'bler': .5}, 1)['performance_pass'] is None


def test_rule_denominators_preserve_source_classification():
    _, obligations = load_obligations(Path('specs/coverage_models/pusch_v2_1.yaml'))
    rule = [o for o in obligations if o.coverage_type.value == 'RULE' and o.status.value != 'PENDING_SPEC_REVIEW']
    assert {s: sum(o.category == s for o in rule) for s in
            ('3GPP_REQUIREMENT', 'SDK_INTERFACE_CONTRACT', 'TEST_ASSUMPTION')} == {
                '3GPP_REQUIREMENT': 8, 'SDK_INTERFACE_CONTRACT': 2, 'TEST_ASSUMPTION': 3}
    assert next(o for o in rule if o.obligation_id == 'IO-FUSED-SEPARABLE').category == 'SDK_INTERFACE_CONTRACT'


def test_missing_clean_iq_and_missing_detector_do_not_create_false_alarm_rate():
    from nr_ai_qa.coverage_v2.fault_model import FAULT_MODELS
    from nr_ai_qa.coverage_v2.detection_matrix import qualify_detection
    fault = next(x for x in FAULT_MODELS if x['test_type'] == 'noise_fault')
    row = {'case_id': 'fault', 'test_parameters': {'test_type': 'noise_fault'},
           'actual_result': {'clean_input': {'equalizer_noise_offset_db': 0},
                             'injected_input': {'equalizer_noise_offset_db': 36},
                             'frames': [{'clean_pass': True, 'llr_difference': {'comparable': True, 'fraction_changed': 1},
                                         'clean_repeat_llr_difference': {'comparable': True, 'fraction_changed': 0},
                                         'measured_noise_delta_db': [36]}] * 8}}
    result = qualify_detection(fault, row)
    assert result['qualification_status'] == 'INCONCLUSIVE'
    assert result['valid_clean_control_count'] == 0
    assert result['false_alarm_rate'] is None


def test_record_validity_does_not_imply_obligation_verified(tmp_path):
    import json
    from nr_ai_qa.coverage_v2.evidence import canonical_sha256, IMAGE_DIGEST
    from nr_ai_qa.coverage_v2.hardening import audit_obligation
    from nr_ai_qa.coverage_v2.partitions import build_case
    project = tmp_path
    root = project / 'reports' / 'coverage_v2' / 'run'
    root.mkdir(parents=True)
    (root/'container.log').write_text('test fixture')
    case = build_case(case_id='QA1', mcs=4, num_prbs=32).model_dump(mode='json')
    row = {'case_id': 'QA1', 'status': 'PASS', 'container_returncode': 0,
           'container_log_path': 'reports/coverage_v2/run/container.log',
           'SDK_commit': '4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c', 'CUDA_version': '13.3',
           'test_parameters': case, 'expected_result': {'crc': [0]}, 'evidence_path': 'runner/evidence/evidence.json',
           'v2_binding': {'input_sha256': canonical_sha256(case), 'model_sha256': 'model'},
           'actual_result': {'gpu_execution_started': True, 'frames': [{'valid_output': True, 'crc': [0], 'bit_errors': 0}],
               'environment': {'commit': '4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c', 'GPU': 'NVIDIA H20',
                               'compute_capability': '9.0', 'image_digest': IMAGE_DIGEST}}}
    evidence = root/'runner/evidence/evidence.json'
    evidence.parent.mkdir(parents=True)
    evidence.write_text(json.dumps(row))
    original = {k: v for k, v in row.items() if k not in ('v2_binding', 'container_log_path', 'container_returncode')}
    original['evidence_path'] = 'evidence/evidence.json'
    (root/'runner/results.json').write_text(json.dumps([original]))
    ob = {'obligation_id': 'RULE-TBS-SMALL', 'requirement_id': 'NR-PUSCH-MCS-TBS', 'category': '3GPP_REQUIREMENT',
          'coverage_type': 'RULE', 'target_condition': {'branch': 'SMALL_TBS'},
          'required_oracle_checks': ['independent_tbs', 'sdk_mcs_rate_tbs_agreement']}
    result = audit_obligation(row, root, ob, case, 'model')
    assert result['record_valid'] is True
    assert result['status'] == 'EXERCISED_UNQUALIFIED'
    assert 'sdk_return_tuple_not_recorded' in result['failure_reason']
    row['v2_binding']['input_sha256'] = 'wrong'
    evidence.write_text(json.dumps(row))
    result = audit_obligation(row, root, ob, case, 'model')
    assert result['record_valid'] is False


def test_all_correct_crc_is_not_a_transition():
    measurement = {'samples': 64, 'tb_errors': 0, 'bler': 0.0, 'ber': 0.0,
                   'bler_ci95_wilson': [0.0, .0566], 'snr_definition': 'RE power / noise'}
    result = awgn_transition(measurement, 7)
    assert result['measurement_adequate']
    assert result['observed'] == 'TRANSITION_NOT_ESTABLISHED'
    assert not result['transition_region_qualified']
    assert result['performance_pass'] is None
