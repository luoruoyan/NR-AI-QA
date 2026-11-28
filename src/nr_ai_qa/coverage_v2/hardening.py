"""V2.1.1 policies: evidence records and individual obligations are separate."""
import math

from nr_ai_qa.coverage_v2.evidence import qualify_record
from nr_ai_qa.qa.oracle import mcs_parameters, scheduled_tbs


def tbs_trace(mcs, num_prbs):
    q, rate = mcs_parameters(mcs)
    n_re = 132 * num_prbs
    info = n_re * q * rate
    if info <= 3824:
        quantum = 2 ** max(3, math.floor(math.log2(info)) - 6)
        prime = max(24, quantum * math.floor(info / quantum))
        branch = 'SMALL_TBS'
    else:
        quantum = 2 ** (math.floor(math.log2(info - 24)) - 5)
        prime = max(3840, quantum * math.floor((info - 24) / quantum + .5))
        branch = ('LARGE_LOW_RATE' if rate <= .25 else
                  'LARGE_HIGH_INFORMATION' if prime > 8424 else 'LARGE_NORMAL_QUANTIZATION')
    return {'mcs': mcs, 'num_prbs': num_prbs, 'Qm': q, 'target_code_rate': rate,
            'N_RE': n_re, 'N_info': info, 'N_info_prime': prime,
            'quantization_step': quantum, 'selected_branch': branch,
            'expected_tbs': scheduled_tbs(n_re * q, rate)}


def awgn_transition(actual, seed):
    n, errors = actual.get('samples', 0), actual.get('tb_errors')
    ci = actual.get('bler_ci95_wilson')
    bler = actual.get('bler')
    adequate = (n >= 64 and isinstance(ci, list) and len(ci) == 2 and
                0 <= ci[0] <= ci[1] <= 1 and ci[1] - ci[0] <= .28 and
                seed is not None and bool(actual.get('snr_definition')) and
                isinstance(errors, int) and 0 <= errors <= n and
                isinstance(bler, (int, float)) and abs(bler - errors / n) < 1e-12 and
                ci[0] <= bler <= ci[1] and isinstance(actual.get('ber'), (int, float)) and
                0 <= actual['ber'] <= 1)
    mixed = isinstance(errors, int) and 0 < errors < n
    return {'measurement_recorded': bool(n and ci), 'measurement_adequate': bool(adequate),
            'observed': 'OBSERVED_MIXED_OUTCOMES' if mixed else 'TRANSITION_NOT_ESTABLISHED',
            'transition_region_qualified': bool(mixed and adequate), 'performance_pass': None}


def audit_obligation(row, root, obligation, case, model_sha, sdk_probe=None):
    """Evaluate exactly one target; never propagate another target's outcome."""
    oid = obligation['obligation_id']
    record = qualify_record(row, root, [oid], input_case=case, model_sha256=model_sha, obligations=[])
    valid = record['execution_valid'] and record['observation_valid'] and record['qualification_status'] != 'LEGACY_EVIDENCE_INSUFFICIENT'
    individual = qualify_record(row, root, [oid], input_case=case, model_sha256=model_sha,
                                obligations=[obligation])
    actual = row.get('actual_result', {})
    typ = case.get('test_type')
    condition = obligation['target_condition']
    exercised = bool(actual.get('gpu_execution_started') or actual.get('invalid_input_status'))
    checks = list(obligation['required_oracle_checks'])
    missing = list(individual['failed_checks'])
    mismatch = False
    if typ == 'golden' and obligation['coverage_type'] != 'FAULT_DETECTION':
        frames = actual.get('frames', [])
        if not frames:
            missing.append('receiver_observation_missing')
        elif any(f.get('valid_output') is not True or f.get('crc') != [0] or
                 f.get('bit_errors') != 0 for f in frames):
            mismatch = True
            missing.append('payload_crc_or_shape_mismatch')
    if oid == 'IO-FUSED-SEPARABLE' and typ == 'consistency':
        frames = actual.get('frames', [])
        apis = actual.get('pyaerial_api', [])
        passed = bool(frames) and {'PuschRxPipelineFactory', 'SeparablePuschRxPipelineFactory'} <= set(apis)
        for f in frames:
            passed = passed and bool(f.get('iq_sha256')) and f.get('bit_exact') is True and f.get('output_shapes_match') is True
            passed = passed and all(f.get(name, {}).get('valid_output') and f[name].get('crc') == [0] and f[name].get('bit_errors') == 0
                                    for name in ('fused', 'separable', 'separable_repeat'))
            numeric = f.get('separable_repeat_numeric', {})
            passed = passed and set(numeric) == {'llrs', 'eq_symbols'} and all(v.get('within_tolerance') for v in numeric.values())
        if passed:
            missing = [x for x in missing if not x.startswith(oid + ':')]
        else:
            missing.append('paired_receiver_evidence_incomplete')
    if obligation['coverage_type'] == 'FAULT_DETECTION':
        from nr_ai_qa.coverage_v2.fault_model import FAULT_MODELS
        from nr_ai_qa.coverage_v2.detection_matrix import qualify_detection
        model = next((x for x in FAULT_MODELS if x['fault_model_id'] == oid), None)
        if not model or qualify_detection(model, row)['qualification_status'] != 'QUALIFIED_DETECTION':
            missing.append('independent_fault_detector_not_qualified')
    # The historical allocation dict is copied from case/independent oracle, not an SDK return record.
    if any(x in checks for x in ('sdk_mcs_rate_tbs_agreement', 'sdk_tbs_agreement', 'independent_tbs')):
        from nr_ai_qa.coverage_v2.evidence import canonical_sha256
        trace = tbs_trace(case['mcs'], case['num_prbs'])
        if not sdk_probe or sdk_probe.get('input_sha256') != canonical_sha256(case):
            missing.append('sdk_return_tuple_not_recorded')
        elif (case.get('tb_size') != trace['expected_tbs'] or sdk_probe.get('sdk_tbs') != trace['expected_tbs'] or sdk_probe.get('sdk_qm') != trace['Qm'] or
              sdk_probe.get('sdk_rate_numerator') / 1024 != trace['target_code_rate']):
            missing.append('sdk_return_tuple_mismatch')
    if obligation['coverage_type'] in ('PAIRWISE', 'THREE_WAY') and typ != 'golden':
        missing.append('deterministic_payload_crc_required')
    if oid == 'IO-FUSED-SEPARABLE' and typ != 'consistency':
        missing.append('paired_receivers_not_executed')
    if oid == 'AWGN-TRANSITION':
        transition = awgn_transition(actual, case.get('seed'))
        if not transition['transition_region_qualified']:
            missing.append('transition_not_established')
    else:
        transition = None
    if oid in ('RULE-NINFO-3824-BELOW', 'RULE-NINFO-3824-ABOVE'):
        from nr_ai_qa.coverage_v2.rule_generator import search_rule_candidates
        boundary_name = 'N_INFO_3824_BELOW' if oid.endswith('BELOW') else 'N_INFO_3824_ABOVE'
        target = next(x for x in search_rule_candidates() if x['boundary_id'] == boundary_name)
        params = target['candidate_parameters']
        if not params or (case['mcs'], case['num_prbs']) != (params['mcs'], params['num_prbs']):
            missing.append('nearest_boundary_candidate_not_exercised')
    target_missed = any(x.endswith(('parameter_target_not_exercised', 'combination_target_not_exercised',
                                    'rule_branch_not_exercised', 'boundary_side_not_exercised',
                                    'large_tbs_quantization_not_exercised', 'fault_target_not_exercised'))
                        or x == 'nearest_boundary_candidate_not_exercised' for x in missing)
    if target_missed:
        exercised = False
    if row.get('status') in ('UNSUPPORTED', 'UNSUPPORTED_CONFIGURATION', 'BLOCKED'):
        status = 'BLOCKED'
    elif not exercised:
        status = 'NOT_EXERCISED'
    elif not valid:
        status = 'EXERCISED_UNQUALIFIED'
    elif oid == 'AWGN-TRANSITION' and not transition['transition_region_qualified']:
        status = 'INCONCLUSIVE'
    elif 'sdk_return_tuple_mismatch' in missing or mismatch:
        status = 'VERIFIED_FAIL'
    elif missing:
        status = 'EXERCISED_UNQUALIFIED'
    elif row.get('status') == 'INCONCLUSIVE':
        status = 'INCONCLUSIVE'
    elif row.get('status') in ('PASS', 'EXPECTED_DETECTION'):
        status = 'VERIFIED_PASS'
    elif row.get('status') == 'FAIL':
        status = 'VERIFIED_FAIL'
    else:
        status = 'EXERCISED_UNQUALIFIED'
    region = condition.get('region')
    observed_region = None
    if region and typ == 'awgn':
        stats = awgn_transition(actual, case.get('seed'))
        observed_region = (stats['observed'] if region == 'TRANSITION' else
                           'LOW_SNR_REGION' if region == 'LOW' and actual.get('tb_errors') == actual.get('samples') else
                           'HIGH_SNR_REGION' if region == 'HIGH' and actual.get('tb_errors') == 0 else 'UNESTABLISHED')
    return {'obligation_id': oid, 'requirement_id': obligation['requirement_id'],
            'case_id': row['case_id'], 'source_category': obligation['category'],
            'target_condition': condition, 'condition_exercised': exercised,
            'required_oracle_checks': checks, 'observed_oracle_checks': [] if missing else checks,
            'oracle_checks_passed': not missing, 'record_valid': valid,
            'record_status': 'EVIDENCE_RECORD_VALID' if valid else 'EVIDENCE_RECORD_INVALID',
            'obligation_qualified': status in ('VERIFIED_PASS', 'VERIFIED_FAIL'),
            'status': status, 'failure_reason': missing,
            'supporting_evidence_paths': record['supporting_evidence_paths'], 'transition': transition,
            'SNR_REGION_PLANNED': region, 'SNR_REGION_OBSERVED': observed_region}
