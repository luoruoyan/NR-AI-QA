"""Generate bounded PuschCases from requalified obligation predicates."""
from nr_ai_qa.coverage_v2.combinatorial import enumerate_legal_matrix
from nr_ai_qa.coverage_v2.combinatorial import FACTOR_VALUES
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.planner import evaluate_candidate_coverage_gain
from nr_ai_qa.qa.pusch_oracle import validate_case


def matches(case, obligation):
    """Independent condition match from the model; never use generator hit cache."""
    condition = obligation['target_condition']
    if obligation['coverage_type'] not in ('PAIRWISE', 'THREE_WAY'):
        return False
    fields = {'mcs': case['mcs'], 'num_prbs': case['num_prbs'],
              'dmrs_id': case['dmrs_config']['scrambling_id'], 'num_rx_ant': case['num_rx_ant']}
    return all(fields.get(k) == v for k, v in zip(condition['factors'], condition['values']))


def validate_model_candidate(candidate, model_sha, gap_map):
    """Locally authorize the full PUSCH case in the model's fixed domain."""
    case = validate_case(candidate['case']).model_dump(mode='json')
    factors = (case['mcs'],case['num_prbs'],case['dmrs_config']['scrambling_id'],case['num_rx_ant'])
    if (candidate.get('source_model_sha256') != model_sha or candidate.get('candidate_id') != case['case_id'] or
            list(factors) != candidate.get('parameter_tuple') or
            any(v not in FACTOR_VALUES[k] for k,v in zip(('mcs','num_prbs','dmrs_id','num_rx_ant'),factors)) or
            case['test_type'] != 'golden' or case['num_transport_blocks'] != 1 or
            case['channel_type'] != 'awgn' or not 20 <= case['snr_db'] <= 35):
        raise ValueError('Candidate outside approved model or deterministic oracle')
    actual={oid for oid,ob in gap_map.items() if matches(case,ob)}
    if not actual or set(candidate['target_obligation_ids']) != actual:
        raise ValueError('Candidate targets do not match independent model predicates')
    return case


def generate_candidates(snapshot, gaps, *, seed=22000):
    eligible = {g['obligation_id'] for g in gaps}
    output = []
    for i, row in enumerate(enumerate_legal_matrix()):
        if row['static_validity'] != 'STATIC_VALID':
            continue
        case_id = f"V22-M{row['mcs']}-P{row['num_prbs']}-D{row['dmrs_id']}-R{row['num_rx_ant']}"
        case = build_case(case_id=case_id, mcs=row['mcs'], num_prbs=row['num_prbs'],
                          dmrs_id=row['dmrs_id'], num_rx_ant=row['num_rx_ant'],
                          seed=seed+i).model_dump(mode='json')
        gain = evaluate_candidate_coverage_gain(case, eligible)
        if not gain['valid']:
            continue
        hits = sorted(g['obligation_id'] for g in gaps if matches(case, g))
        if not hits:
            continue
        if not set(hits) <= set(gain['target_obligations']):
            raise ValueError('independent candidate verifier disagrees with planner')
        requalify = [g['obligation_id'] for g in gaps if g['obligation_id'] in hits and g['state'] == 'EXERCISED_UNQUALIFIED']
        output.append({'candidate_id': case_id, 'case': case,
                       'parameter_tuple': [row[k] for k in ('mcs','num_prbs','dmrs_id','num_rx_ant')],
                       'target_obligation_ids': hits,
                       'target_categories': sorted({g['coverage_type'] for g in gaps if g['obligation_id'] in hits}),
                       'predicted_exercised_gain': len(hits)-len(requalify),
                       'predicted_verified_gain_if_pass': len(hits), 'requalify': requalify,
                       'purpose': 'REQUALIFY_EXISTING_TARGET' if requalify else 'EXERCISE_NEW_TARGET',
                       'estimated_gpu_cost': 8.0, 'required_oracle_checks': ['static_case_valid','gpu_payload_crc','sdk_tbs_agreement'],
                       'source_model_sha256': snapshot['model_sha256']})
    return output
