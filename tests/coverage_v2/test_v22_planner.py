import copy
import pytest

from nr_ai_qa.ai.coverage_planner import make_context, validate_response
from nr_ai_qa.ai.test_generator import mock_response
from nr_ai_qa.coverage_v2.candidate_generator import generate_candidates, matches, validate_model_candidate
from nr_ai_qa.coverage_v2.candidate_ranker import rank_candidates
from nr_ai_qa.coverage_v2.gap_planner import load_baseline, uncovered


@pytest.fixture(scope='module')
def context():
    s = load_baseline()
    gaps = uncovered(s)
    weights = {'requalification':8.0,'pairwise':5.0,'three_way':5.0,'gpu_second_cost':.05}
    candidates = rank_candidates(generate_candidates(s,gaps),gaps,weights)
    return s,gaps,candidates,make_context(s,gaps,candidates,6)


def test_gaps_requalified_and_independent_predicate_coverage(context):
    _, gaps, candidates, _ = context
    assert len([g for g in gaps if g['coverage_type']=='PAIRWISE']) == 6
    assert len([g for g in gaps if g['coverage_type']=='THREE_WAY']) == 9
    assert next(g for g in gaps if g['obligation_id']=='TRIPLE-4-32-41')['state'] == 'EXERCISED_UNQUALIFIED'
    assert {g['obligation_id'] for g in gaps} == {x for c in candidates for x in c['target_obligation_ids']}
    for c in candidates:
        assert set(c['target_obligation_ids']) == {g['obligation_id'] for g in gaps if matches(c['case'],g)}


def test_mock_candidates_validate_and_duplicate_is_rejected(context):
    _, gaps, candidates, ctx = context
    response=mock_response('coverage','pusch',ctx)
    response['selected_candidates'][1] = copy.deepcopy(response['selected_candidates'][0])
    accepted,rejected=validate_response(response,ctx,{c['candidate_id']:c for c in candidates},
                                         {g['obligation_id']:g for g in gaps})
    assert accepted and any(x['reason']=='DUPLICATE' for x in rejected)


def test_unknown_candidate_and_requirement_are_rejected(context):
    _,gaps,candidates,ctx=context
    response=mock_response('coverage','pusch',ctx)
    response['selected_candidates'][0]['candidate_id']='V22-INVENTED'
    response['selected_candidates'][1]['requirement_ids']=['FABRICATED']
    _,rejected=validate_response(response,ctx,{c['candidate_id']:c for c in candidates},
                                  {g['obligation_id']:g for g in gaps})
    assert {x['reason'] for x in rejected} >= {'UNKNOWN_CANDIDATE','INVALID_TARGET_OR_REQUIREMENT'}


def test_model_and_oracle_tampering_rejected(context):
    _,gaps,candidates,ctx=context
    response=mock_response('coverage','pusch',ctx)
    response['model_sha256']='bad'
    with pytest.raises(ValueError, match='MODEL_HASH_MISMATCH'):
        validate_response(response,ctx,{c['candidate_id']:c for c in candidates},{g['obligation_id']:g for g in gaps})
    response=mock_response('coverage','pusch',ctx)
    response['selected_candidates'][0]['oracle']='FORCE_PASS'
    with pytest.raises(ValueError):
        validate_response(response,ctx,{c['candidate_id']:c for c in candidates},{g['obligation_id']:g for g in gaps})


def test_candidate_cannot_expand_domain_or_change_oracle(context):
    s,gaps,candidates,_=context
    candidate=copy.deepcopy(candidates[0]);candidate['case']['test_type']='awgn'
    with pytest.raises(ValueError):
        validate_model_candidate(candidate,s['model_sha256'],{g['obligation_id']:g for g in gaps})
    candidate=copy.deepcopy(candidates[0]);candidate['case']['num_prbs']=17
    with pytest.raises(ValueError):
        validate_model_candidate(candidate,s['model_sha256'],{g['obligation_id']:g for g in gaps})


def test_replay_uses_recorded_response_without_live_transport(context, tmp_path, monkeypatch):
    import json
    import yaml
    from nr_ai_qa.ai.coverage_planner import choose
    from nr_ai_qa.ai.llm_client import LlmClient
    _,gaps,candidates,ctx=context
    replay=tmp_path/'response.json'
    replay.write_text(json.dumps({'format_version':1,'prompt_version':'nrqa-v22-v1','source':'offline_fixture',
        'responses':[{'purpose':'coverage','suite':'pusch','response':mock_response('coverage','pusch',ctx)}]}))
    config=yaml.safe_load(open('configs/ai_config.yaml'))['llm']
    client=LlmClient('replay',config,'nrqa-v22-v1',replay=replay)
    monkeypatch.setattr(client,'_live',lambda *args: (_ for _ in ()).throw(AssertionError('network called')))
    result=choose(client,ctx,candidates,gaps)
    assert result['accepted'] and result['mode']=='replay'
    assert result['calls'][0]['tokens'] is None
    from nr_ai_qa.ai.coverage_planner import validate_planning_provenance
    validate_planning_provenance(result,'replay',ctx)
    with pytest.raises(ValueError, match='AI_MODE_PROVENANCE_MISMATCH'):
        validate_planning_provenance(result,'live',ctx)
    with pytest.raises(ValueError, match='AI_CONTEXT_HASH_MISMATCH'):
        validate_planning_provenance(result,'replay',ctx | {'model_sha256':'changed'})
