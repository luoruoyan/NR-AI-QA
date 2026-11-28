import pytest
from nr_ai_qa.regression_v2.policy import import_candidates, validate_manifest, plan, compare, gate, validate_ai


def test_candidate_import_preserves_review_boundary():
    bank = import_candidates()
    assert len(bank) == 3
    assert all(c['review_status'] == 'PENDING_REVIEW' for c in bank)
    assert next(c for c in bank if c['origin_anomaly_id'] == 'NOISE-VARIANCE')['classification'] == 'CONTROLLED_INJECTION'
    assert next(c for c in bank if c['origin_anomaly_id'] == 'HARNESS-CANDIDATE-ID')['evidence_status'] == 'HISTORICAL_ROOT_CAUSE_NOT_FULLY_VERIFIED'


def test_manifest_and_mandatory_budget():
    manifest = {'change_id':'NOISE','source':'SYNTHETIC_CHANGE_SCENARIO','changed_paths':['src/nr_ai_qa/adapters/pusch_adapter.py'], 'change_categories':['CONFIG_CHANGE'], 'scenario':'noise'}
    valid = validate_manifest(manifest)
    assert valid['path_hashes']
    assert plan(valid, max_cases=1)['status'] == 'PLAN_BLOCKED'
    selected = plan(valid, max_cases=10)
    assert {'P01-GOLDEN','P02-CONSISTENCY'} <= set(selected['selected_case_ids'])
    with pytest.raises(ValueError): validate_manifest(manifest | {'changed_paths':['../../etc/passwd']})


def test_comparisons_do_not_erase_known_and_real_failure():
    common={'sdk_commit':'a','input_sha256':'b','oracle_sha256':'c','gpu':'H20','cuda':'13.3','qualified':True}
    assert compare('BG-COMPONENT', common | {'mismatch':True}, common | {'mismatch':True}) == 'KNOWN_OPEN_ISSUE'
    assert compare('BG-COMPONENT', common | {'mismatch':True}, common | {'mismatch':False}) == 'BEHAVIOR_CHANGED_REVIEW_REQUIRED'
    assert compare('P01-GOLDEN', common | {'status':'PASS'}, common | {'status':'FAIL'}) == 'NEW_FUNCTIONAL_FAILURE'
    assert compare('P01-GOLDEN', {'status':'PASS'}, {'status':'PASS'}) == 'EVIDENCE_INVALID'
    assert compare('P01-GOLDEN', common | {'status':'PASS'}, common | {'status':'PASS','oracle_sha256':'other'}) == 'EVIDENCE_POLICY_CHANGE'
    assert gate(['KNOWN_OPEN_ISSUE']) == 'WARN'
    assert gate(['REGRESSION_PASS','EVIDENCE_INVALID']) == 'BLOCKED'
    assert gate(['NEW_FUNCTIONAL_FAILURE']) == 'FAIL'


def test_ai_cannot_remove_mandatory_or_add_unknown():
    with pytest.raises(ValueError): validate_ai({'recommended_case_ids':['invented']}, {'P01-GOLDEN'}, {'P01-GOLDEN','P02-CONSISTENCY'})
    with pytest.raises(ValueError): validate_ai({'recommended_case_ids':['P02-CONSISTENCY']}, {'P01-GOLDEN'}, {'P01-GOLDEN','P02-CONSISTENCY'})
    with pytest.raises(ValueError): validate_ai({'recommended_case_ids':['P01-GOLDEN'],'shell':'rm'}, {'P01-GOLDEN'}, {'P01-GOLDEN'})


def test_review_binds_revision_and_incomplete_evidence():
    from nr_ai_qa.regression_v2.policy import review
    bank=import_candidates()
    valid=next(c for c in bank if c['evidence_status']=='EVIDENCE_QUALIFIED')
    result=review(valid,'reviewer@example','APPROVED','evidence reviewed',valid['regression_revision'])
    assert result['candidate_revision']==valid['regression_revision'] and result['evidence_ids']
    with pytest.raises(ValueError):review(valid,'reviewer@example','APPROVED','reason',valid['regression_revision']+1)
    invalid=next(c for c in bank if c['evidence_status']!='EVIDENCE_QUALIFIED')
    with pytest.raises(ValueError):review(invalid,'reviewer@example','APPROVED','reason',1)


def test_content_hash_detects_changed_manifest():
    m={'change_id':'x','source':'SYNTHETIC_CHANGE_SCENARIO','changed_paths':['src/nr_ai_qa/qa/oracle.py'],'change_categories':['ORACLE_CHANGE'],'scenario':'bg'}
    actual=validate_manifest(m)
    with pytest.raises(ValueError):validate_manifest(actual | {'path_hashes':{m['changed_paths'][0]:'not-the-hash'}})


def test_independent_selection_verifier_detects_removed_p0():
    from nr_ai_qa.regression_v2.policy import verify_selection
    m=validate_manifest({'change_id':'x','source':'SYNTHETIC_CHANGE_SCENARIO','changed_paths':['src/nr_ai_qa/adapters/pusch_adapter.py'],'change_categories':['CONFIG_CHANGE'],'scenario':'noise'})
    result=plan(m)
    assert verify_selection(m,result)['mandatory_complete']
    result['selected_case_ids'].remove('P01-GOLDEN')
    assert not verify_selection(m,result)['mandatory_complete']


def test_review_file_must_bind_current_candidate(monkeypatch,tmp_path):
    import json
    from nr_ai_qa.regression_v2 import policy
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    record=next(x for x in policy.import_candidates() if x['evidence_status']=='EVIDENCE_QUALIFIED')
    review_dir=tmp_path/'reports/regression_v2/reviews';review_dir.mkdir(parents=True)
    decision=policy.review(record,'independent-reviewer','APPROVED','reviewed',record['regression_revision'])
    path=review_dir/(record['regression_id']+f"-r{record['regression_revision']}.json");path.write_text(json.dumps(decision))
    updated=next(x for x in policy.import_candidates() if x['regression_id']==record['regression_id'])
    assert updated['review_status']=='APPROVED'
    decision['candidate_sha256']='altered';path.write_text(json.dumps(decision))
    with pytest.raises(ValueError):policy.import_candidates()
