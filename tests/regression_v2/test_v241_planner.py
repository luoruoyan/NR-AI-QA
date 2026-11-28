import pytest
from nr_ai_qa.regression_v2.impact import analyze_change, verify_manifest
from nr_ai_qa.regression_v2.selector import select,verify,approved_candidates


def _reviewed():
    from nr_ai_qa.regression_v2.policy import candidate_digest,review
    c={'regression_id':'REG-NOISE-INJECTION','origin_anomaly_id':'NOISE-VARIANCE',
       'regression_revision':2,'evidence_digest':'a'*64,'evidence_ids':['E1'],
       'evidence_status':'EVIDENCE_QUALIFIED','change_categories':['CONFIG_CHANGE'],
       'required_oracle_ids':['PAIRED_LLR_DIFFERENCE'],'affected_modules':['llr'],
       'execution_type':'GPU_EXPERIMENT','applicability_scope':'fixed noise experiment',
       'review_status':'PENDING_REVIEW','approved':False}
    c['candidate_sha256']=candidate_digest(c)
    c['review']=review(c,'fixture-reviewer','APPROVED','isolated fixture',2)
    c.update(review_status='APPROVED',approved=True)
    return c


def test_change_propagation_and_unmapped():
    noise=analyze_change({'scenario':'noise','changed_paths':['src/nr_ai_qa/adapters/pusch_adapter.py'],'source':'SYNTHETIC_CHANGE_SCENARIO'})
    assert {'equalization','llr','payload_crc','bler'}<=set(noise['affected_modules'])
    bg=analyze_change({'scenario':'bg','changed_paths':['src/nr_ai_qa/qa/oracle.py'],'source':'SYNTHETIC_CHANGE_SCENARIO'})
    assert 'wrapper_slice' in bg['affected_modules']
    unknown=analyze_change({'changed_paths':['unknown.py'],'source':'VERIFIED_CHANGE'})
    assert unknown['status']=='IMPACT_REVIEW_REQUIRED'


def test_approval_is_revision_and_evidence_bound():
    candidate=_reviewed()
    assert approved_candidates([candidate],{'category':'CONFIG_CHANGE'}, {'PAIRED_LLR_DIFFERENCE'})==[candidate]
    assert not approved_candidates([candidate|{'review_status':'PENDING_REVIEW'}],{'category':'CONFIG_CHANGE'}, {'O'})
    assert not approved_candidates([candidate|{'review_status':'DISABLED'}],{'category':'CONFIG_CHANGE'}, {'O'})


def test_mandatory_set_cover_and_independent_verifier():
    pool=[{'case_id':'gold','targets':['g'],'cost':2,'priority':'P0'}, {'case_id':'direct','targets':['d','p'],'cost':1,'priority':'P0'}, {'case_id':'extra','targets':['p'],'cost':1,'priority':'P1'}]
    result=select(pool,{'g','d'},max_cost=3,registry_rows={c['case_id']:c for c in pool})
    assert set(result['selected'])=={'gold','direct'} and result['status']=='READY'
    assert verify(pool,result['selected'],{'g','d'},registry_rows={c['case_id']:c for c in pool})['mandatory_complete']
    assert select(pool,{'g','d'},max_cost=2,registry_rows={c['case_id']:c for c in pool})['status']=='PLAN_BLOCKED'
    with pytest.raises(ValueError):verify(pool,['invented'],{'g'})


def test_verified_manifest_requires_actual_snapshot_bytes(tmp_path):
    import hashlib
    before=b'old';after=b'new'
    (tmp_path/'before.txt').write_bytes(before);(tmp_path/'current.txt').write_bytes(after)
    h=lambda x:hashlib.sha256(x).hexdigest()
    item={'source_type':'VERIFIED_MANIFEST','version_bindings':{'before':'fixture-v1','after':'fixture-v2'},
          'files':[{'path':'current.txt','before_snapshot':'before.txt','before_sha256':h(before),'after_sha256':h(after)}]}
    assert verify_manifest(item,tmp_path)['qualification']=='SNAPSHOT_VERIFIED'
    with pytest.raises(ValueError):verify_manifest(item|{'files':[item['files'][0]|{'before_snapshot':'../escape'}]},tmp_path)


def test_approved_candidate_enters_formal_pool_without_pending_leak():
    from nr_ai_qa.regression_v2.selector import candidate_pool
    c=_reviewed()
    out=candidate_pool([c],{'category':'CONFIG_CHANGE'}, {'PAIRED_LLR_DIFFERENCE'})
    assert out['approved'][0]['regression_id']==c['regression_id']
    out=candidate_pool([c|{'review_status':'PENDING_REVIEW'}],{'category':'CONFIG_CHANGE'}, {'PAIRED_LLR_DIFFERENCE'})
    assert not out['approved'] and out['pending']


def test_optional_coverage_is_cost_bounded_after_mandatory():
    pool=[{'case_id':'gold','targets':['g'],'cost':2,'priority':'P0'},
          {'case_id':'high','targets':['x','y'],'cost':1,'priority':'P1'},
          {'case_id':'low','targets':['z'],'cost':4,'priority':'P2'}]
    result=select(pool,{'g'},max_cost=3,registry_rows={c['case_id']:c for c in pool})
    assert result['selected']==['gold','high']
    assert result['estimated_cost']==3


def test_approved_case_maps_to_fixed_executable_not_shell():
    from nr_ai_qa.regression_v2.workflow_v241 import approved_experiment_ids
    approved=[_reviewed()]
    assert approved_experiment_ids(approved)==['NOISE-NUMERIC']
    with pytest.raises(ValueError):approved_experiment_ids([{'regression_id':'UNREGISTERED','review_status':'APPROVED'}])
    with pytest.raises(ValueError):approved_experiment_ids([{'regression_id':'REG-NOISE-INJECTION','review_status':'PENDING_REVIEW'}])


def test_public_approved_lookup_reads_only_verified_bank(monkeypatch):
    from nr_ai_qa.regression_v2 import policy,selector
    candidate=_reviewed()
    monkeypatch.setattr(policy,'import_candidates',lambda:[candidate])
    monkeypatch.setattr(policy,'derive_assets',lambda:[])
    out=selector.get_approved_regression_candidates({'category':'CONFIG_CHANGE'},{'PAIRED_LLR_DIFFERENCE'})
    assert out['approved'][0]['regression_id']=='REG-NOISE-INJECTION'


def test_impact_obligations_come_from_fixed_pusch_model():
    out=analyze_change({'scenario':'noise','changed_paths':['src/nr_ai_qa/adapters/pusch_adapter.py'],'source':'SYNTHETIC_CHANGE_SCENARIO'})
    ids={x['obligation_id'] for x in out['affected_obligations']}
    assert 'IO-FUSED-SEPARABLE' in ids
    assert all(x['required_oracle_checks'] for x in out['affected_obligations'])
