"""Pure Host negative acceptance. No historical reports or actual GPU are used."""
import copy,json
import pytest
from nr_ai_qa.regression_v2.policy import candidate_digest,review
from nr_ai_qa.regression_v2.review_store import validate_review,record_review,rebuild_index
from nr_ai_qa.regression_v2.selector import candidate_pool
from nr_ai_qa.regression_v2.case_registry import registry,verify_selection,MANDATORY
from nr_ai_qa.regression_v2.execution_plan import freeze,validate_plan,admit_case
from nr_ai_qa.regression_v2.provenance import digest


def candidate():
    c={'regression_id':'FIXTURE','regression_revision':2,'origin_anomaly_id':'NOISE-VARIANCE','evidence_digest':'a'*64,
       'evidence_ids':['E1'],'evidence_status':'EVIDENCE_QUALIFIED','change_categories':['ORACLE_CHANGE'],
       'affected_modules':['llr'],'required_oracle_ids':['PAIRED_LLR_DIFFERENCE'],'execution_type':'GPU_EXPERIMENT',
       'applicability_scope':'fixed numeric experiment','review_status':'PENDING_REVIEW','approved':False}
    c['candidate_sha256']=candidate_digest(c)
    return c


def frozen(scenario='noise'):
    rows=registry();ids=[cid for cid,r in rows.items() if set(r['targets'])&set(MANDATORY[scenario])]
    return freeze({'scenario':scenario,'change_id':'FIXTURE'},{'status':'SCENARIO_ANALYZED','mandatory_targets':MANDATORY[scenario]}, {'selected':ids}),rows


@pytest.mark.parametrize('update',[
 {'candidate_revision':True},{'candidate_revision':0},{'review_timestamp':'invalid'},
 {'review_timestamp':'2026-11-28T12:00:00'},{'reviewer_identifier':'   '},{'reason':'   '},
 {'candidate_sha256':'b'*64},{'evidence_digest':'b'*64},{'evidence_ids':[' ']},
 {'evidence_ids':[]},{'evidence_ids':[None]},])
def test_strict_review_input_and_current_revision_binding(update):
    c=candidate();r=review(c,'fixture-reviewer','APPROVED','temporary test',2)
    with pytest.raises(ValueError):validate_review(r|update,c)


def test_scope_expansion_requires_new_review_not_planner_enrichment():
    c=candidate();c['review']=review(c,'fixture','APPROVED','temporary',2);c.update(review_status='APPROVED',approved=True)
    assert not candidate_pool([c],{'category':'PHY_COMPONENT_CHANGE'},{'PAIRED_LLR_DIFFERENCE'})['approved']
    assert candidate_pool([c],{'category':'ORACLE_CHANGE'},{'PAIRED_LLR_DIFFERENCE'})['approved']
    changed=c|{'change_categories':['ORACLE_CHANGE','PHY_COMPONENT_CHANGE']}
    assert not candidate_pool([changed],{'category':'PHY_COMPONENT_CHANGE'},{'PAIRED_LLR_DIFFERENCE'})['approved']


def test_interrupted_review_index_rebuild_preserves_immutable_record(tmp_path,monkeypatch):
    import nr_ai_qa.regression_v2.review_store as module
    c=candidate();r=review(c,'fixture','APPROVED','temporary',2)
    original=module.os.replace
    monkeypatch.setattr(module.os,'replace',lambda *a:(_ for _ in ()).throw(OSError('simulated index write interruption')))
    with pytest.raises(OSError):record_review(tmp_path,r,c)
    raw=(tmp_path/'FIXTURE-r2.json').read_bytes()
    monkeypatch.setattr(module.os,'replace',original)
    assert rebuild_index(tmp_path)==[r]
    assert (tmp_path/'FIXTURE-r2.json').read_bytes()==raw


def test_independent_mapping_rejects_forged_llr_target():
    row=registry()['P01-GOLDEN']|{'targets':['llr_numerical_accuracy']}
    with pytest.raises(ValueError):verify_selection([row],['P01-GOLDEN'],['llr_numerical_accuracy'])


@pytest.mark.parametrize('mutation',['input','unplanned','duplicate','plan_hash'])
def test_plan_does_not_admit_modified_or_extra_execution(mutation):
    plan,rows=frozen();case=rows['P01-GOLDEN']['input']
    if mutation=='input':
        with pytest.raises(ValueError):admit_case(plan,'P01-GOLDEN',case|{'seed':1})
    elif mutation=='unplanned':
        with pytest.raises(ValueError):admit_case(plan,'P04-SISO',rows['P04-SISO']['input'])
    else:
        altered=copy.deepcopy(plan)
        if mutation=='duplicate':altered['entries'].append(altered['entries'][0])
        else:altered['plan_sha256']='0'*64
        with pytest.raises(ValueError):validate_plan(altered)


def test_golden_cannot_use_expected_detection_and_missing_oracle_cannot_pass():
    from nr_ai_qa.regression_v2.case_qualification import qualify_case
    c=registry()['P01-GOLDEN']['input'];row={'case_id':c['case_id'],'test_parameters':c,'status':'EXPECTED_DETECTION','actual_result':{}}
    out=qualify_case(row,c)
    assert out['status']=='BLOCKED' and not out['qualified']


@pytest.mark.parametrize('gpu,status,expected',[(False,None,'BLOCKED'),(True,'FAIL','FAIL')])
def test_experiment_return_cannot_self_qualify(gpu,status,expected):
    from nr_ai_qa.regression_v2.experiment_qualification import check_result,counters
    e=registry()['BG-DECODER'];d={'experiment_id':e['case_id'],'experiment':e['input'],'gpu_executed':gpu,'status':status}
    out=check_result(d,e);assert out['status']==expected and not out['qualified']
    assert counters([out])['qualified_experiments']==0
    assert counters([out])['actual_gpu_executions']==int(gpu)


def test_unknown_verified_path_cannot_reach_execution(tmp_path,monkeypatch):
    import nr_ai_qa.regression_v2.workflow_v241 as workflow
    from nr_ai_qa.regression_v2.impact import impact_from_manifest
    import hashlib
    (tmp_path/'unmapped.py').write_text('after');(tmp_path/'old.py').write_text('before')
    h=lambda name:hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()
    change={'source_type':'VERIFIED_MANIFEST','scenario':'noise','version_bindings':{'before':'a','after':'b'},
      'files':[{'path':'unmapped.py','before_snapshot':'old.py','before_sha256':h('old.py'),'after_sha256':h('unmapped.py')}]}
    assert impact_from_manifest(change,tmp_path)['status']=='IMPACT_REVIEW_REQUIRED'


def test_pending_experiment_cannot_formally_execute():
    from nr_ai_qa.regression_v2.experiment_qualification import qualify_experiment
    c=candidate();entry=registry()['NOISE-NUMERIC']
    with pytest.raises(ValueError):qualify_experiment(None,None,None,entry,candidate=c)


def test_reviewed_candidate_complete_qualification_path_uses_raw_verifier(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2.experiment_qualification import qualify_experiment
    import nr_ai_qa.investigation.reconcile as native
    c=candidate();c['review']=review(c,'fixture','APPROVED','isolated execution test',2);c.update(review_status='APPROVED',approved=True)
    entry=registry()['NOISE-NUMERIC'];result={'experiment_id':entry['case_id'],'experiment':entry['input'],'gpu_executed':True,
        'frames':[{'numeric_detector':True,'same_iq':True}]}
    (tmp_path/'result.json').write_text(json.dumps(result))
    # Explicit Host dispatcher fixture; this test does not assert a real GPU run.
    monkeypatch.setattr(native,'verify_experiment',lambda *a:json.loads((tmp_path/'result.json').read_text()))
    q=qualify_experiment(tmp_path,tmp_path,{},entry,result,candidate=c)
    assert q['qualified'] and q['status']=='EXPECTED_DETECTION'
    broken=result|{'status':'FAIL'};(tmp_path/'result.json').write_text(json.dumps(broken))
    q=qualify_experiment(tmp_path,tmp_path,{},entry,broken,candidate=c)
    assert not q['qualified'] and q['status']=='FAIL'
    (tmp_path/'result.json').unlink()
    assert qualify_experiment(tmp_path,tmp_path,{},entry,candidate=c)['status']=='EVIDENCE_INVALID'


def test_success_summary_without_oracle_or_evidence_is_blocked():
    from nr_ai_qa.regression_v2.outcomes import current_gate
    assert current_gate([{'status':'PASS','oracle_qualified':False,'evidence_qualified':True}])=='BLOCKED'


def test_awgn_inconclusive_is_measurement_only():
    from nr_ai_qa.regression_v2.case_qualification import qualify_case
    c=registry()['P03-SMOKE-HIGH']['input'];n=c['num_transport_blocks']
    out=qualify_case({'case_id':c['case_id'],'test_parameters':c,'status':'INCONCLUSIVE',
       'actual_result':{'samples':n,'allocation':{'tbs_bits':c['tb_size']},'frames':[{'valid_output':True} for _ in range(n)]}},c)
    assert out['status']=='WARN' and out['performance_qualified'] is False


def test_feedback_uses_new_evidence_and_never_double_counts():
    from nr_ai_qa.regression_v2.feedback_loop import run_feedback
    logs=[]
    def loader(r):return r if r.get('risk') else None
    def choose(events,seen):return [{'case_id':'NEIGHBOR'}] if 'NEIGHBOR' not in seen else []
    def execute(rows,n):logs.append(n);return [{'case_id':'NEIGHBOR','evidence_id':'new','risk':False}]
    trigger={'evidence_id':'fixture','trigger_source':'SYNTHETIC_TRIGGER','risk':True}
    out=run_feedback([trigger,trigger],loader,choose,execute,remaining_cases=1)
    assert logs==[1] and out['remaining_cases']==0 and len(out['rounds'])==1
    assert out['stop_reason']=='STOP_NO_NEW_RISK'
    assert run_feedback([trigger],loader,choose,execute,remaining_cases=0)['stop_reason']=='STOP_BUDGET_EXHAUSTED'
    assert run_feedback([trigger],lambda r:(_ for _ in ()).throw(ValueError('invalid evidence')),choose,execute)['stop_reason']=='STOP_EVIDENCE_REVIEW_REQUIRED'


def test_caller_qualified_boolean_is_not_real_evidence():
    from nr_ai_qa.regression_v2.adaptive_v241 import consider
    event={'status':'NEW_FUNCTIONAL_FAILURE','source':'REAL_GPU','evidence_ids':['invented'],'evidence_qualified':True,'module':'llr'}
    assert consider(event,{'llr':['neighbor']},set(),1)['status']=='EVIDENCE_INVALID'


def test_mandatory_missing_blocks_both_plan_and_gate():
    from nr_ai_qa.regression_v2.comparison import quality_verdicts
    rows=registry()
    with pytest.raises(ValueError):freeze({'scenario':'noise'},{'status':'IMPACT_REVIEW_REQUIRED','mandatory_targets':['pusch_golden']},{'selected':['P01-GOLDEN']})
    out=quality_verdicts(['PASS'],'COMPARABLE_EXACT','SYNTHETIC_CHANGE_SCENARIO',['UNCHANGED_PASS'],mandatory=['P01-GOLDEN','P02-CONSISTENCY'],completed=['P01-GOLDEN'])
    assert out['current']=='BLOCKED' and out['change_qualification']!='SCENARIO_VALIDATED'
    from nr_ai_qa.regression_v2.policy import gate
    assert gate(['PASS'],mandatory=['A','B'],completed=['A'])=='BLOCKED'


@pytest.mark.parametrize('mutation,expected',[
 ({'tb_sha256':None},'STATISTICAL_UNCERTAINTY'),
 ({'oracle_sha256':'different'},'STATISTICAL_UNCERTAINTY'),
 ({'tb_sha256':'different'},'COMPARABILITY_REVIEW_REQUIRED'),
 ({'sdk_commit':'different'},'COMPARABILITY_REVIEW_REQUIRED')])
def test_paired_tb_and_oracle_binding_prevent_product_regression_claim(mutation,expected):
    from nr_ai_qa.regression_v2.adaptive_v241 import paired_comparability
    a={'seed':1,'iq_sha256':'iq','sdk_commit':'sdk','tb_sha256':'tb','oracle_sha256':'oracle'}
    assert paired_comparability(a,a)=='COMPARABLE_PAIRED'
    assert paired_comparability(a,a|mutation)==expected
