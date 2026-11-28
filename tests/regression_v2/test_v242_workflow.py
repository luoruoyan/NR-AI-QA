"""Common orchestration tests with portable source/spec fixtures; no GPU calls."""
import json,shutil
from pathlib import Path
import pytest


def project(tmp_path,monkeypatch):
    import nr_ai_qa.qa.runner as runner
    from nr_ai_qa.regression_v2 import policy
    original=runner.ROOT
    for name in ('specs','configs'):
        shutil.copytree(original/name,tmp_path/name)
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(policy,'import_candidates',lambda:[])
    monkeypatch.setattr(policy,'derive_assets',lambda:[])
    from nr_ai_qa.ai.gpu_execution import GpuExecutor
    monkeypatch.setattr(GpuExecutor,'_run',lambda *a,**kw:pytest.fail('Host workflow called GPU'))
    return tmp_path


@pytest.mark.parametrize('scenario,count',[('noise',6),('bg',6),('harness',1)])
def test_unified_plan_contains_exact_registered_inputs_and_explicit_ldpc(tmp_path,monkeypatch,scenario,count):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    root=project(tmp_path,monkeypatch)
    out=execute('unit-plan',mode='deterministic',scenario=scenario,dry_run=True)
    assert out['status']=='DRY_RUN' and len(out['selected'])==count
    plan=json.loads((root/'reports/regression_v2/unit-plan/execution_plan.json').read_text())
    assert [e['case_id'] for e in plan['entries']]==out['selected']
    if scenario!='harness':assert any(e['case_id']=='GOLD-QPSK' and e['family']=='ldpc' for e in plan['entries'])


def test_host_execution_uses_common_gate_and_no_gpu(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    root=project(tmp_path,monkeypatch)
    out=execute('unit-harness',mode='deterministic',scenario='harness')
    assert out['status']=='COMPLETED' and out['actual_gpu_cases']==0
    assert out['verdicts']['current']=='PASS'
    evidence=root/'reports/regression_v2/unit-harness/evidence/HOST-BINDING.json'
    assert set(json.loads(evidence.read_text())['checks'])=={'case_binding','input_binding','probe_binding','evidence_binding','checkpoint','resume'}


def test_budget_or_unknown_verified_change_blocks_before_dispatch(tmp_path,monkeypatch):
    import hashlib
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    root=project(tmp_path,monkeypatch)
    assert execute('unit-budget',mode='deterministic',scenario='noise',max_cases=1)['status']=='PLAN_BLOCKED'
    (root/'unknown.py').write_text('new');(root/'old.py').write_text('old')
    h=lambda p:hashlib.sha256((root/p).read_bytes()).hexdigest()
    raw={'change_id':'UNMAPPED','source_type':'VERIFIED_MANIFEST','scenario':'noise','version_bindings':{'before':'a','after':'b'},
         'files':[{'path':'unknown.py','before_snapshot':'old.py','before_sha256':h('old.py'),'after_sha256':h('unknown.py')}]}
    out=execute('unit-unknown',mode='deterministic',supplied_change=raw,dry_run=True)
    assert out['status']=='PLAN_BLOCKED' and out['actual_gpu_cases']==0


def test_reviewed_candidate_has_own_mandatory_frozen_objective(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    from nr_ai_qa.regression_v2 import selector
    from nr_ai_qa.regression_v2.policy import candidate_digest,review
    root=project(tmp_path,monkeypatch)
    c={'regression_id':'REG-NOISE-INJECTION','regression_revision':2,'evidence_status':'EVIDENCE_QUALIFIED',
       'evidence_digest':'a'*64,'evidence_ids':['FIXTURE'],'change_categories':['CONFIG_CHANGE'],
       'affected_modules':['llr'],'required_oracle_ids':['PAIRED_LLR_DIFFERENCE'],'execution_type':'GPU_EXPERIMENT',
       'applicability_scope':'registered fixed experiment','review_status':'PENDING_REVIEW','approved':False}
    c['candidate_sha256']=candidate_digest(c);c['review']=review(c,'fixture','APPROVED','isolated test only',2)
    c.update(review_status='APPROVED',approved=True)
    monkeypatch.setattr(selector,'get_approved_regression_candidates',lambda *a:{'approved':[c],'pending':[]})
    out=execute('unit-approved',mode='deterministic',scenario='noise',dry_run=True)
    assert 'NOISE-NUMERIC' in out['selected'] and out['planned_gpu_cases']==13
    plan=json.loads((root/'reports/regression_v2/unit-approved/execution_plan.json').read_text())
    approved=next(e for e in plan['entries'] if e['case_id']=='NOISE-NUMERIC')
    assert approved['group']=='APPROVED_REGRESSION' and approved['repetitions']==1
    assert any(t.startswith('reviewed_candidate:') for t in approved['targets'])


def test_common_replay_advisor_format_is_accepted_without_network(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    root=project(tmp_path,monkeypatch)
    out=execute('unit-replay',mode='replay',scenario='noise',dry_run=True)
    assert out['status']=='DRY_RUN'
    response=json.loads((root/'reports/regression_v2/unit-replay/ai_response.json').read_text())
    assert response['mode']=='replay' and response['accepted'] and len(response['calls'])==1
