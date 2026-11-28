"""Bounded V2.4 runner reusing registered profiles, SDK probe and GPU executor."""
import hashlib
import json
from pathlib import Path
import re
import time

from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.coverage_v2.probe_pipeline import run_probe,verify_probe
from nr_ai_qa.coverage_v2.hardening import tbs_trace
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.qa.coverage_registry import CoverageRegistry
from nr_ai_qa.qa.runner import ROOT,validate_case
from nr_ai_qa.regression_v2.policy import validate_manifest,plan,verify_selection,import_candidates,gate

MODEL=ROOT/'specs/coverage_models/pusch_v2_1.yaml'


def check_bindings(x):
    if (set(x)!={'candidate_id','case_id','input_sha256','probe_case_id','probe_input_sha256','checkpoint_case_id'} or
        not all(isinstance(v,str) and v for v in x.values()) or
        x['case_id']!=x['probe_case_id'] or x['case_id']!=x['checkpoint_case_id'] or
        x['input_sha256']!=x['probe_input_sha256']): raise ValueError('Candidate, case, input, probe or checkpoint binding mismatch')
    return True


def _legacy_execute_noise(manifest,run_id,max_cases=20,max_gpu_seconds=600):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',run_id):raise ValueError('Invalid run ID')
    if max_gpu_seconds<=0 or max_gpu_seconds>600 or max_cases>20:raise ValueError('Budget out of bounds')
    change=validate_manifest(manifest)
    if change['scenario']!='noise':raise ValueError('This runner currently executes only the noise scenario')
    selection=plan(change,max_cases);verification=verify_selection(change,selection)
    if selection['status']=='PLAN_BLOCKED' or not verification['mandatory_complete']:raise ValueError('PLAN_BLOCKED')
    root=ROOT/'reports/regression_v2'/run_id;root.mkdir(parents=True,exist_ok=False)
    ai_root=ROOT/'reports/ai'/('v24-'+run_id)
    probe_root=ROOT/'reports/investigation'/('v24-probe-'+run_id)
    registry=CoverageRegistry();ids=selection['selected_case_ids'];cases=[validate_case(registry.profiles['pusch'][cid]).model_dump(mode='json') for cid in ids]
    model_hash=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    plan_hash=canonical_sha256(selection);change_hash=canonical_sha256(change)
    write_json(root/'change_manifest.json',change);(root/'change_manifest_sha256.txt').write_text(change_hash+'\n')
    write_json(root/'execution_plan.json',selection | {'plan_sha256':plan_hash,'max_gpu_seconds':max_gpu_seconds,'model_sha256':model_hash})
    write_json(root/'regression_candidates.json',import_candidates());write_json(root/'selection_coverage.json',verification)
    write_json(root/'selected_test_ids.json',ids);write_json(root/'mandatory_test_ids.json',selection['mandatory_case_ids'])
    write_json(root/'impact_graph_snapshot.json',selection['impact_graph']);write_json(root/'selection_rationale.json',selection['selected'])
    write_json(root/'unselected_tests.json',selection['unselected'])
    deadline=time.monotonic()+max_gpu_seconds
    try:
        run_probe(ROOT,probe_root,'round_01',cases,model_hash,deadline)
        probes=verify_probe(probe_root/'rounds/round_01',model_hash,cases)
        for case in cases:
            p=probes[case['case_id']];trace=tbs_trace(case['mcs'],case['num_prbs'])
            if (p['sdk_tbs']!=trace['expected_tbs'] or p['sdk_qm']!=trace['Qm'] or p['sdk_rate_numerator']/1024!=trace['target_code_rate']):raise ValueError('SDK probe differs from independent TBS oracle')
            check_bindings({'candidate_id':'legacy-profile:'+case['case_id'],'case_id':case['case_id'],
                'input_sha256':canonical_sha256(case),'probe_case_id':p['case_id'],
                'probe_input_sha256':p['input_sha256'],'checkpoint_case_id':case['case_id']})
        output=GpuExecutor(registry).regression('pusch',ids,ai_root,deadline)
    except Exception as exc:
        write_json(root/'quality_gate.json',{'quality_gate':'BLOCKED','reason':type(exc).__name__+': '+str(exc)[:300]})
        raise
    write_json(root/'gpu_execution_results.json',output)
    comparisons=[]
    for row in output.get('records',[]):
        old=registry.evidence['pusch'].get(row['case_id'],{});original=old.get('row',{})
        # Historical reports do not bind an oracle source digest; do not infer comparability.
        comparisons.append({'case_id':row['case_id'],'historical_status':old.get('status'),
            'current_status':row['status'],'historical_evidence':old.get('path'),
            'current_evidence':row['evidence_path'],'same_input':original.get('test_parameters')==row.get('test_parameters'),
            'status':'EVIDENCE_POLICY_CHANGE','reason':'Historical oracle source hash unavailable; direct baseline differential not qualified'})
    write_json(root/'baseline_comparison.json',comparisons)
    statuses=[]
    for row in output.get('records',[]):
        status=row['status']
        statuses.append('REGRESSION_PASS' if status=='PASS' else 'EXPECTED_CONTROLLED_DETECTION' if status=='EXPECTED_DETECTION' else 'STATISTICAL_INCONCLUSIVE' if status=='INCONCLUSIVE' else 'NEW_FUNCTIONAL_FAILURE' if status=='FAIL' else 'EVIDENCE_INVALID')
    if output.get('status') not in {'COMPLETED','COMPLETED_WITH_FINDINGS'} or len(statuses)!=len(ids):statuses.append('EVIDENCE_INVALID')
    # Historical differential and any pending impact targets prevent a full PASS claim.
    if comparisons:statuses.append('EVIDENCE_POLICY_CHANGE')
    if selection['unselected']:statuses.append('HUMAN_REVIEW_REQUIRED')
    quality={'quality_gate':gate(statuses),'statuses':statuses,'scope':'synthetic noise scenario; current registered legacy profile tests only',
        'sdk_probe':str((probe_root/'rounds/round_01').relative_to(ROOT)),'candidate_reviews':'PENDING_REVIEW',
        'change_sha256':change_hash,'plan_sha256':plan_hash}
    write_json(root/'quality_gate.json',quality)
    write_json(root/'workflow_summary.json',{'run_id':run_id,'source':change['source'],'plan':selection,
        'gpu_status':output['status'],'records':len(output.get('records',[])),'quality':quality,
        'ai_mode':'NOT_USED','sdk_probe_is_receiver_output':False})
    from nr_ai_qa.investigation.reconcile import sha
    protected=['execution_plan.json','change_manifest.json','gpu_execution_results.json','quality_gate.json']
    external=[r['evidence_path'] for r in output.get('records',[])]+[c['log'] for c in output.get('commands',[])]
    external+= [str((probe_root/'rounds/round_01'/name).relative_to(ROOT)) for name in
                ('probe_inputs.json','sdk_probe_raw.json','sdk_probe_results.json','sdk_probe_container.log','sdk_probe_manifest.json')]
    oracle_files=['src/nr_ai_qa/qa/pusch_oracle.py','src/nr_ai_qa/qa/oracle.py','src/nr_ai_qa/adapters/pusch_adapter.py']
    write_json(root/'run_checkpoint.json',{'run_id':run_id,'change_sha256':change_hash,'plan_sha256':plan_hash,
        'model_sha256':model_hash,'sdk_commit':'4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c',
        'protected_files':{name:sha(root/name) for name in protected},
        'external_evidence':{name:sha(ROOT/name) for name in external},
        'oracle_source':{name:sha(ROOT/name) for name in oracle_files},'probe_root':str(probe_root.relative_to(ROOT))})
    return quality


def validate_binding_set(records,registered):
    seen_candidates=set();seen_cases=set()
    for row in records:
        check_bindings(row)
        candidate=row['candidate_id'];case=row['case_id'];digest=row['input_sha256']
        if (candidate in seen_candidates or case in seen_cases or candidate not in registered or
            registered[candidate]!=(case,digest) or not re.fullmatch(r'[0-9a-f]{64}',digest)):
            raise ValueError('Unknown, duplicate or unbound candidate/case/input')
        seen_candidates.add(candidate);seen_cases.add(case)
    return True


def verify_checkpoint(folder,run_id):
    """Host hash check only: never authorizes reuse without GPU requalification."""
    from nr_ai_qa.investigation.reconcile import sha
    folder=Path(folder)
    state=json.loads((folder/'checkpoint.json').read_text())
    names={'execution_plan.json','change_manifest.json','gpu_execution_results.json'}
    if state.get('run_id')!=run_id or set(state.get('files',{}))!=names:
        raise ValueError('Checkpoint identity or files mismatch')
    if any(sha(folder/name)!=state['files'][name] for name in names):raise ValueError('Checkpoint hash mismatch')
    return {'status':'HOST_HASHES_VALID_GPU_REQUALIFICATION_REQUIRED'}


def resume_completed(run_id):
    """Requalify completed run without dispatching GPU; interrupted runs require review."""
    import subprocess
    from nr_ai_qa.investigation.reconcile import sha
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',run_id):raise ValueError('Invalid run ID')
    root=ROOT/'reports/regression_v2'/run_id
    try: state=json.loads((root/'run_checkpoint.json').read_text())
    except (OSError,ValueError):raise ValueError('NEEDS_MANUAL_REVIEW: checkpoint missing or invalid') from None
    if state.get('run_id')!=run_id:raise ValueError('Checkpoint run mismatch')
    for section,base in [('protected_files',root),('external_evidence',ROOT),('oracle_source',ROOT)]:
        for name,digest in state.get(section,{}).items():
            path=(base/name).resolve()
            if not path.is_relative_to(base.resolve()) or sha(path)!=digest:raise ValueError('Checkpoint artifact mismatch')
    if any(not state.get(section) for section in ('protected_files','external_evidence','oracle_source')):raise ValueError('Checkpoint binding incomplete')
    commit=subprocess.run(['git','-C',str(ROOT/'sdk/aerial-cuda-accelerated-ran'),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    if commit!=state['sdk_commit'] or hashlib.sha256(MODEL.read_bytes()).hexdigest()!=state['model_sha256']:
        raise ValueError('SDK or model mismatch')
    change=validate_manifest(json.loads((root/'change_manifest.json').read_text()))
    stored=json.loads((root/'execution_plan.json').read_text())
    selection={k:v for k,v in stored.items() if k not in {'plan_sha256','max_gpu_seconds','model_sha256'}}
    if canonical_sha256(change)!=state['change_sha256'] or canonical_sha256(selection)!=state['plan_sha256'] or not verify_selection(change,selection)['mandatory_complete']:
        raise ValueError('Change or selection mismatch')
    registry=CoverageRegistry();ids=selection['selected_case_ids']
    cases=[validate_case(registry.profiles['pusch'][cid]).model_dump(mode='json') for cid in ids]
    verify_probe(ROOT/state['probe_root']/'rounds/round_01',state['model_sha256'],cases)
    results=json.loads((root/'gpu_execution_results.json').read_text())
    if [r['case_id'] for r in results.get('records',[])]!=ids or any(r['test_parameters']!=case for r,case in zip(results['records'],cases)):
        raise ValueError('Saved GPU case binding mismatch')
    return {'run_id':run_id,'status':'REVALIDATED_NO_GPU_REPEAT','case_ids':ids}


def execute_noise(manifest,run_id,max_cases=20,max_gpu_seconds=600):
    from nr_ai_qa.regression_v2.workflow_v241 import execute
    return execute(run_id,mode='deterministic',max_gpu_seconds=max_gpu_seconds,max_cases=max_cases,
                   provenance_policy='core-runtime',supplied_change=manifest,scenario=manifest['scenario'])
