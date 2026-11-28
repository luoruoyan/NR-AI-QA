"""Bounded expansion for a clearly labeled host-only training scenario."""


def expansion(observation,remaining_cases):
    kind=observation.get('classification')
    if kind not in {'NEW_FUNCTIONAL_FAILURE','NEW_NUMERICAL_DEVIATION','UNEXPECTED_STATUS_CHANGE'}:
        return {'status':'NO_NEW_RISK','case_ids':[]}
    if observation.get('source')!='SYNTHETIC_SCENARIO':
        raise ValueError('Unqualified new evidence cannot drive expansion')
    if remaining_cases<1:return {'status':'NOT_RUN_BUDGET','case_ids':[],'remaining_risk':'receiver antenna configuration'}
    return {'status':'READY','case_ids':['P04-SISO'],'priority':'P1',
            'reason':'Explore receiver configuration adjacent to the labeled numerical scenario',
            'source':'SYNTHETIC_SCENARIO','not_a_product_defect':True}


def execute_demo(run_id):
    """Run one fixed, labeled host-fixture expansion; never classify the fixture as an SDK defect."""
    import hashlib
    import re
    import time
    from nr_ai_qa.ai.gpu_execution import GpuExecutor
    from nr_ai_qa.coverage_v2.evidence import canonical_sha256
    from nr_ai_qa.coverage_v2.hardening import tbs_trace
    from nr_ai_qa.coverage_v2.probe_pipeline import run_probe,verify_probe
    from nr_ai_qa.coverage_v2.reporting import write_json
    from nr_ai_qa.qa.coverage_registry import CoverageRegistry
    from nr_ai_qa.qa.runner import ROOT,validate_case
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',run_id):raise ValueError('Invalid run id')
    folder=ROOT/'reports/regression_v2'/run_id;folder.mkdir(parents=True,exist_ok=False)
    fixture={'classification':'NEW_NUMERICAL_DEVIATION','source':'SYNTHETIC_SCENARIO',
             'note':'controlled host fixture; no SDK failure is asserted'}
    selected=expansion(fixture,1);registry=CoverageRegistry()
    case=validate_case(registry.profiles['pusch']['P04-SISO']).model_dump(mode='json')
    model=hashlib.sha256((ROOT/'specs/coverage_models/pusch_v2_1.yaml').read_bytes()).hexdigest()
    deadline=time.monotonic()+120
    try:
        probe_root=ROOT/'reports/investigation'/('v24-expand-probe-'+run_id)
        run_probe(ROOT,probe_root,'round_01',[case],model,deadline)
        probe=verify_probe(probe_root/'rounds/round_01',model,[case])[case['case_id']]
        trace=tbs_trace(case['mcs'],case['num_prbs'])
        if probe['sdk_tbs']!=trace['expected_tbs'] or probe['input_sha256']!=canonical_sha256(case):raise ValueError('Probe binding or TBS mismatch')
        result=GpuExecutor(registry).regression('pusch',['P04-SISO'],ROOT/'reports/ai'/('v24-expand-'+run_id),deadline)
    except Exception as exc:
        write_json(folder/'adaptive_expansion.json',{'fixture':fixture,'selection':selected,'status':'BLOCKED','reason':str(exc)[:300]});raise
    result_status=result['records'][0]['status'] if len(result.get('records',[]))==1 else 'EVIDENCE_INVALID'
    record={'fixture':fixture,'selection':selected,'gpu_result':result,
            'sdk_probe':str((probe_root/'rounds/round_01').relative_to(ROOT)),
            'quality_gate':'WARN' if result_status=='PASS' else 'BLOCKED',
            'note':'Synthetic initial alert: this does not establish a real regression.'}
    write_json(folder/'adaptive_expansion.json',record)
    return {'run_id':run_id,'status':result_status,'quality_gate':record['quality_gate']}
