"""A plan-admitted batch delegates to the existing GPU, Probe and diagnostic runners."""
import json,time
from pathlib import Path
from nr_ai_qa.regression_v2.execution_plan import admit_case
from nr_ai_qa.regression_v2.case_qualification import qualify_case
from nr_ai_qa.regression_v2.provenance import digest
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.qa.runner import ROOT


def execute_profiles(plan,entries,root,deadline,registry_rows=None):
    from nr_ai_qa.ai.gpu_execution import GpuExecutor
    from nr_ai_qa.qa.coverage_registry import CoverageRegistry
    from nr_ai_qa.regression_v2.baseline import capture_source,verified_runtime_trace
    from nr_ai_qa.regression_v2.runtime_preflight import run_image_preflight
    from nr_ai_qa.regression_v2.core_provenance import qualify_core
    from nr_ai_qa.coverage_v2.probe_pipeline import run_probe,verify_probe
    from nr_ai_qa.coverage_v2.hardening import tbs_trace
    before,_,_=capture_source(root/'runtime','before','core-runtime');write_json(root/'source_manifest.json',before)
    tag='-'.join(root.relative_to(ROOT/'reports/regression_v2').parts)
    preflight=ROOT/'reports/investigation'/('v242-runtime-'+tag)
    image_paths=[p for p in json.loads((ROOT/'configs/regression_v2/runtime_paths_v241.json').read_text())['paths'] if Path(p).name.startswith(('libcuda.so','libcudart.so'))]
    image_before=run_image_preflight(ROOT,preflight,'before',image_paths,deadline)
    pusch=[e['input'] for e in entries if e['family']=='pusch']
    if pusch:
        model=digest({'registry':plan['registry_sha256']})
        probe=ROOT/'reports/investigation'/('v242-probe-'+tag)
        run_probe(ROOT,probe,'round_01',pusch,model,deadline);actual=verify_probe(probe/'rounds/round_01',model,pusch)
        for c in pusch:
            p=actual[c['case_id']];t=tbs_trace(c['mcs'],c['num_prbs'])
            if p['sdk_tbs']!=t['expected_tbs'] or p['sdk_qm']!=t['Qm'] or p['sdk_rate_numerator']/1024!=t['target_code_rate']:raise ValueError('SDK probe disagreement')
    results=[];inventories=[];environments=[]
    for family in ('pusch','ldpc'):
        batch=[e for e in entries if e['family']==family]
        if not batch:continue
        for e in batch:admit_case(plan,e['case_id'],e['input'],registry_rows)
        ids=[e['case_id'] for e in batch];folder=ROOT/'reports/ai'/('v242-'+tag)/family
        args=['--suite',family]
        for cid in ids:args+=['--case',cid]
        args+=['--runtime-inventory','--capture-passing-arrays']
        out=GpuExecutor(CoverageRegistry())._run(args,folder,ids,deadline,expected_cases={e['case_id']:e['input'] for e in batch})
        write_json(root/(family+'_gpu_results.json'),out)
        if len(out.get('records',[]))!=len(batch):raise ValueError('GPU result set missing')
        inventories.append(json.loads((folder/'runtime_loaded.json').read_text()))
        for row,e in zip(out['records'],batch):
            q=qualify_case(row,e['input'],project=ROOT)
            if not set(e['required_oracles'])<=set(q['observed_oracles']):q.update(status='BLOCKED',qualified=False)
            q.update(actual_execution=True,gpu_executed=row['real_gpu'],evidence_path=row['evidence_path'],
                     input_sha256=e['input_sha256'],plan_sha256=plan['plan_sha256'],source='REAL_GPU')
            environments.append(row['actual_result']['environment']);results.append(q)
    after,_,_=capture_source(root/'runtime','after','core-runtime');write_json(root/'source_manifest_after.json',after)
    image_after=run_image_preflight(ROOT,preflight,'after',image_paths,deadline)
    core=qualify_core(before,after,inventories,image_before,image_after,environments);write_json(root/'core_runtime_qualification.json',core)
    if core['status']!='CORE_RUNTIME_QUALIFIED':
        for r in results:r.update(status='EVIDENCE_INVALID',qualified=False)
    return results
