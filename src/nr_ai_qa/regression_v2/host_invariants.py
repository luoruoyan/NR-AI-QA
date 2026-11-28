"""Executed Host contract objectives, using explicitly synthetic illegal fixtures."""
from copy import deepcopy
from nr_ai_qa.regression_v2.execution import validate_binding_set
from nr_ai_qa.regression_v2.provenance import digest


def run(entry,plan,registry_rows=None):
    from nr_ai_qa.regression_v2.execution_plan import admit_case,validate_plan
    admit_case(plan,entry['case_id'],entry['input'],registry_rows)
    h=digest({'input':'synthetic host fixture'})
    valid={'candidate_id':'FIXTURE','case_id':'CASE','input_sha256':h,'probe_case_id':'CASE','probe_input_sha256':h,'checkpoint_case_id':'CASE'}
    registered={'FIXTURE':('CASE',h)};validate_binding_set([valid],registered)
    checks={};mutants={'case_binding':{'candidate_id':'UNKNOWN'},'input_binding':{'input_sha256':'0'*64},
                      'probe_binding':{'probe_case_id':'WRONG'},'checkpoint':{'checkpoint_case_id':'WRONG'}}
    for target,mutation in mutants.items():
        try:validate_binding_set([valid|mutation],registered);checks[target]=False
        except ValueError:checks[target]=True
    import tempfile,json,hashlib
    from pathlib import Path
    from nr_ai_qa.regression_v2.execution import verify_checkpoint
    with tempfile.TemporaryDirectory(prefix='nrqa-host-contract-') as temp:
        folder=Path(temp);names=('execution_plan.json','change_manifest.json','gpu_execution_results.json')
        for name in names:(folder/name).write_text(json.dumps({'source':'SYNTHETIC_HOST_FIXTURE','binding':valid}))
        sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        (folder/'checkpoint.json').write_text(json.dumps({'run_id':'HOST-FIXTURE','files':{n:sha(folder/n) for n in names}}))
        verify_checkpoint(folder,'HOST-FIXTURE')
        (folder/'gpu_execution_results.json').write_text(json.dumps({'binding':valid|{'case_id':'WRONG'}}))
        try:verify_checkpoint(folder,'HOST-FIXTURE');checks['evidence_binding']=False
        except ValueError:checks['evidence_binding']=True
    corrupt=deepcopy(plan);corrupt['entries'][0]['input_sha256']='0'*64
    try:validate_plan(corrupt,registry_rows);checks['resume']=False
    except ValueError:checks['resume']=True
    return {'case_id':entry['case_id'],'status':'PASS' if all(checks.values()) else 'FAIL','actual_execution':True,
            'gpu_executed':False,'source':'HOST','input_sha256':entry['input_sha256'],'plan_sha256':plan['plan_sha256'],
            'checks':checks,'oracle_qualified':all(checks.values()),'evidence_qualified':True,
            'observed_oracles':['HARNESS_CALL_PATH'],'fixture_source':'SYNTHETIC_HOST_CONTRACT_FIXTURES',
            'historical_traceback':'NOT_AVAILABLE_NOT_RECONSTRUCTED'}
