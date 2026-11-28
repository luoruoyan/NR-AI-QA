"""Read-only harness incident audit; missing original traceback stays unresolved."""
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.investigation.cli import ROOT,load_run
from nr_ai_qa.investigation.experiments import catalog,validate_experiment
from nr_ai_qa.investigation.reconcile import sha


def verify_host(root,folder,identity):
    folder=Path(folder).resolve();root=Path(root).resolve()
    if not folder.is_relative_to(root/'rounds'):raise ValueError('Host evidence path escape')
    launch=json.loads((folder/'input.json').read_text());result=json.loads((folder/'result.json').read_text())
    manifest=json.loads((folder/'evidence_manifest.json').read_text())
    if (launch['run_id']!=identity['run_id'] or launch['model_sha256']!=identity['model_sha256'] or
        launch['sdk_commit']!=identity['sdk_commit'] or launch['oracle_version']!=identity['oracle_version'] or
        launch['experiment']!=validate_experiment(catalog()['HARNESS-AUDIT']) or
        manifest['input_sha256']!=sha(folder/'input.json') or manifest['result_sha256']!=sha(folder/'result.json') or
        manifest['source_sha256']!=sha(folder/'host_source.txt') or result['original_traceback_available'] is not False or
        result['classification']!='UNRESOLVED'):
        raise ValueError('Host audit provenance mismatch')
    for item in result['source_files']:
        path=(ROOT/item['path']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path)!=item['sha256']:
            raise ValueError('Host audit historical source changed')
    return result


def execute(run_id):
    root,identity=load_run(run_id);folder=root/'rounds/round_03/HARNESS-AUDIT'
    folder.mkdir(parents=True,exist_ok=False)
    exp=validate_experiment(catalog()['HARNESS-AUDIT'])
    source=ROOT/'src/nr_ai_qa/coverage_v2/adaptive_runner.py'
    text=source.read_text();(folder/'host_source.txt').write_text(text)
    prior='reports/coverage_v2/v22-smoke-20261127/cases/V22-M4-P32-D41-R1/runner/results.json'
    later='reports/coverage_v2/v22-smoke2-20261127/workflow_summary.json'
    doc='docs/v2_2_results.md'
    files=[{'path':p,'sha256':sha(ROOT/p)} for p in (prior,later,doc)]
    later_result=json.loads((ROOT/later).read_text());before_result=json.loads((ROOT/prior).read_text())
    result={'experiment_id':'HARNESS-AUDIT','classification':'UNRESOLVED','investigation_status':'NEEDS_HUMAN_REVIEW',
       'documented_classification':'HARNESS_DEFECT','original_traceback_available':False,
       'first_gpu_case_recorded':bool(before_result),'later_smoke_cases':later_result.get('gpu_cases'),
       'later_smoke_verified':later_result.get('actual_new_verified'),
       'current_candidate_lookup_observed':"probes.get(c['candidate_id'])" in text,
       'source_files':files,'limitation':'Documented host exception; original host traceback is not persisted in the run directory.'}
    write_json(folder/'input.json',{'run_id':run_id,'model_sha256':identity['model_sha256'],
        'sdk_commit':identity['sdk_commit'],'oracle_version':identity['oracle_version'],'experiment':exp})
    write_json(folder/'result.json',result)
    write_json(folder/'evidence_manifest.json',{'input_sha256':sha(folder/'input.json'),
        'result_sha256':sha(folder/'result.json'),'source_sha256':sha(folder/'host_source.txt')})
    verify_host(root,folder,identity)
    print(json.dumps({'experiment_id':'HARNESS-AUDIT','status':'NEEDS_HUMAN_REVIEW','original_traceback_available':False}))
    return 0
