"""Evidence journal recovery: caller must requalify raw GPU artifacts."""
import hashlib
import json
from pathlib import Path


def reconcile(folder,identity,qualifier):
    folder=Path(folder).resolve()
    try:
        j=json.loads((folder/'journal.json').read_text())
        keys={'run_id','change_sha256','plan_sha256','sdk_commit','oracle_sha256','case_id','input_sha256','probe_sha256'}
        if set(identity)!=keys or any(not identity[k] or j.get(k)!=identity[k] for k in keys):raise ValueError('Identity mismatch')
        files=j.get('files')
        if not isinstance(files,dict) or not files:raise ValueError('No evidence bindings')
        for name,want in files.items():
            p=(folder/name).resolve()
            if not p.is_relative_to(folder) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:
                raise ValueError('Evidence mismatch')
        if qualifier(folder,j) is not True:raise ValueError('Raw evidence requalification failed')
        checkpoint=folder/'recovered_checkpoint.json'
        digest=hashlib.sha256((folder/'journal.json').read_bytes()).hexdigest()
        if checkpoint.exists():
            prior=json.loads(checkpoint.read_text())
            if prior.get('journal_sha256')!=digest or prior.get('identity')!=identity:raise ValueError('Checkpoint mismatch')
            return {'status':'ALREADY_COUNTED_NO_REEXECUTION','case_id':identity['case_id']}
        with checkpoint.open('x') as f:json.dump({'identity':identity,'journal_sha256':digest},f,sort_keys=True)
        return {'status':'RECOVERED_VALIDATED','case_id':identity['case_id']}
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return {'status':'NEEDS_MANUAL_REVIEW','reason':str(exc)[:250]}


def demonstrate_real_case(workflow_root,baseline_id,change,plan):
    """Copy real qualified evidence into a synthetic checkpoint-loss window; no GPU is rerun."""
    import shutil
    from nr_ai_qa.qa.runner import ROOT
    from nr_ai_qa.regression_v2.baseline import _id,_requalify
    from nr_ai_qa.regression_v2.provenance import digest
    q,cases,results,paths=_requalify(_id(baseline_id))
    case=next(c for c in cases['pusch'] if c['case_id']=='P01-GOLDEN');p=paths[case['case_id']]
    folder=Path(workflow_root)/'orphan_demo';folder.mkdir(parents=True,exist_ok=False)
    (folder/'input.json').write_text(json.dumps(case,sort_keys=True))
    shutil.copyfile(ROOT/p['evidence'],folder/'evidence.json');shutil.copyfile(ROOT/p['arrays'],folder/'arrays.npz')
    shutil.copyfile(ROOT/q['probe_path']/'rounds/round_01/sdk_probe_manifest.json',folder/'probe_manifest.json')
    identity={'run_id':Path(workflow_root).name,'change_sha256':digest(change),'plan_sha256':digest(plan),
              'sdk_commit':q['sdk_commit'],'oracle_sha256':q['source_sha256'],'case_id':case['case_id'],
              'input_sha256':digest(case),'probe_sha256':q['probe_manifest_sha256']}
    files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('input.json','evidence.json','arrays.npz','probe_manifest.json')}
    (folder/'journal.json').write_text(json.dumps(identity|{'files':files,'source':'REAL_GPU_EVIDENCE_SYNTHETIC_CHECKPOINT_LOSS'},sort_keys=True))
    def qualify(path,j):
        q2,cs,_,ps=_requalify(_id(baseline_id));x=ps[case['case_id']]
        return (q2['source_sha256']==j['oracle_sha256'] and q2['probe_manifest_sha256']==j['probe_sha256'] and
                digest(json.loads((path/'input.json').read_text()))==j['input_sha256'] and
                hashlib.sha256((path/'evidence.json').read_bytes()).hexdigest()==x['evidence_sha256'] and
                hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest()==x['arrays_sha256'])
    first=reconcile(folder,identity,qualify);second=reconcile(folder,identity,qualify)
    result={'trigger':'SYNTHETIC_CHECKPOINT_LOSS','evidence_source':'REAL_GPU','first':first,'second':second,
            'baseline_id':baseline_id,'new_gpu_executions':0}
    (folder/'recovery_result.json').write_text(json.dumps(result,indent=2))
    return result
