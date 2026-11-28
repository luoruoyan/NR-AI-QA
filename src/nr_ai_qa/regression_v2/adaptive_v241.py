"""Adaptive decision over caller-qualified evidence, never an SDK-defect verdict."""
TRIGGERS={'NEW_FUNCTIONAL_FAILURE','NEW_NUMERICAL_DEVIATION','UNEXPECTED_STATUS_CHANGE','NEW_ORACLE_DISAGREEMENT'}


def paired_comparability(before,after):
    for key in ('seed','iq_sha256','sdk_commit'):
        if before.get(key) is None or before.get(key)!=after.get(key):return 'COMPARABILITY_REVIEW_REQUIRED'
    if before.get('tb_sha256') and after.get('tb_sha256') and before['tb_sha256']!=after['tb_sha256']:
        return 'COMPARABILITY_REVIEW_REQUIRED'
    if any(not before.get(k) or before.get(k)!=after.get(k) for k in ('tb_sha256','oracle_sha256')):
        return 'STATISTICAL_UNCERTAINTY'
    return 'COMPARABLE_PAIRED'


def consider(observation,graph,already_verified,remaining_cases,*,_evidence_loader=None):
    if observation.get('status') not in TRIGGERS:return {'status':'NO_EXPANSION','targets':[]}
    if observation.get('evidence_qualified') is not True or not observation.get('evidence_ids') or observation.get('source') not in {'REAL_GPU','SYNTHETIC_SCENARIO'}:
        return {'status':'EVIDENCE_INVALID','targets':[]}
    if observation['source']=='REAL_GPU':
        if _evidence_loader is None:return {'status':'EVIDENCE_INVALID','targets':[]}
        try:
            if _evidence_loader(observation) is not True:return {'status':'EVIDENCE_INVALID','targets':[]}
        except (OSError,ValueError,KeyError,TypeError):return {'status':'EVIDENCE_INVALID','targets':[]}
    targets=sorted(set(graph.get(observation.get('module'),[]))-set(already_verified))
    if not targets:return {'status':'NO_NEW_RISK','targets':[]}
    if remaining_cases<=0:return {'status':'NOT_RUN_BUDGET','targets':targets}
    return {'status':'EXPANSION_REQUIRED','targets':targets[:min(remaining_cases,5)],'unselected_targets':targets[min(remaining_cases,5):],
            'trigger_source':observation['source']}


def handoff(observation,change_id):
    if observation.get('evidence_qualified') is not True or not observation.get('evidence_ids'):raise ValueError('Unqualified handoff')
    return {'change_id':change_id,'anomaly_id':'REGRESSION_INVESTIGATION_REQUIRED','module':observation['module'],
            'evidence_ids':observation['evidence_ids'],'failed_oracle':observation['oracle'],'review_status':'PENDING_REVIEW'}


def investigate_recorded_pair(before_folder,after_folder,*,remaining_cases,already_verified=()):
    """Requalify paired GPU records before proposing an expansion; never assert a defect."""
    import json
    from pathlib import Path
    from nr_ai_qa.qa.runner import ROOT
    from nr_ai_qa.investigation.reconcile import verify_experiment,sha
    base=(ROOT/'reports/investigation').resolve();folders=[Path(before_folder).resolve(),Path(after_folder).resolve()]
    results=[]
    for folder in folders:
        if not folder.is_relative_to(base) or len(folder.relative_to(base).parts)!=4 or folder.name!='NOISE-STAT':
            raise ValueError('Untrusted paired GPU evidence path')
        run_root=folder.parents[2];identity=json.loads((run_root/'run_identity.json').read_text())
        results.append(verify_experiment(run_root,folder,identity))
    if results[0]['experiment']!=results[1]['experiment']:raise ValueError('Experiment inputs differ')
    a,b=(x['frames'] for x in results)
    if len(a)!=len(b) or not a:raise ValueError('Sample counts differ')
    differences=[]
    comparability=[]
    for x,y in zip(a,b):
        if x['seed']!=y['seed'] or x['iq_sha256']!=y['iq_sha256']:raise ValueError('INPUT_NOT_COMPARABLE')
        bindings=[{'seed':frame['seed'],'iq_sha256':frame['iq_sha256'],'tb_sha256':frame.get('payload_sha256'),
                   'sdk_commit':result.get('environment',{}).get('commit'),'oracle_sha256':sha(folder/'oracle_source.txt')}
                  for frame,result,folder in zip((x,y),results,folders)]
        comparability.append(paired_comparability(*bindings))
        for name in ('clean_payload_error','biased_payload_error'):
            if x[name]!=y[name]:differences.append({'seed':x['seed'],'observation':name,'before':x[name],
                                                     'after':y[name],'iq_sha256':x['iq_sha256']})
    event={'status':'UNEXPECTED_STATUS_CHANGE' if differences else 'UNCHANGED','source':'REAL_GPU',
           'evidence_qualified':True,'module':'llr','oracle':'PAYLOAD_CRC','classification':'STATISTICAL_UNCERTAINTY',
           'evidence_ids':[str((p/'result.json').relative_to(ROOT)) for p in folders],
           'source_sha256':[sha(p/'oracle_source.txt') for p in folders],'differences':differences,
           'scope':'same seed and IQ hash; independently recorded TB hash unavailable; source versions may differ',
           'confirmed_product_defect':False}
    event['comparability_checks']=comparability
    def recheck(_):
        return all(verify_experiment(folder.parents[2],folder,json.loads((folder.parents[2]/'run_identity.json').read_text()))==value
                   for folder,value in zip(folders,results))
    decision=consider(event,{'llr':['receiver_configuration']},already_verified,remaining_cases,_evidence_loader=recheck)
    return {'observation':event,'decision':decision}
