"""Fixed experiment dispatch, evidence feedback and fail-closed recovery."""
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import time

from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.probe_pipeline import run_probe
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.investigation.ai_investigator import validate_response
from nr_ai_qa.investigation.cli import ROOT,load_run
from nr_ai_qa.investigation.experiments import catalog,validate_experiment
from nr_ai_qa.investigation.feedback import evaluate,next_experiments
from nr_ai_qa.investigation.reconcile import reconcile_orphan,verify_experiment,sha
from nr_ai_qa.investigation.registry import hypotheses


class DiagnosticUnavailable(RuntimeError):
    """The optional research-only GPU diagnostic is not distributed publicly."""


def diagnostic_availability(root):
    source = Path(root) / 'src/nr_ai_qa/investigation/gpu_experiments.py'
    return {'status': 'AVAILABLE' if source.is_file() else 'DIAGNOSTIC_UNAVAILABLE',
            'scope': 'optional research GPU experiment module'}


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_ai(root,mode):
    if mode=='deterministic': return []
    result=json.loads((root/f'ai_{mode}.json').read_text());calls=result.get('calls') or []
    if result.get('mode')!=mode or not calls or calls[-1]['mode']!=mode:
        raise ValueError('AI mode provenance mismatch')
    context_file=(sorted(root.glob('ai_context_live_attempt_*.json'))[-1] if mode=='live' else root/'ai_context.json')
    context=json.loads(context_file.read_text())
    context_sha=hashlib.sha256(json.dumps(context,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if calls[-1].get('context_sha256')!=context_sha: raise ValueError('AI context mismatch')
    if mode=='live' and (not calls[-1].get('request_sha256') or not calls[-1].get('response_sha256') or
                         not calls[-1].get('tokens') or calls[-1].get('structure_validation')!='ACCEPTED'):
        raise ValueError('Live call provenance incomplete')
    accepted,rejected=validate_response(result['response'],context,catalog())
    validation={'mode':mode,'accepted':accepted,'rejected':rejected}
    write_json(root/f'ai_validation_{mode}.json',validation)
    if mode=='live' or not (root/'ai_validation.json').exists():write_json(root/'ai_validation.json',validation)
    return accepted


def run_gpu(root,identity,round_id,eid,deadline):
    if diagnostic_availability(ROOT)['status'] != 'AVAILABLE':
        raise DiagnosticUnavailable('DIAGNOSTIC_UNAVAILABLE: optional research GPU module not installed')
    exp=validate_experiment(catalog()[eid],remaining_gpu=int(max(0,deadline-time.monotonic())),remaining_tb=128)
    if eid=='NOISE-STAT' and exp['tb_budget']>identity['budget']['max_statistical_tb']:
        raise ValueError('STATISTICAL_TB_BUDGET_EXCEEDED')
    folder=root/'rounds'/round_id/eid;folder.mkdir(parents=True,exist_ok=False)
    probe_case=None
    if eid.startswith('NOISE-'):
        cfg=exp['parameters'];probe_case=build_case(case_id=f'V23-PROBE-{eid}',mcs=cfg['mcs'],num_prbs=cfg['num_prbs'],
                    snr_db=cfg['snr_db'],seed=cfg['seed']).model_dump(mode='json')
        run_probe(ROOT,root,round_id,[probe_case],identity['model_sha256'],deadline)
    source=ROOT/'src/nr_ai_qa/investigation/gpu_experiments.py'
    (folder/'oracle_source.txt').write_bytes(source.read_bytes())
    launch={'run_id':identity['run_id'],'sdk_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
            'oracle_version':identity['oracle_version'],'experiment':exp,'experiment_sha256':canonical_hash(exp),
            'probe_case':probe_case,'sdk_probe_scope':'separate PUSCH API probe' if probe_case else 'direct BG native component API'}
    write_json(folder/'input.json',launch)
    log=folder/'container.log';cid=folder/'container.cid'
    argv=['scripts/run_qa_container.sh','-m','nr_ai_qa.investigation.gpu_experiments',
          '--experiment',eid,'--out',folder.relative_to(ROOT).as_posix()]
    env={k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ};env['NRQA_CONTAINER_CIDFILE']=str(cid)
    remaining=deadline-time.monotonic()
    if remaining<=0: raise TimeoutError('GPU_BUDGET_EXHAUSTED')
    with log.open('w') as stream:
        with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as process:
            try: rc=process.wait(timeout=min(remaining,exp['gpu_budget_seconds']))
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                GpuExecutor._cancel(process,cid,stream,env);raise
    if rc: raise RuntimeError(f'GPU experiment {eid} exited {rc}; see {log.relative_to(ROOT)}')
    data=verify_experiment(root,folder,identity)
    write_json(folder/'evidence_manifest.json',{'run_id':identity['run_id'],'experiment_id':eid,
        'input_sha256':sha(folder/'input.json'),'result_sha256':sha(folder/'result.json'),
        'log_sha256':sha(log),'completion_sha256':sha(folder/'gpu_completion.json'),
        'oracle_source_sha256':sha(folder/'oracle_source.txt'),'sdk_commit':identity['sdk_commit'],
        'model_sha256':identity['model_sha256'],'oracle_version':identity['oracle_version'],
        'qualification':'GPU_EVIDENCE_VALID'})
    return data


def write_state(root,identity,results,rounds,elapsed,stop):
    hyps,updates=evaluate(hypotheses(),results)
    write_json(root/'hypothesis_registry.json',hyps);write_json(root/'hypothesis_updates.json',updates)
    state={'run_id':identity['run_id'],'model_sha256':identity['model_sha256'],'sdk_commit':identity['sdk_commit'],
           'oracle_version':identity['oracle_version'],'completed':sorted(results),'rounds':rounds,'elapsed':elapsed,'stop_reason':stop}
    write_json(root/'investigation_checkpoint.json',state)
    write_json(root/'evidence_qualification.json',[{'experiment_id':eid,
        'qualification':'HOST_DOCUMENTED_INCOMPLETE' if eid=='HARNESS-AUDIT' else 'GPU_EVIDENCE_VALID'} for eid in sorted(results)])
    return updates


def report(root,identity,results,rounds,stop):
    updates=write_state(root,identity,results,rounds,0,stop)
    candidates=[{'regression_candidate_id':'REG-BG-COMPONENT','origin_anomaly_id':'BG-R067',
                 'origin_hypothesis_id':'H-BG-THRESHOLD','minimal_reproduction_case':'A=3824,R=0.67 component probe',
                 'required_oracle_ids':['BG_THRESHOLD','PARITY_ROW_ZERO'],'required_environment':'Aerial 26-2, fixed SDK, CUDA GPU',
                 'evidence_ids':['BG-COMPONENT'],'suggested_trigger_modules':['ldpc_base_graph'],
                 'classification':'COMPONENT_DIFFERENCE','review_status':'PENDING_REVIEW'},
                {'regression_candidate_id':'REG-NOISE-INJECTION','origin_anomaly_id':'NOISE-VARIANCE',
                 'origin_hypothesis_id':'H-NOISE-LLR-SCALING','minimal_reproduction_case':'same IQ, clean/repeat/+36 dB bias',
                 'required_oracle_ids':['PAIRED_LLR_DIFFERENCE'],'required_environment':'Aerial 26-2, fixed SDK, H20',
                 'evidence_ids':['NOISE-NUMERIC'],'suggested_trigger_modules':['pusch_equalizer'],
                 'classification':'CONTROLLED_INJECTION','review_status':'PENDING_REVIEW'},
                {'regression_candidate_id':'REG-HARNESS-CANDIDATE-ID','origin_anomaly_id':'HARNESS-CANDIDATE-ID',
                 'origin_hypothesis_id':'H-HARNESS','minimal_reproduction_case':'candidate_id binding in V2.2 runner',
                 'required_oracle_ids':['HARNESS_CALL_PATH'],'required_environment':'host Python',
                 'evidence_ids':['docs/v2_2_results.md'],'suggested_trigger_modules':['coverage_orchestrator'],
                 'classification':'HARNESS_DOCUMENTED_TRACEBACK_MISSING','review_status':'PENDING_REVIEW'}]
    candidates=[c for c in candidates if
                (c['regression_candidate_id']=='REG-HARNESS-CANDIDATE-ID' and 'HARNESS-AUDIT' in results) or
                (c['regression_candidate_id']=='REG-BG-COMPONENT' and 'BG-COMPONENT' in results) or
                (c['regression_candidate_id']=='REG-NOISE-INJECTION' and 'NOISE-NUMERIC' in results)]
    write_json(root/'regression_candidates.json',candidates)
    ai={}
    for mode in ('mock','replay','live'):
        f=root/f'ai_{mode}.json'
        if f.exists(): ai[mode]=json.loads(f.read_text())
    ai['live_attempts']=[json.loads(f.read_text()) for f in sorted(root.glob('ai_live_attempt_*.json'))]
    write_json(root/'ai_responses.json',ai)
    summary={'run_id':identity['run_id'],'stop_reason':stop,'completed_experiments':sorted(results),
             'rounds':rounds,'hypothesis_updates':updates,'live_verified':bool(ai.get('live',{}).get('accepted') and
             any('NOISE-NUMERIC' in r.get('experiments',[]) and 'NOISE-NUMERIC' in r.get('ai_selected',[])
                 for r in rounds)),
             'sdk_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
             'confirmed_product_defect':False}
    write_json(root/'workflow_summary.json',summary)
    sections=[('Anomalies',json.loads((root/'anomaly_registry.json').read_text())),('AI planning',ai),
              ('Anomaly timeline and rounds',rounds),('Hypothesis updates',updates),('Regression handoff',candidates)]
    if 'BG-DECODER' in results: sections.append(('BG decoder component observation',results['BG-DECODER']))
    if 'NOISE-STAT' in results: sections.append(('Paired noise statistics',results['NOISE-STAT']['paired_statistics']))
    if (root/'noise_scaling_reference.json').is_file():
        sections.append(('LLR scaling reference',json.loads((root/'noise_scaling_reference.json').read_text())))
    if 'HARNESS-AUDIT' in results: sections.append(('Host harness audit',results['HARNESS-AUDIT']))
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>V2.3 investigation</title>'+
        '<h1>Evidence-driven diagnostic investigation</h1><p>Controlled perturbations are not product defects.</p>'+
        ''.join('<h2>'+html.escape(k)+'</h2><pre>'+html.escape(json.dumps(v,indent=2,ensure_ascii=False))+'</pre>' for k,v in sections))
    return summary


def execute(run_id,mode):
    root,identity=load_run(run_id)
    if (root/'investigation_checkpoint.json').exists(): raise ValueError('Existing checkpoint; use resume')
    ai_fallback=None
    try: accepted=verify_ai(root,mode)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        accepted=[];ai_fallback=f'{type(exc).__name__}: {str(exc)[:180]}'
    if mode!='deterministic' and not accepted:
        ai_fallback=ai_fallback or 'No accepted diagnostic experiment; deterministic selection used.'
    order=[x['experiment_id'] for x in accepted]
    round1=[]
    for eid in order+['NOISE-NUMERIC','BG-COMPONENT']:
        if eid not in round1:round1.append(eid)
    if len(round1)>identity['budget']['max_experiments_per_round']:raise ValueError('Experiment budget exceeded')
    results={};rounds=[];start=time.monotonic();deadline=start+identity['budget']['max_gpu_seconds']
    first={'round_id':'round_01','trigger':'AI recommendation plus registered independent BG probe',
           'experiments':[],'failed':[],'ai_selected':[x['experiment_id'] for x in accepted],
           'ai_fallback':ai_fallback}
    rounds.append(first)
    write_state(root,identity,results,rounds,0,'RUNNING')
    for eid in round1:
        try:
            results[eid]=run_gpu(root,identity,'round_01',eid,deadline);first['experiments'].append(eid)
        except Exception as exc:
            first['failed'].append({'experiment_id':eid,'error':str(exc)[:500]})
        write_state(root,identity,results,rounds,time.monotonic()-start,'RUNNING')
    _,updates=evaluate(hypotheses(),results);second_ids=next_experiments(updates,set(results))
    write_json(root/'round_01_feedback.json',{'updates':updates,'next_experiments':second_ids,
        'decision_basis':'BG K discrepancy triggers decoder probe; observed LLR change triggers fixed paired confirmation.'})
    second={'round_id':'round_02','trigger':'deterministic evaluation of round-1 observations',
            'experiments':[],'failed':[],'planned':second_ids};rounds.append(second)
    for eid in second_ids:
        try:
            results[eid]=run_gpu(root,identity,'round_02',eid,deadline);second['experiments'].append(eid)
        except Exception as exc:
            second['failed'].append({'experiment_id':eid,'error':str(exc)[:500]})
        write_state(root,identity,results,rounds,time.monotonic()-start,'RUNNING')
    stop='COMPLETED_WITH_LIMITATIONS' if not first['failed'] and not second['failed'] else 'PARTIAL_EXPERIMENT_FAILURE'
    elapsed=time.monotonic()-start
    report(root,identity,results,rounds,stop)
    # Preserve the actual accumulated budget in the checkpoint.
    state=json.loads((root/'investigation_checkpoint.json').read_text());state['elapsed']=elapsed;write_json(root/'investigation_checkpoint.json',state)
    print(json.dumps({'run_id':run_id,'stop_reason':stop,'completed':sorted(results),'elapsed_seconds':round(elapsed,2)}))
    return int(stop!='COMPLETED_WITH_LIMITATIONS')


def resume(run_id):
    root,identity=load_run(run_id);checkpoint=root/'investigation_checkpoint.json'
    state=(json.loads(checkpoint.read_text()) if checkpoint.exists() else
           {'run_id':run_id,'sdk_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
            'oracle_version':identity['oracle_version'],'completed':[],'rounds':[],'elapsed':0.,'stop_reason':'RUNNING'})
    if any(state.get(k)!=identity[k] for k in ('run_id','sdk_commit','model_sha256','oracle_version')):
        raise ValueError('Checkpoint identity mismatch')
    results={};recovered=[];executed_after_resume=[]
    for folder in sorted((root/'rounds').glob('round_*/*')):
        if not folder.is_dir():continue
        if not (folder/'input.json').exists():
            if folder.name in catalog():raise ValueError('NEEDS_MANUAL_REVIEW: incomplete experiment directory')
            continue
        eid=folder.name
        if eid in results: raise ValueError('Duplicate experiment evidence')
        if eid=='HARNESS-AUDIT':
            from nr_ai_qa.investigation.host_audit import verify_host
            results[eid]=verify_host(root,folder,identity)
            if eid not in state['completed']:
                recovered.append({'status':'HOST_AUDIT_REGISTERED','experiment_id':eid})
            continue
        if eid not in state['completed']:
            reconciled=reconcile_orphan(root,folder,identity)
            recovered.append(reconciled)
            if reconciled['status'] not in ('RECOVERED_VALIDATED','ALREADY_COUNTED_NO_GPU_REEXECUTION'):
                write_json(root/'orphan_reconciliation.json',recovered);raise ValueError('NEEDS_MANUAL_REVIEW')
        results[eid]=verify_experiment(root,folder,identity)
    if not set(state['completed'])<=set(results): raise ValueError('Checkpoint evidence is missing')
    if recovered:write_json(root/'orphan_reconciliation.json',recovered)
    if recovered:
        for item in recovered:
            eid=item['experiment_id']
            folder=next((root/'rounds').glob(f'round_*/{eid}'))
            rid=folder.parent.name
            round_data=next((r for r in state['rounds'] if r['round_id']==rid),None)
            if item['status'] in ('RECOVERED_VALIDATED','ALREADY_COUNTED_NO_GPU_REEXECUTION') and state['stop_reason']=='RUNNING':
                completion=json.loads((folder/'gpu_completion.json').read_text())
                duration=completion.get('duration_seconds')
                if not isinstance(duration,(int,float)) or duration<0:
                    raise ValueError('NEEDS_MANUAL_REVIEW: orphan GPU duration unavailable for budget')
                state['elapsed']+=duration
                if eid.startswith('NOISE-') and not (round_data and round_data.get('experiments')):
                    probe=json.loads((folder.parent/'sdk_probe_manifest.json').read_text())
                    probe_duration=probe.get('duration_seconds')
                    if not isinstance(probe_duration,(int,float)) or probe_duration<0:
                        raise ValueError('NEEDS_MANUAL_REVIEW: orphan probe duration unavailable for budget')
                    state['elapsed']+=probe_duration
            if round_data is None:
                round_data={'round_id':rid,'trigger':'validated orphan recovery','experiments':[],'failed':[]}
                state['rounds'].append(round_data)
            if eid not in round_data['experiments']: round_data['experiments'].append(eid)
        write_state(root,identity,results,state['rounds'],state['elapsed'],state['stop_reason'])
    if state['stop_reason']=='RUNNING':
        if any(r.get('failed') for r in state['rounds']):raise ValueError('NEEDS_MANUAL_REVIEW: recorded experiment failure')
        if state['elapsed']>=identity['budget']['max_gpu_seconds']:
            write_state(root,identity,results,state['rounds'],state['elapsed'],'BUDGET_EXHAUSTED')
            print(json.dumps({'run_id':run_id,'status':'BUDGET_EXHAUSTED','recovered':recovered}));return 1
        start=time.monotonic();deadline=start+identity['budget']['max_gpu_seconds']-state['elapsed']
        first=next((r for r in state['rounds'] if r['round_id']=='round_01'),None)
        if first is None:
            first={'round_id':'round_01','trigger':'safe resume of initial plan','experiments':[],'failed':[],'ai_selected':[]}
            state['rounds'].append(first)
        for eid in ('NOISE-NUMERIC','BG-COMPONENT'):
            if eid in results:continue
            results[eid]=run_gpu(root,identity,'round_01',eid,deadline);first['experiments'].append(eid)
            executed_after_resume.append(eid)
            write_state(root,identity,results,state['rounds'],state['elapsed']+time.monotonic()-start,'RUNNING')
        _,updates=evaluate(hypotheses(),results);pending=next_experiments(updates,set(results))
        second=next((r for r in state['rounds'] if r['round_id']=='round_02'),None)
        if pending and second is None:
            second={'round_id':'round_02','trigger':'resumed evidence-driven feedback','experiments':[], 'failed':[],'planned':pending}
            state['rounds'].append(second)
        for eid in pending:
            results[eid]=run_gpu(root,identity,'round_02',eid,deadline);second['experiments'].append(eid)
            executed_after_resume.append(eid)
            write_state(root,identity,results,state['rounds'],state['elapsed']+time.monotonic()-start,'RUNNING')
        elapsed=state['elapsed']+time.monotonic()-start
        report(root,identity,results,state['rounds'],'COMPLETED_WITH_LIMITATIONS')
        updated=json.loads(checkpoint.read_text());updated['elapsed']=elapsed;write_json(checkpoint,updated)
    elif recovered:
        elapsed=state['elapsed'];report(root,identity,results,state['rounds'],state['stop_reason'])
        updated=json.loads(checkpoint.read_text());updated['elapsed']=elapsed;write_json(checkpoint,updated)
    verification={'run_id':run_id,'revalidated':sorted(results),'recovered':recovered,
                  'executed_after_resume':executed_after_resume,
                  'status':'RESUMED_WITH_NEW_EXPERIMENTS' if executed_after_resume else 'REVALIDATED_NO_REPEAT'}
    write_json(root/'resume_verification.json',verification)
    print(json.dumps(verification))
    return 0


def refresh_report(run_id):
    resume(run_id)
    root,identity=load_run(run_id);state=json.loads((root/'investigation_checkpoint.json').read_text());results={}
    for folder in sorted((root/'rounds').glob('round_*/*')):
        if not folder.is_dir() or not (folder/'input.json').exists():continue
        if folder.name=='HARNESS-AUDIT':
            from nr_ai_qa.investigation.host_audit import verify_host
            results[folder.name]=verify_host(root,folder,identity)
        else: results[folder.name]=verify_experiment(root,folder,identity)
    elapsed=state['elapsed'];summary=report(root,identity,results,state['rounds'],state['stop_reason'])
    checkpoint=json.loads((root/'investigation_checkpoint.json').read_text());checkpoint['elapsed']=elapsed
    write_json(root/'investigation_checkpoint.json',checkpoint)
    print(json.dumps({'report':str(root/'report.html'),'completed':summary['completed_experiments']}))
    return 0
