"""Budgeted coverage feedback loop over the existing GPU and oracle entry points."""
import json
import time
import html
import hashlib
from pathlib import Path

from nr_ai_qa.ai.coverage_planner import validate_response, validate_planning_provenance
from nr_ai_qa.coverage_v2.cli import ROOT
from nr_ai_qa.coverage_v2.executor import CoverageExecutor
from nr_ai_qa.coverage_v2.hardening import audit_obligation
from nr_ai_qa.coverage_v2.probe_pipeline import run_probe, verify_probe
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.coverage_v2.v22_cli import load_run


def save_snapshot(root, obligations, statuses, before, rounds, records, audits, stop_reason):
    by_case={r['case_id']:r for r in records}
    ai_path=root/'ai_live.json'
    ai=json.loads(ai_path.read_text()) if ai_path.is_file() else {}
    for index, info in enumerate(rounds):
        folder=root/'rounds'/info['round_id']
        manifest_path=folder/'sdk_probe_manifest.json'
        if manifest_path.is_file():
            manifest=json.loads(manifest_path.read_text())
            info['input_sha256']=manifest['input_sha256']
            info['probe_sha256']=manifest['result_sha256']
        info['oracle_status']={cid:by_case[cid]['status'] for cid in info['executed_case_ids'] if cid in by_case}
        info['actual_gain']=len(info['new_verified_obligations'])
        info['rejected_candidate_ids']=[x['candidate_id'] for x in ai.get('rejected',[]) if 'candidate_id' in x] if index==0 else []
        info['llm_usage']=ai.get('calls',[]) if index==0 else []
        info['stop_reason']=(stop_reason if index==len(rounds)-1 and stop_reason!='RUNNING' else 'CONTINUE')
        write_json(folder/'round_result.json',info)
    categories={}
    for kind in ('RULE','PARAMETER','PAIRWISE','THREE_WAY','FAULT_DETECTION'):
        ids=[oid for oid,o in obligations.items() if o['coverage_type']==kind and statuses[oid] not in ('PENDING_SPEC_REVIEW','OUT_OF_SCOPE')]
        categories[kind]={'target_count':len(ids), 'verified_pass_count':sum(statuses[x]=='VERIFIED_PASS' for x in ids),
                          'verified_fail_count':sum(statuses[x]=='VERIFIED_FAIL' for x in ids),
                          'unsatisfied_obligation_ids':[x for x in ids if statuses[x]!='VERIFIED_PASS']}
    gaps=[obligations[oid] | {'state':s} for oid,s in statuses.items()
          if s not in ('VERIFIED_PASS','OUT_OF_SCOPE','PENDING_SPEC_REVIEW')]
    by_source={}
    for kind in ('RULE','PARAMETER','PAIRWISE','THREE_WAY','FAULT_DETECTION'):
        by_source[kind]={}
        for source in ('3GPP_REQUIREMENT','SDK_INTERFACE_CONTRACT','TEST_ASSUMPTION'):
            ids=[oid for oid,o in obligations.items() if o['coverage_type']==kind and o['category']==source
                 and statuses[oid] not in ('PENDING_SPEC_REVIEW','OUT_OF_SCOPE')]
            by_source[kind][source]={'target_count':len(ids),
                'verified_pass_count':sum(statuses[x]=='VERIFIED_PASS' for x in ids),
                'verified_fail_count':sum(statuses[x]=='VERIFIED_FAIL' for x in ids)}
    write_json(root/'coverage_snapshot_after.json',{'categories':categories,'coverage_by_source':by_source,
                                                      'model_sha256':before['model_sha256'],
                                                      'status_by_obligation':statuses})
    write_json(root/'coverage_gaps_after.json',gaps)
    write_json(root/'execution_results.json',records)
    write_json(root/'obligation_evidence_audit.json',audits)
    write_json(root/'evidence_qualification.json',[{'case_id':a['case_id'],'obligation_id':a['obligation_id'],
                                                     'record_valid':a['record_valid'],'status':a['status']} for a in audits])
    calls=[]
    for path in sorted(root.glob('ai_live_attempt_*.json')):
        calls.extend(json.loads(path.read_text()).get('calls',[]))
    write_json(root/'workflow_summary.json',{'stop_reason':stop_reason,'rounds':rounds,
               'actual_new_verified': sorted(oid for oid,s in statuses.items()
                    if s=='VERIFIED_PASS' and before['statuses'][oid]!='VERIFIED_PASS'),
               'gpu_cases':len(records),'remaining_gaps':len(gaps), 'model_sha256':before['model_sha256'],
               'live_api_calls':len(calls), 'live_token_usage':[c.get('tokens') for c in calls],
               'excluded_pending_targets':[oid for oid,s in statuses.items() if s=='PENDING_SPEC_REVIEW']})
    manifests=[];probe_results=[];probe_inputs=[]
    for r in rounds:
        folder=root/'rounds'/r['round_id']
        for name, bucket in (('sdk_probe_manifest.json',manifests),('sdk_probe_results.json',probe_results),('probe_inputs.json',probe_inputs)):
            path=folder/name
            if path.is_file(): bucket.append({'round_id':r['round_id'],'data':json.loads(path.read_text())})
    write_json(root/'probe_inputs.json',probe_inputs)
    write_json(root/'sdk_probe_results.json',probe_results)
    write_json(root/'sdk_probe_manifest.json',{'rounds':manifests,'model_sha256':before['model_sha256']})
    responses={}
    for mode in ('mock','replay','live'):
        f=root/f'ai_{mode}.json'
        if f.is_file(): responses[mode]=json.loads(f.read_text())
    responses['live_attempts']=[json.loads(f.read_text()) for f in sorted(root.glob('ai_live_attempt_*.json'))]
    write_json(root/'ai_responses.json',responses)
    sections=[('Coverage',categories),('Coverage by requirement source',by_source),
              ('Round evidence',rounds),('Unverified obligations',gaps),
              ('Individual qualifications',audits),('AI planning',responses)]
    if (root/'false_alarm_report.json').is_file():
        clean=json.loads((root/'false_alarm_report.json').read_text())
        provenance=clean.get('_provenance',{})
        for filename,key in (('clean_control_matrix.json','matrix_sha256'),('clean_control_container.log','container_log_sha256')):
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=provenance.get(key):
                raise ValueError('Clean-control provenance hash mismatch')
        sections.append(('Clean controls and false alarm measurement',clean))
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>V2.2 coverage</title>'+
        '<h1>V2.2 declared PUSCH coverage</h1><p>Not full PUSCH conformance.</p>'+
        ''.join('<h2>'+html.escape(k)+'</h2><pre>'+html.escape(json.dumps(v,indent=2,ensure_ascii=False))+'</pre>' for k,v in sections))


def run(run_id, mode='deterministic', resume=False):
    root, identity=load_run(run_id)
    statuses=json.loads((root/'baseline_status.json').read_text())
    before={'statuses':dict(statuses),'model_sha256':identity['model_sha256']}
    obligations=json.loads((root/'obligations.json').read_text())
    ranked=json.loads((root/'candidate_ranking.json').read_text())
    gaps=json.loads((root/'coverage_gaps_before.json').read_text())
    cmap={c['candidate_id']:c for c in ranked}
    gmap={g['obligation_id']:g for g in gaps}
    from nr_ai_qa.coverage_v2.candidate_generator import validate_model_candidate
    for candidate in ranked:
        validate_model_candidate(candidate, identity['model_sha256'], gmap)
    ai_order=[]
    if mode!='deterministic':
        path=root/f'ai_{mode}.json'
        if not path.exists():
            raise ValueError(f'{mode} planning evidence missing')
        result=json.loads(path.read_text())
        context_name=result.get('context_snapshot','ai_context.json')
        if Path(context_name).name != context_name:
            raise ValueError('Invalid AI context path')
        context=json.loads((root/context_name).read_text())
        validate_planning_provenance(result,mode,context)
        accepted,rejected=validate_response(result['response'],context,cmap,gmap)
        if not accepted:
            raise ValueError('No accepted AI selection')
        ai_order=[x['candidate_id'] for x in accepted]
        write_json(root/'ai_validation.json',{'accepted':accepted,'rejected':rejected,'mode':mode})
    checkpoint=root/'workflow_state.json'
    if checkpoint.exists() and not resume:
        raise ValueError('Existing execution; use resume')
    records=[]; audits=[]; rounds=[]; elapsed=0.0
    if resume:
        if not checkpoint.exists(): raise ValueError('No checkpoint to resume')
        state=json.loads(checkpoint.read_text())
        if state['run_id']!=run_id or state['model_sha256']!=identity['model_sha256']:
            raise ValueError('MODEL_HASH_MISMATCH')
        from nr_ai_qa.coverage_v2.gap_planner import load_baseline
        baseline=load_baseline()
        if baseline['statuses'] != before['statuses'] or identity['sdk_commit'] != '4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c':
            raise ValueError('Historical baseline or SDK identity changed')
        records=state['records']; rounds=state['rounds']; elapsed=state['elapsed']
        statuses=dict(before['statuses']); audits=[]
        if len(records)>identity['budget']['max_cases'] or elapsed>identity['budget']['max_gpu_seconds']:
            raise ValueError('Checkpoint exceeds run budget')
        used={r['case_id'] for r in records}
        if len(used)!=len(records): raise ValueError('Duplicate checkpoint case')
        actual_dirs={x.name for x in (root/'cases').iterdir() if x.is_dir()} if (root/'cases').exists() else set()
        if actual_dirs-used:
            raise ValueError('HUMAN_REVIEW_REQUIRED: uncheckpointed case directory')
        round_for_case={}
        for item in rounds:
            cases=[cmap[cid]['case'] for cid in item['planned_candidate_ids']]
            probes=verify_probe(root/'rounds'/item['round_id'],identity['model_sha256'],cases)
            for cid in item['executed_case_ids']:
                if cid in round_for_case: raise ValueError('Case occurs in multiple checkpoint rounds')
                round_for_case[cid]=probes
        if set(round_for_case)!=used: raise ValueError('Checkpoint round/record mismatch')
        for row in records:
            cid=row['case_id'];case=cmap[cid]['case']
            for oid in row.get('v2_binding',{}).get('obligation_ids',[]):
                if oid not in obligations: raise ValueError('Unknown checkpoint obligation')
                audit=audit_obligation(row,root,obligations[oid],case,identity['model_sha256'],round_for_case[cid].get(cid))
                audits.append(audit)
                if audit['status'] in ('VERIFIED_PASS','VERIFIED_FAIL'):
                    statuses[oid]=audit['status']
                elif audit['condition_exercised'] and statuses[oid]=='NOT_EXERCISED':
                    statuses[oid]=audit['status']
        if statuses!=state['statuses']:
            raise ValueError('Checkpoint qualification state mismatch')
    budget=identity['budget']; start=time.monotonic(); start_round=len(rounds)
    stop='BUDGET_EXHAUSTED'
    for ridx in range(start_round,budget['max_rounds']):
        if hashlib.sha256((ROOT/'specs/coverage_models/pusch_v2_1.yaml').read_bytes()).hexdigest() != identity['model_sha256']:
            stop='MODEL_HASH_MISMATCH';break
        remaining={oid for oid,s in statuses.items() if s not in ('VERIFIED_PASS','OUT_OF_SCOPE','PENDING_SPEC_REVIEW')}
        if not remaining:
            stop='ALL_DECLARED_TARGETS_VERIFIED'; break
        if len(records)>=budget['max_cases'] or elapsed+time.monotonic()-start >= budget['max_gpu_seconds']:
            stop='BUDGET_EXHAUSTED'; break
        used={r['case_id'] for r in records}
        order=([cmap[x] for x in ai_order if x in cmap] if ridx==0 else []) + ranked
        selected=[]; selected_ids=set(); predicted=set()
        for c in order:
            if c['candidate_id'] in used or c['candidate_id'] in selected_ids: continue
            gain=(set(c['target_obligation_ids']) & remaining)-predicted
            if not gain: continue
            selected.append(c); selected_ids.add(c['candidate_id']); predicted.update(gain)
            if len(selected)>=min(budget['max_cases_per_round'],budget['max_cases']-len(records)): break
        if not selected:
            stop='NO_VALID_CANDIDATES'; break
        round_id=f'round_{ridx+1:02d}'; folder=root/'rounds'/round_id
        folder.mkdir(parents=True,exist_ok=False)
        info={'round_id':round_id,'planned_candidate_ids':[c['candidate_id'] for c in selected],
              'selected_candidate_ids':[c['candidate_id'] for c in selected],
              'ai_selected_ids':[c['candidate_id'] for c in selected if c['candidate_id'] in ai_order] if ridx==0 else [],
              'predicted_target_ids':sorted(predicted),'executed_case_ids':[], 'accepted_evidence_ids':[],
              'new_verified_obligations':[], 'requalified_obligations':[], 'failed_obligations':[]}
        write_json(folder/'plan.json',info)
        write_json(root/'execution_plan.json',{'rounds':rounds+[info], 'budget':budget,
                                               'model_sha256':identity['model_sha256']})
        deadline=start+max(0,budget['max_gpu_seconds']-elapsed)
        try:
            _,manifest=run_probe(ROOT,root,round_id,[c['case'] for c in selected],identity['model_sha256'],deadline)
            probes=verify_probe(folder,identity['model_sha256'],[c['case'] for c in selected])
        except Exception as exc:
            info['stop_reason']='QUALIFICATION_BLOCKED';info['error']=type(exc).__name__
            rounds.append(info);stop='QUALIFICATION_BLOCKED';break
        info['probe_sha256']=manifest['result_sha256']
        info['input_sha256']=manifest['input_sha256']
        info['llm_usage']=(json.loads((root/'ai_live.json').read_text()).get('calls',[]) if mode=='live' and ridx==0 else [])
        round_start=time.monotonic(); rounds.append(info)
        for c in selected:
            if time.monotonic()>=deadline:
                stop='BUDGET_EXHAUSTED';break
            target_ids=sorted(set(c['target_obligation_ids']) & remaining)
            plan={'input':c['case'],'target_obligation_ids':target_ids}
            executor=CoverageExecutor(ROOT,root,timeout_seconds=120,max_gpu_seconds=max(0.01,deadline-time.monotonic()))
            row=executor.execute([plan],model_sha256=identity['model_sha256'],max_cases=1)[0]
            records.append(row);info['executed_case_ids'].append(row['case_id'])
            findings=[]
            for oid in target_ids:
                audit=audit_obligation(row,root,obligations[oid],c['case'],identity['model_sha256'],probes.get(c['candidate_id']))
                audits.append(audit);findings.append(audit)
                if audit['status']=='VERIFIED_PASS' and statuses[oid]!='VERIFIED_PASS':
                    if statuses[oid]=='EXERCISED_UNQUALIFIED': info['requalified_obligations'].append(oid)
                    statuses[oid]='VERIFIED_PASS';remaining.discard(oid);info['new_verified_obligations'].append(oid)
                elif audit['status']=='VERIFIED_FAIL':
                    statuses[oid]='VERIFIED_FAIL';info['failed_obligations'].append(oid)
                elif audit['condition_exercised'] and statuses[oid]=='NOT_EXERCISED':
                    statuses[oid]=audit['status']
            if findings and all(x['record_valid'] for x in findings): info['accepted_evidence_ids'].append(row['case_id'])
            info['actual_gpu_cost']=round(time.monotonic()-round_start,3)
            info['remaining_gaps']=sorted(remaining)
            write_json(folder/'round_result.json',info)
            state={'run_id':run_id,'model_sha256':identity['model_sha256'],'statuses':statuses,'records':records,
                   'audits':audits,'rounds':rounds,'elapsed':elapsed+time.monotonic()-start}
            write_json(checkpoint,state)
            save_snapshot(root,obligations,statuses,before,rounds,records,audits,'RUNNING')
            if row['status'] not in ('PASS','INCONCLUSIVE') or info['failed_obligations']:
                stop='GPU_ENVIRONMENT_ERROR' if row.get('error_class') in ('ENVIRONMENT_ERROR','CONTAINER_NO_RESULT','GPU_TIMEOUT') else 'HUMAN_REVIEW_REQUIRED'
                break
        else:
            if not info['new_verified_obligations']:
                stop='NO_MEASURABLE_GAIN';break
            continue
        break
    else:
        if all(s in ('VERIFIED_PASS','OUT_OF_SCOPE','PENDING_SPEC_REVIEW') for s in statuses.values()):
            stop='ALL_DECLARED_TARGETS_VERIFIED'
    save_snapshot(root,obligations,statuses,before,rounds,records,audits,stop)
    print(json.dumps({'run_id':run_id,'stop_reason':stop,'cases':len(records),
                      'new_verified':len(json.loads((root/'workflow_summary.json').read_text())['actual_new_verified'])}))
    return 0 if stop in ('ALL_DECLARED_TARGETS_VERIFIED','BUDGET_EXHAUSTED','NO_VALID_CANDIDATES') else 1
