"""Explicit allowlist projection of recorded QA outcomes; no raw IQ, logs or prompts."""
import hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUTPUT=ROOT/'data/replay/release_v243'
SOURCES={'coverage':'reports/coverage_v2/v22-20261127/coverage_snapshot_after.json',
 'v22':'reports/coverage_v2/v22-20261127/workflow_summary.json',
 'v23':'reports/investigation/v23-20261127/workflow_summary.json',
 'v23_call1':'reports/investigation/v23-20261127/ai_live_attempt_01.json',
 'v23_call2':'reports/investigation/v23-20261127/ai_live_attempt_02.json',
 'v241_live':'reports/regression_v2/v241-live-20261128-r1/ai_response.json',
 'v242':'reports/regression_v2/v242-acceptance-20261128/workflow_summary.json',
 'v242_noise':'reports/regression_v2/v242-noise-20261128/workflow_summary.json',
 'v242_bg':'reports/regression_v2/v242-bg-20261128/workflow_summary.json',
 'v242_harness':'reports/regression_v2/v242-harness-20261128/workflow_summary.json',
 'adaptive':'reports/regression_v2/v242-noise-20261128/adaptive_rounds.json',
 'cases':'reports/regression_v2/v242-acceptance-20261128/case_execution_results.json',
 'baseline_a':'reports/regression_v2/v243-final-b3/baseline_qualification.json',
 'baseline_b':'reports/regression_v2/v243-final-b4/baseline_qualification.json',
 'comparison':'reports/regression_v2/v243-release-comparison.json',
 'current_comparison':'reports/regression_v2/v243-current-comparison.json'}


def _load(root,key,mapping):
    p=root/SOURCES[key]
    if not p.is_file():mapping[key]={'path':SOURCES[key],'state':'DATA_MISSING'};return {}
    raw=p.read_bytes();data=json.loads(raw)
    if not isinstance(data,dict) and key!='cases':raise ValueError('Invalid source schema: '+key)
    mapping[key]={'path':SOURCES[key],'sha256':hashlib.sha256(raw).hexdigest(),'state':'RECORDED'}
    return data


def build(root=ROOT):
    root=Path(root);mapping={};raw={k:_load(root,k,mapping) for k in SOURCES}
    c=raw['coverage'];v=raw['v242'];a=raw['adaptive']
    runs=[]
    for key in ('v242_noise','v242_bg','v242_harness'):
        r=raw[key]
        if r:runs.append({k:r.get(k) for k in ('run_id','scenario','status','verdicts','actual_gpu_cases','adaptive_stop','ai_mode','pending_candidates')})
    for rid,r in v.get('scenarios',{}).items():
        if rid not in {x['run_id'] for x in runs}:
            runs.append({'run_id':rid,'scenario':r.get('scenario','DATA_MISSING'),'status':r.get('status','DATA_MISSING'),
                         'verdicts':r.get('verdicts',{}),'actual_gpu_cases':r.get('actual_gpu_cases'),
                         'adaptive_stop':r.get('adaptive_stop','DATA_MISSING'),'ai_mode':r.get('ai_mode','DATA_MISSING'),
                         'pending_candidates':r.get('pending_candidates',[])})
    cases=[]
    for r in raw['cases'] if isinstance(raw['cases'],list) else []:
        cases.append({k:r.get(k) for k in ('source_run_id','case_id','status','original_status','source','gpu_executed','oracle_qualified','evidence_qualified','performance_qualified')})
    tokens=raw['v22'].get('live_token_usage',[]);calls=raw['v241_live'].get('calls',[])
    payload={'schema_version':1,'release_version':'2.4.3','kind':'SANITIZED_HISTORICAL_EVIDENCE',
      'coverage':{'categories':c.get('categories',{}),'coverage_by_source':c.get('coverage_by_source',{}),'obligation_states':c.get('status_by_obligation',{}),'source':SOURCES['coverage']},
      'runs':runs,'cases':cases,'historical_v242':{'conclusion':v.get('conclusion','DATA_MISSING'),'host_pytest':v.get('host_pytest'),
      'gpu_pytest':v.get('gpu_pytest'),'gpu_cases':v.get('gpu_cases'),'case_counts':v.get('gpu_case_original_status_counts')},
      'adaptive':{'rounds':[{'round':x.get('round'),'trigger_sources':x.get('trigger_sources'),'selected_cases':x.get('selected_cases')} for x in a.get('rounds',[])],
                  'stop_reason':a.get('stop_reason','DATA_MISSING')},
      'ai':[{'stage':'V2.2','mode':'LIVE','calls':raw['v22'].get('live_api_calls'),'tokens':sum(x.get('total',0) for x in tokens)},
            {'stage':'V2.3','mode':'LIVE','status':'VERIFIED' if raw['v23'].get('live_verified') else 'DATA_MISSING',
             'calls':sum(len(raw[k].get('calls',[])) for k in ('v23_call1','v23_call2')),
             'tokens':sum((c.get('tokens') or {}).get('total',0) for k in ('v23_call1','v23_call2') for c in raw[k].get('calls',[]))},
            {'stage':'V2.4.1','mode':'LIVE','calls':len(calls),'tokens':sum((x.get('tokens') or {}).get('total',0) for x in calls)},
            {'stage':'V2.4.2','mode':'LIVE','calls':v.get('new_live_llm_calls'),'status':v.get('live_status','DATA_MISSING')}],
      'fresh_baseline':{'a':{k:raw['baseline_a'].get(k,'DATA_MISSING') for k in ('run_id','status','source_sha256','evidence_policy_sha256','sdk_commit','plan_sha256')},
                        'b':{k:raw['baseline_b'].get(k,'DATA_MISSING') for k in ('run_id','status','source_sha256','evidence_policy_sha256','sdk_commit','plan_sha256')},
                        'comparison_at_execution':raw['comparison'].get('comparison_qualification','DATA_MISSING'),
                        'current_evaluator':raw['current_comparison'].get('comparison_qualification','DATA_MISSING')},
      'limitations':['Historical coverage describes the declared PUSCH domain, not NR conformance.',
                     'BG-R067 is a known component discrepancy; scheduled TB impact unresolved.',
                     'Controlled noise injection is not a confirmed SDK defect; BLER evidence is INCONCLUSIVE.',
                     'Historical V2.4.2 remains PARTIAL. TDL/CDL are pending.'],
      'source_mapping':mapping}
    validate(payload);return payload


def validate(data):
    if not isinstance(data,dict) or data.get('schema_version') not in (1,2) or data.get('kind')!='SANITIZED_HISTORICAL_EVIDENCE':raise ValueError('Invalid snapshot')
    if data.get('schema_version') == 2 and data.get('distribution') != {'execution_source':'REPLAY','policy':'NRQA-PUBLIC-RELEASE-V1'}:raise ValueError('Invalid distribution provenance')
    for key in ('coverage','runs','cases','ai','fresh_baseline','source_mapping','limitations'):
        if key not in data:raise ValueError('Missing '+key)
    text=json.dumps(data,ensure_ascii=False)
    if re.search(r'\bsk-[A-Za-z0-9._-]{20,}|Bearer\s+[A-Za-z0-9._-]{16,}|-----BEGIN .*PRIVATE KEY-----',text,re.I):raise ValueError('Sensitive content')
    for item in data['source_mapping'].values():
        p=Path(item['path'])
        if p.is_absolute() or '..' in p.parts or p.parts[0]!='reports':raise ValueError('Unsafe source path')
    for r in data['runs']:
        if r.get('scenario') not in {'noise','bg','harness','DATA_MISSING'}:raise ValueError('Invalid scenario')
    run_ids=[r.get('run_id') for r in data['runs']]
    if not all(isinstance(x,str) and x for x in run_ids) or len(run_ids)!=len(set(run_ids)):raise ValueError('Invalid or duplicate run ID')
    allowed={'PASS','WARN','FAIL','BLOCKED','KNOWN_COMPONENT_DISCREPANCY','INCONCLUSIVE','EXPECTED_DETECTION','DATA_MISSING'}
    for row in data['cases']:
        if row.get('source_run_id') not in run_ids:raise ValueError('Unknown case run')
        if row.get('status') not in allowed:raise ValueError('Unknown case status')
        if row.get('original_status') is not None and row['original_status'] not in allowed:raise ValueError('Unknown original status')
    for row in data['coverage'].get('categories',{}).values():
        n=row.get('target_count');v=row.get('verified_pass_count')
        if type(n) is not int or type(v) is not int or not 0<=v<=n:raise ValueError('Invalid coverage denominator')
    return data


def save(root=ROOT,output=OUTPUT):
    payload=build(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    (output/'snapshot.json').write_bytes(raw);(output/'snapshot.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    (output/'source_mapping.json').write_text(json.dumps(payload['source_mapping'],indent=2)+'\n')
    return payload


def load(output=OUTPUT):
    output=Path(output);raw=(output/'snapshot.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=(output/'snapshot.sha256').read_text().strip():raise ValueError('Snapshot digest mismatch')
    return validate(json.loads(raw))

if __name__=='__main__':save()
