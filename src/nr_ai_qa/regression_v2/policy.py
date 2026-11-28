"""Deterministic impact selection; model output is advisory only."""
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone

from nr_ai_qa.qa.runner import ROOT
from nr_ai_qa.investigation.reconcile import verify_experiment, sha

HISTORY=ROOT/'reports/investigation/v23-20261127'
CATEGORIES={'SDK_API_CHANGE','PHY_COMPONENT_CHANGE','ORACLE_CHANGE','HARNESS_CHANGE','CONFIG_CHANGE','COVERAGE_MODEL_CHANGE','LLM_PROMPT_CHANGE','REGRESSION_POLICY_CHANGE'}
# Declared legacy profile references, not newly approved investigation candidates.
SCENARIOS={
 'noise': [('P01-GOLDEN','P0','receiver baseline'),('P02-CONSISTENCY','P0','fused/separable'),('P05-NOISE-FAULT','P1','LLR controlled detector'),('P04-DMRS','P1','receiver configuration'),('P03-SMOKE-MID','P2','finite AWGN measurement')],
 'bg': [('GOLD-QPSK','P0','LDPC golden'),('BG-A3824','P1','base graph boundary'),('RV-BG2-REPEAT','P1','rate matching'),('SEG-BG2-FOUR','P1','code block segmentation')],
 'harness': [('HOST-BINDING','P0','case/input/probe/checkpoint binding'),('P01-GOLDEN','P1','GPU smoke for pipeline')],
}
GRAPH={
 'noise':[('noise_variance','equalization'),('equalization','llr'),('llr','ldpc_decoder'),('ldpc_decoder','payload_crc'),('payload_crc','bler')],
 'bg':[('base_graph','code_block_geometry'),('code_block_geometry','encoder_decoder'),('encoder_decoder','wrapper_slice'),('wrapper_slice','payload_crc')],
 'harness':[('case_binding','input'),('input','sdk_probe'),('sdk_probe','gpu_execution'),('gpu_execution','evidence_qualification')],
}

def candidate_digest(row):
    protected={k:v for k,v in row.items() if k not in {'candidate_sha256','review_status','approved','review'}}
    return hashlib.sha256(json.dumps(protected,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def candidate_scope(origin):
    return {'change_categories':{'BG-R067':['PHY_COMPONENT_CHANGE','SDK_API_CHANGE','ORACLE_CHANGE'],
             'NOISE-VARIANCE':['CONFIG_CHANGE','PHY_COMPONENT_CHANGE','SDK_API_CHANGE'],
             'HARNESS-CANDIDATE-ID':['HARNESS_CHANGE','ORACLE_CHANGE']}[origin],
            'affected_modules':{'BG-R067':['base_graph','wrapper_slice'],'NOISE-VARIANCE':['noise_variance','llr'],
                                'HARNESS-CANDIDATE-ID':['case_binding']}[origin],
            'execution_type':'HOST' if origin=='HARNESS-CANDIDATE-ID' else 'GPU_EXPERIMENT',
            'applicability_scope':'Registered V2.3 experiment only; single fixed SDK and declared component inputs',
            'definition_version':'nrqa-candidate-v2'}


def _apply_review(row):
    cid=row['regression_id'];revision=row['regression_revision']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',cid):raise ValueError('Invalid candidate ID')
    review_path=ROOT/'reports/regression_v2/reviews'/f'{cid}-r{revision}.json'
    if review_path.exists():
        decision=json.loads(review_path.read_text())
        from nr_ai_qa.regression_v2.review_store import validate_review
        validate_review(decision,row)
        if (decision.get('candidate_sha256')!=row['candidate_sha256'] or decision.get('candidate_revision')!=revision or
            decision.get('regression_id')!=cid or decision.get('evidence_digest')!=row['evidence_digest'] or
            decision.get('evidence_ids')!=row['evidence_ids'] or decision.get('decision') not in {'APPROVED','REJECTED'} or
            not decision.get('reviewer_identifier') or not decision.get('review_timestamp') or not decision.get('reason') or
            (decision['decision']=='APPROVED' and row['evidence_status']!='EVIDENCE_QUALIFIED')):
            raise ValueError('Review record is not bound to current qualified candidate')
        row['review_status']=decision['decision'];row['approved']=decision['decision']=='APPROVED';row['review']=decision
    return row


def import_candidates():
    candidates=json.loads((HISTORY/'regression_candidates.json').read_text())
    identity=json.loads((HISTORY/'run_identity.json').read_text())
    qualified={}; evidence_hash={}
    for eid,rd in [('BG-COMPONENT','round_01'),('BG-DECODER','round_02'),('NOISE-NUMERIC','round_01')]:
        try:
            folder=HISTORY/'rounds'/rd/eid
            verify_experiment(HISTORY,folder,identity);qualified[eid]=True
            evidence_hash[eid]=sha(folder/'result.json')
        except (OSError,ValueError,KeyError,TypeError): qualified[eid]=False
    out=[]
    for c in candidates:
        eid={'BG-R067':'BG-COMPONENT','NOISE-VARIANCE':'NOISE-NUMERIC'}.get(c['origin_anomaly_id'])
        result='EVIDENCE_QUALIFIED' if eid and qualified[eid] else 'HISTORICAL_ROOT_CAUSE_NOT_FULLY_VERIFIED'
        harness=HISTORY/'rounds/round_03/HARNESS-AUDIT/result.json'
        evidence_digest=evidence_hash.get(eid) if eid else (sha(harness) if harness.is_file() else None)
        row=c | candidate_scope(c['origin_anomaly_id']) | {'regression_id':c['regression_candidate_id'],'regression_revision':2,
            'evidence_status':result,'review_status':'PENDING_REVIEW','approved':False,
            'source_hash':sha(HISTORY/'regression_candidates.json'),'sdk_commit':identity['sdk_commit'],
            'evidence_digest':evidence_digest}
        row['candidate_sha256']=candidate_digest(row)
        out.append(_apply_review(row))
    return out


def validate_manifest(data):
    allowed={'change_id','source','changed_paths','change_categories','scenario','reason','path_hashes'}
    if set(data)-allowed or data.get('source')!='SYNTHETIC_CHANGE_SCENARIO':
        raise ValueError('Only explicitly synthetic scenarios accepted by this interface')
    if not isinstance(data.get('change_id'),str) or not data['change_id'] or data.get('scenario') not in SCENARIOS:
        raise ValueError('Unknown change or scenario')
    if not data.get('change_categories') or not set(data['change_categories'])<=CATEGORIES:
        raise ValueError('Unknown change category')
    if not isinstance(data.get('changed_paths'),list) or not data['changed_paths']:
        raise ValueError('Missing changed paths')
    hashes={}
    for name in data['changed_paths']:
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file(): raise ValueError('Invalid changed path')
        hashes[name]=sha(path)
    if 'path_hashes' in data and data['path_hashes']!=hashes: raise ValueError('Content fingerprint changed')
    return data | {'path_hashes':hashes}


def plan(manifest,max_cases=20):
    manifest=validate_manifest(manifest)
    if not isinstance(max_cases,int) or max_cases<0: raise ValueError('Invalid budget')
    rows=SCENARIOS[manifest['scenario']]
    selected=rows[:max_cases];remaining=rows[max_cases:]
    mandatory=[x[0] for x in rows if x[1]=='P0']
    status='PLAN_BLOCKED' if not set(mandatory)<=set(x[0] for x in selected) else ('PLAN_PARTIAL' if remaining else 'READY')
    return {'status':status,'change_id':manifest['change_id'],'mandatory_case_ids':mandatory,
        'selected_case_ids':[x[0] for x in selected], 'selected':[{'case_id':x,'priority':p,'reason':why} for x,p,why in selected],
        'unselected':[{'case_id':x,'priority':p,'reason':'BUDGET'} for x,p,_ in remaining],
        'impact_graph':[{'source_module':a,'target_module':b,'dependency_type':'reviewed_engineering_dependency',
                         'impact_rationale':'data or evidence flows to downstream observation',
                         'evidence_or_contract_reference':'docs/v2_4_api_audit.md'} for a,b in GRAPH[manifest['scenario']]],
        'candidate_policy':'PENDING_REVIEW candidates excluded from mandatory formal plan'}


def compare(case_id,before,after):
    binding=('sdk_commit','input_sha256','oracle_sha256','gpu','cuda')
    if (before.get('qualified') is not True or after.get('qualified') is not True or
        any(not before.get(k) or not after.get(k) for k in binding)):
        return 'EVIDENCE_INVALID'
    if before['oracle_sha256']!=after['oracle_sha256']:return 'EVIDENCE_POLICY_CHANGE'
    if any(before[k]!=after[k] for k in ('sdk_commit','input_sha256','gpu','cuda')):return 'ENVIRONMENT_CHANGE'
    if case_id=='BG-COMPONENT':
        if before.get('mismatch')!=after.get('mismatch'): return 'BEHAVIOR_CHANGED_REVIEW_REQUIRED'
        return 'KNOWN_OPEN_ISSUE' if after.get('mismatch') else 'REGRESSION_PASS'
    if after.get('status')=='FAIL':return 'NEW_FUNCTIONAL_FAILURE'
    if after.get('status')=='EXPECTED_DETECTION':return 'EXPECTED_CONTROLLED_DETECTION'
    if after.get('status')=='INCONCLUSIVE':return 'STATISTICAL_INCONCLUSIVE'
    if before.get('status')!=after.get('status'):return 'HUMAN_REVIEW_REQUIRED'
    return 'REGRESSION_PASS' if after.get('status')=='PASS' else 'EVIDENCE_INVALID'


def gate(statuses,*,mandatory=(),completed=None):
    from nr_ai_qa.regression_v2.outcomes import current_gate
    return current_gate(statuses,mandatory=mandatory,completed=completed)


def validate_ai(raw,mandatory,known):
    if not isinstance(raw,dict) or set(raw)!={'recommended_case_ids'} or not isinstance(raw['recommended_case_ids'],list): raise ValueError('Invalid advisor response')
    ids=raw['recommended_case_ids']
    if len(ids)!=len(set(ids)) or not set(ids)<=known or not mandatory<=set(ids):raise ValueError('Unknown, duplicate or missing mandatory case')
    return ids


def review(record,reviewer,decision,reason,revision):
    if type(revision) is not int or revision<1 or decision not in {'APPROVED','REJECTED'} or not reviewer.strip() or not reason.strip() or revision!=record['regression_revision']:
        raise ValueError('Review must bind reviewer, revision and decision')
    if decision=='APPROVED' and (record['evidence_status']!='EVIDENCE_QUALIFIED' or not record.get('evidence_digest')):raise ValueError('Candidate evidence is incomplete')
    result={'regression_id':record['regression_id'],'candidate_revision':revision,'decision':decision,'reason':reason,
            'reviewer_identifier':reviewer,'review_timestamp':datetime.now(timezone.utc).isoformat(),
            'evidence_ids':record['evidence_ids'],'evidence_digest':record.get('evidence_digest'),'candidate_sha256':record['candidate_sha256']}
    from nr_ai_qa.regression_v2.review_store import validate_review
    validate_review(result,record)
    return result


def verify_selection(manifest, selection):
    scenario=validate_manifest(manifest)['scenario']
    # Reconstruct directly from the declared scenario, never the planner's cache.
    universe={case for case,_,_ in SCENARIOS[scenario]}
    required={case for case,priority,_ in SCENARIOS[scenario] if priority=='P0'}
    ids=selection['selected_case_ids']
    if len(ids)!=len(set(ids)) or not set(ids)<=universe:raise ValueError('Unknown or duplicate selection')
    return {'mandatory_complete':required<=set(ids),'mandatory_targets':sorted(required),
            'covered_impact_targets':sorted(set(ids)), 'uncovered_impact_targets':sorted(universe-set(ids))}


def derive_assets():
    """Derive review-pending child records; do not inherit the parent's approval."""
    parent=next(x for x in import_candidates() if x['origin_anomaly_id']=='BG-R067')
    ident=json.loads((HISTORY/'run_identity.json').read_text())
    definitions=[('BG-R067-BOUNDARY','BG-COMPONENT','round_01','known_component_discrepancy',['BG_THRESHOLD','PARITY_ROW_ZERO']),
                 ('BG-R067-DECODER','BG-DECODER','round_02','single_unscheduled_decoder_recovery',['DECODER_SLICE','PAYLOAD_CRC'])]
    out=[]
    for asset,eid,rid,objective,oracles in definitions:
        folder=HISTORY/'rounds'/rid/eid
        try:verify_experiment(HISTORY,folder,ident);status='EVIDENCE_QUALIFIED'
        except (OSError,ValueError,KeyError,TypeError):status='EVIDENCE_INVALID'
        row=candidate_scope('BG-R067') | {'regression_id':asset,'regression_revision':2,'origin_anomaly_id':'BG-R067',
                    'origin_candidate_id':parent['regression_id'],'origin_evidence_ids':[eid],
                    'test_objective':objective,'required_oracle_ids':oracles,'evidence_status':status,
                    'evidence_result_sha256':sha(folder/'result.json') if folder.joinpath('result.json').is_file() else None,
                    'evidence_ids':[eid],'evidence_digest':sha(folder/'result.json') if status=='EVIDENCE_QUALIFIED' else None,
                    'review_status':'PENDING_REVIEW','approved':False}
        row['candidate_sha256']=candidate_digest(row)
        out.append(_apply_review(row))
    return out
