"""Qualification of registered diagnostics and explicitly reviewed candidate executions."""
import json
from pathlib import Path
from nr_ai_qa.regression_v2.case_registry import registry
from nr_ai_qa.regression_v2.review_store import validate_review
from nr_ai_qa.regression_v2.provenance import digest


def check_result(result,entry):
    if result.get('gpu_executed') is not True:return {'status':'BLOCKED','gpu_executed':False,'qualified':False,'reason':'No actual GPU execution'}
    if result.get('experiment_id')!=entry['case_id'] or digest(result.get('experiment'))!=entry['input_sha256']:
        return {'status':'EVIDENCE_INVALID','gpu_executed':True,'qualified':False,'reason':'Experiment input binding'}
    if result.get('status') in {'FAIL','VERIFIED_FAIL','NEW_FUNCTIONAL_FAILURE'}:
        return {'status':'FAIL','gpu_executed':True,'qualified':False,'reason':'Explicit experiment oracle failure'}
    if result.get('status') is not None and result['status'] not in {'PASS','VERIFIED_PASS','EXPECTED_DETECTION'}:
        return {'status':'BLOCKED','gpu_executed':True,'qualified':False,'reason':'Unknown experiment outcome'}
    eid=entry['case_id'];observed=[];passed=False;status='FAIL'
    if eid=='BG-COMPONENT':
        rows=result.get('records',[])
        passed=bool(rows) and all(r.get('parity_row_zero_weight')==0 and r.get('flipped_control_weight',0)>0 and r.get('native_bg_evidence')==r.get('expected_bg') for r in rows)
        observed=['BG_THRESHOLD','PARITY_ROW_ZERO']
        status='KNOWN_COMPONENT_DISCREPANCY' if passed and any(r['python_bg']!=r['native_bg_evidence'] for r in rows) else 'PASS'
    elif eid=='BG-DECODER':
        passed=(result.get('tb_payload_equal') is True and result.get('crc')==0 and result.get('tb_bit_errors')==0 and
                result.get('actual_tb_bytes')==result.get('expected_tb_bytes') and result.get('raw_vs_wrapped_prefix_equal') is True)
        observed=['DECODER_SLICE','PAYLOAD_CRC'];status='PASS'
    elif eid=='NOISE-NUMERIC':
        frames=result.get('frames',[])
        passed=bool(frames) and all(f.get('numeric_detector') is True and f.get('same_iq') is True for f in frames)
        observed=['PAIRED_LLR_DIFFERENCE','PAYLOAD_CRC'];status='EXPECTED_DETECTION'
    if not set(entry['required_oracles'])<=set(observed):return {'status':'EXECUTED_UNQUALIFIED','gpu_executed':True,'qualified':False,'reason':'Required oracle missing'}
    return {'status':status if passed else 'FAIL','gpu_executed':True,'qualified':passed,
            'observed_oracles':observed,'registered_injection':eid=='NOISE-NUMERIC','oracle_qualified':passed,
            'evidence_qualified':True}


def qualify_experiment(root,folder,identity,entry,returned=None,candidate=None):
    if candidate is not None:
        validate_review(candidate.get('review',{}),candidate)
        if candidate.get('review_status')!='APPROVED' or candidate['review']['decision']!='APPROVED':raise ValueError('Candidate not approved')
        if not set(candidate['required_oracle_ids'])<=set(entry['required_oracles']):raise ValueError('Candidate oracle exceeds executor scope')
    from nr_ai_qa.investigation.reconcile import verify_experiment,sha
    try:
        result=verify_experiment(root,folder,identity)
        if returned is not None and result!=returned:raise ValueError('Returned/persisted result mismatch')
        out=check_result(result,entry)
        out.update(evidence_path=str(Path(folder)/'result.json'),evidence_sha256=sha(Path(folder)/'result.json'),
                   experiment_input_sha256=digest(result['experiment']))
        return out
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return {'status':'EVIDENCE_INVALID','gpu_executed':False,'qualified':False,'reason':str(exc)[:200]}


def counters(results):
    return {'attempted_experiments':len(results),'actual_gpu_executions':sum(x.get('gpu_executed') is True for x in results),
            'qualified_experiments':sum(x.get('qualified') is True for x in results),
            'failed_experiments':sum(x.get('status')=='FAIL' for x in results),
            'blocked_experiments':sum(x.get('status') in {'BLOCKED','EVIDENCE_INVALID','EXECUTED_UNQUALIFIED'} for x in results)}
