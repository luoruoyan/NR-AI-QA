"""Per-profile outcome and immutable raw-artifact binding, shared by run and resume."""
import json
from pathlib import Path
import numpy as np
from nr_ai_qa.regression_v2.provenance import digest
from nr_ai_qa.regression_v2.outcomes import normalize


def qualify_case(row,case,*,project=None,evidence_path=None,arrays_path=None):
    errors=[];actual=row.get('actual_result',{});kind=case.get('test_type');fault=kind in {'noise_fault','dmrs_fault'} or bool(case.get('fault'))
    if row.get('case_id')!=case.get('case_id') or row.get('test_parameters')!=case:errors.append('CASE_INPUT_BINDING')
    status=row.get('status')
    observed=[];oracle=False
    if case.get('kind')=='pusch':
        frames=actual.get('frames',[])
        def valid(f):
            shaped=(not case.get('tb_size') or (f.get('payload_shapes')==[[case['tb_size']//8]] and
                    f.get('payload_dtypes')==['uint8'] and f.get('crc_shape')==[1] and f.get('crc_dtype')=='uint32'))
            return shaped and f.get('valid_output') is True and f.get('bit_errors')==0 and f.get('crc')==[0]
        if len(frames)!=case['num_transport_blocks']:errors.append('MISSING_FRAME_OBSERVATIONS')
        elif kind=='consistency':
            oracle=all(f.get('bit_exact') is True and f.get('output_shapes_match') is True and
                       all(valid(f.get(p,{})) for p in ('fused','separable','separable_repeat')) and
                       set(f.get('separable_repeat_numeric',{}))=={'llrs','eq_symbols'} and
                       all(x.get('within_tolerance') is True for x in f['separable_repeat_numeric'].values()) for f in frames)
            observed=['SAME_IQ','PIPELINE_COMPARE','SHAPE']
        elif kind in {'noise_fault','dmrs_fault'}:
            clean,changed=actual.get('clean_input'),actual.get('injected_input')
            clean_ok=all(f.get('clean_pass') is True and valid(f.get('clean',{})) and f.get('injected',{}).get('valid_output') is True for f in frames)
            detections=[]
            for f in frames:
                if kind=='noise_fault':
                    delta=np.asarray(f.get('measured_noise_delta_db',[]));llr=f.get('llr_difference',{});repeat=f.get('clean_repeat_llr_difference',{})
                    hit=(delta.size>0 and np.allclose(delta,36.,rtol=0,atol=1e-4) and llr.get('comparable') is True and
                         repeat.get('comparable') is True and repeat.get('fraction_changed',1)<=.01 and
                         llr.get('fraction_changed',0)>=.10 and llr.get('fraction_changed',0)>=10*repeat.get('fraction_changed',1))
                else:hit=f.get('payload_difference') is not None or f.get('crc_changed') is True
                detections.append(bool(hit))
            oracle=bool(clean and changed and clean!=changed and clean_ok and sum(detections)>=3 and
                        sum(detections)*4>=len(frames)*3 and actual.get('detections')==sum(detections))
            observed=['PAIRED_LLR_DIFFERENCE' if kind=='noise_fault' else 'PAIRED_PAYLOAD_CRC']
        elif kind=='awgn':
            oracle=all(f.get('valid_output') is True for f in frames) and actual.get('samples')==len(frames)
            observed=['STATISTICAL_MEASUREMENT']
        elif kind=='golden':
            oracle=all(valid(f) and f.get('data_re_count')==132*case['num_prbs'] for f in frames)
            observed=['PAYLOAD_CRC','SHAPE','TBS']
        if case.get('tb_size'):
            from nr_ai_qa.qa.pusch_oracle import expected_tbs
            if (actual.get('allocation',{}).get('tbs_bits')!=case['tb_size'] or
                case['tb_size']!=expected_tbs(case['mcs'],case['num_prbs'])):
                oracle=False;errors.append('ALLOCATION_TBS_MISMATCH')
    else:
        checks=actual.get('checks',{})
        required={'crc_and_segmentation','native_geometry','rate_matching_bits','decoded_shape','payload_recovered','tb_crc_pass'}
        oracle=required<=set(checks) and all(x is True for x in checks.values()) and actual.get('bit_errors')==0 and actual.get('tb_crc')==0
        observed=['PAYLOAD_CRC','LDPC_CHECKS','GEOMETRY','RATE_MATCH'] if oracle else []
    if status=='EXPECTED_DETECTION' and not fault:errors.append('UNREGISTERED_EXPECTED_DETECTION')
    if fault and status=='PASS':errors.append('FAULT_OUTCOME_NOT_DETECTION')
    if normalize(status)=='FAIL':oracle=False
    if not oracle:errors.append('REQUIRED_ORACLE_UNQUALIFIED')
    if project is not None:
        project=Path(project).resolve()
        try:
            evidence=(Path(evidence_path) if evidence_path else project/row['evidence_path']).resolve()
            if not evidence.is_relative_to((project/'reports').resolve()):raise ValueError('Evidence path outside reports')
            raw=json.loads(evidence.read_text())
            if any(raw[k]!=row.get(k) for k in raw if k!='evidence_path'):raise ValueError('Index/per-case JSON mismatch')
            name=actual['array_evidence'];array=(Path(arrays_path) if arrays_path else evidence.parent.parent/name).resolve()
            if array!=evidence.parent/(case['case_id']+'.npz') or evidence.name!=case['case_id']+'.json':raise ValueError('Case/NPZ path mismatch')
            with np.load(array,allow_pickle=False) as arrays:
                if case.get('kind')=='pusch':
                    from nr_ai_qa.qa.runner import hash_array
                    index=actual.get('saved_frame',0);f=actual['frames'][index]
                    if hash_array(arrays['iq'])!=f['iq_sha256']:raise ValueError('IQ binding mismatch')
                    if kind=='golden' and (int(np.unpackbits(arrays['tx_payload']^arrays['rx_payload']).sum())!=f['bit_errors'] or arrays['crc'].tolist()!=f['crc']):raise ValueError('Raw payload/CRC summary differs')
                    if kind=='consistency' and (not np.array_equal(arrays['tx_payload'],arrays['fused_payload']) or
                        not np.array_equal(arrays['tx_payload'],arrays['separable_payload']) or np.any(arrays['fused_crc']) or np.any(arrays['separable_crc'])):raise ValueError('Raw receiver outputs differ')
                    if kind=='noise_fault':
                        from nr_ai_qa.qa.pusch_oracle import llr_difference
                        if llr_difference(arrays['clean_llrs'],arrays['injected_llrs'])!=f['llr_difference']:raise ValueError('Raw LLR observation mismatch')
                elif int(np.unpackbits(arrays['payload_bytes']^arrays['received_bytes']).sum())!=actual['bit_errors']:raise ValueError('Raw LDPC error summary differs')
            if case.get('kind')=='pusch':
                inp=evidence.parent/(case['case_id']+'.case.json')
                if json.loads(inp.read_text())!=case:raise ValueError('Per-case input differs')
        except (OSError,ValueError,KeyError,TypeError,IndexError):errors.append('RAW_EVIDENCE_INVALID')
    evidence_valid=not any(x in errors for x in ('CASE_INPUT_BINDING','RAW_EVIDENCE_INVALID'))
    state=normalize({'status':status,'registered_injection':fault,'oracle_qualified':oracle,'evidence_qualified':evidence_valid})
    if errors and state!='FAIL':state='BLOCKED'
    return {'case_id':case['case_id'],'status':state,'original_status':status,'input_sha256':digest(case),
            'registered_injection':fault,'oracle_qualified':oracle,'evidence_qualified':evidence_valid,
            'observed_oracles':observed,'failed_checks':errors,'qualified':state in {'PASS','WARN'},
            'performance_qualified':False if kind=='awgn' else None}
