"""Verify complete experiment evidence before checkpoint recovery."""
import hashlib
import json
from pathlib import Path

from nr_ai_qa.coverage_v2.probe_pipeline import verify_probe
from nr_ai_qa.investigation.experiments import validate_experiment
from nr_ai_qa.investigation.statistics import paired_statistics


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_experiment(root, folder, identity):
    root,folder=Path(root).resolve(),Path(folder).resolve()
    if not folder.is_relative_to(root/'rounds'): raise ValueError('Evidence path outside run')
    launch=json.loads((folder/'input.json').read_text());completion=json.loads((folder/'gpu_completion.json').read_text())
    result=json.loads((folder/'result.json').read_text());log=folder/'container.log';snapshot=folder/'oracle_source.txt'
    experiment=validate_experiment(launch['experiment'])
    digest=hashlib.sha256(json.dumps(experiment,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (launch['run_id']!=identity['run_id'] or launch['sdk_commit']!=identity['sdk_commit'] or
        launch['model_sha256']!=identity['model_sha256'] or launch['oracle_version']!=identity['oracle_version'] or
        launch['experiment_sha256']!=digest or completion.get('experiment_sha256')!=digest or
        completion.get('experiment_id')!=experiment['experiment_id'] or completion.get('sdk_commit')!=identity['sdk_commit'] or
        completion.get('model_sha256')!=identity['model_sha256'] or completion.get('oracle_version')!=identity['oracle_version'] or
        completion.get('result_sha256')!=sha(folder/'result.json') or completion.get('oracle_source_sha256')!=sha(snapshot) or
        completion.get('gpu_completed') is not True or not log.is_file() or 'RESULT_SAVED' not in log.read_text()):
        raise ValueError('Incomplete or mismatched experiment provenance')
    env=result.get('environment') or {}
    if (result.get('experiment')!=experiment or result.get('gpu_executed') is not True or
        env.get('commit')!=identity['sdk_commit'] or env.get('GPU')!='NVIDIA H20' or
        env.get('compute_capability')!='9.0' or env.get('CUDA_version')!='13.3' or
        env.get('image_digest')!='sha256:fe79b31fe1703d6dbca78c72fa4463b0192804c97fb45f97d8ce740513affa24'):
        raise ValueError('GPU result environment mismatch')
    if launch.get('probe_case'):
        probes=verify_probe(folder.parent,identity['model_sha256'],[launch['probe_case']])
        probe=probes[launch['probe_case']['case_id']]
        from nr_ai_qa.coverage_v2.hardening import tbs_trace
        c=launch['probe_case'];trace=tbs_trace(c['mcs'],c['num_prbs'])
        if (probe['sdk_tbs']!=trace['expected_tbs'] or probe['sdk_qm']!=trace['Qm'] or
                probe['sdk_rate_numerator']/1024!=trace['target_code_rate']):
            raise ValueError('POTENTIAL_SDK_DIFFERENCE: MCS/TBS probe mismatch')
    eid=experiment['experiment_id']
    if eid=='BG-COMPONENT':
        from nr_ai_qa.qa.oracle import geometry
        rows=result.get('records',[])
        expected={(a,r) for a in experiment['parameters']['a_values'] for r in experiment['parameters']['rate_values']}
        if len(rows)!=9 or {(r['A'],r['R']) for r in rows}!=expected or any(r['native_bg_evidence'] is None or r['parity_row_zero_weight']!=0 or
                               r['flipped_control_weight']!=1 for r in rows):
            raise ValueError('BG independent parity or native geometry failed')
        for row in rows:
            geo=geometry(row['A'],row['R'])
            if (row['native_N'],row['Zc'],row['native_K'],row['expected_bg']) != (geo.n,geo.z,geo.k,geo.bg):
                raise ValueError('BG geometry differs from independent reference')
    if eid in ('NOISE-NUMERIC','NOISE-STAT'):
        rows=result.get('frames',[])
        if len(rows)!=experiment['parameters']['samples'] or len({r['seed'] for r in rows})!=len(rows) or len({r['iq_sha256'] for r in rows})!=len(rows):
            raise ValueError('Invalid paired sample identity')
        if any(not r.get('same_iq') or not r['clean']['valid_output'] or not r['biased']['valid_output'] or
               not r['noise_delta_db'] or any(abs(float(x)-36.)>1e-3 for x in r['noise_delta_db']) or
               r['clean_payload_error'] != bool(r['clean']['bit_errors']) or
               r['biased_payload_error'] != bool(r['biased']['bit_errors']) for r in rows):
            raise ValueError('Invalid receiver observation or injected bias')
        if eid=='NOISE-NUMERIC':
            f=folder/'noise_llr_arrays.npz'
            if result.get('llr_arrays_sha256')!=sha(f):raise ValueError('LLR array hash mismatch')
            import numpy as np
            from nr_ai_qa.qa.runner import hash_array
            from nr_ai_qa.qa.pusch_oracle import llr_difference
            from nr_ai_qa.coverage_v2.detection_matrix import noise_llr_difference_detector
            with np.load(f,allow_pickle=False) as arrays:
                for row in rows:
                    i=row['index'];clean=arrays[f'clean_{i}'];repeat=arrays[f'repeat_{i}'];biased=arrays[f'biased_{i}']
                    observed=llr_difference(clean,biased);baseline=llr_difference(clean,repeat)
                    if (hash_array(clean)!=row['clean_llr_sha256'] or hash_array(biased)!=row['biased_llr_sha256'] or
                        observed!=row['llr_difference'] or baseline!=row['clean_repeat_difference'] or
                        noise_llr_difference_detector(observed,baseline)!=row['numeric_detector']):
                        raise ValueError('LLR comparison does not match preserved arrays')
                    payload=arrays[f'payload_{i}']
                    for label in ('clean','biased'):
                        decoded=arrays[f'{label}_tb_{i}']
                        if payload.shape!=decoded.shape or int(np.unpackbits(payload^decoded).sum())!=row[label]['bit_errors']:
                            raise ValueError('Paired payload evidence mismatch')
        else:
            cfg=experiment['parameters']
            actual=paired_statistics([r['clean_payload_error'] for r in rows],[r['biased_payload_error'] for r in rows],
                                     seed=cfg['seed']+9999,alpha=cfg['alpha'])
            if actual!=result['paired_statistics']:raise ValueError('Paired statistics do not match observations')
    if eid=='BG-DECODER':
        if result.get('arrays_sha256')!=sha(folder/'bg_decoder_arrays.npz'):
            raise ValueError('Decoded array evidence hash mismatch')
        import numpy as np
        with np.load(folder/'bg_decoder_arrays.npz',allow_pickle=False) as arrays:
            payload,recovered=arrays['payload'],arrays['recovered_tb']
            raw,wrapped,source=arrays['raw_decoded'],arrays['wrapper_decoded'],arrays['crc_encoded']
            if (bool(np.array_equal(payload,recovered)) != result['tb_payload_equal'] or
                list(raw.shape)!=result['raw_decoded_shape'] or list(wrapped.shape)!=result['wrapper_decoded_shape'] or
                bool(np.array_equal(raw[:len(wrapped)],wrapped))!=result['raw_vs_wrapped_prefix_equal'] or
                bool(np.array_equal(wrapped[:len(source)],source))!=result['decoded_vs_source_prefix_equal']):
                raise ValueError('Decoded payload observation mismatch')
    manifest=folder/'evidence_manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if (saved.get('run_id')!=identity['run_id'] or saved.get('model_sha256')!=identity['model_sha256'] or
            saved.get('sdk_commit')!=identity['sdk_commit'] or saved.get('oracle_version')!=identity['oracle_version'] or
            saved.get('log_sha256')!=sha(log) or saved.get('result_sha256')!=sha(folder/'result.json') or
            saved.get('input_sha256')!=sha(folder/'input.json') or
            saved.get('completion_sha256')!=sha(folder/'gpu_completion.json') or
            saved.get('oracle_source_sha256')!=sha(snapshot)):
            raise ValueError('Saved evidence manifest mismatch')
    return result


def reconcile_orphan(root,folder,identity):
    try:
        result=verify_experiment(root,folder,identity)
        completion=json.loads((Path(folder)/'gpu_completion.json').read_text())
        if completion.get('run_id')!=identity['run_id']:
            raise ValueError('Orphan has no run ID bound in GPU completion')
        checkpoint=Path(root)/'orphan_recovery_checkpoint.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            if result['experiment_id'] in saved.get('counted_experiment_ids',[]):
                if (saved.get('run_id')!=identity['run_id'] or saved.get('model_sha256')!=identity['model_sha256'] or
                    saved.get('sdk_commit')!=identity['sdk_commit'] or
                    saved.get('oracle_version')!=identity['oracle_version'] or
                    saved.get('result_sha256')!=sha(Path(folder)/'result.json')):
                    raise ValueError('Previously recovered checkpoint mismatch')
                return {'status':'ALREADY_COUNTED_NO_GPU_REEXECUTION','experiment_id':result['experiment_id'],
                        'result_sha256':saved['result_sha256']}
        return {'status':'RECOVERED_VALIDATED','experiment_id':result['experiment_id'],
                'result_sha256':sha(Path(folder)/'result.json')}
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:
        return {'status':'NEEDS_MANUAL_REVIEW','reason':str(exc)[:250]}
