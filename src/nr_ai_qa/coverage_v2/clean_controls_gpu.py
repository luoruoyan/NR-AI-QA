"""Run independent clean receiver pairs on real pyAerial, with no injection."""
import argparse
import json
from pathlib import Path

import numpy as np
from nr_ai_qa.adapters.pusch_adapter import PyAerialPuschAdapter
from nr_ai_qa.coverage_v2.detection_matrix import dmrs_difference_detector, noise_llr_difference_detector
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.qa.oracle import first_difference
from nr_ai_qa.qa.pusch_oracle import inspect_reception, llr_difference
from nr_ai_qa.qa.runner import QaRunner, hash_array


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out)
    if out.is_absolute() or '..' in out.parts or not str(out).startswith('reports/coverage_v2/'):
        raise ValueError('Output outside coverage reports')
    runner=QaRunner();runner.identify_environment();env=runner.metadata;adapter=PyAerialPuschAdapter()
    results=[]
    try:
        for detector in ('DMRS','NOISE_LLR'):
            for index in range(8):
                seed=221000 + index + (100 if detector=='NOISE_LLR' else 0)
                case=build_case(case_id=f'V22-CLEAN-{detector}-{index}',mcs=4,num_prbs=32,
                                seed=seed,snr_db=20.0)
                tx,rx=adapter.configs(case);frame=adapter.prepare(case,0,tx)
                iq_hash_before=hash_array(frame.iq.get())
                path='fused' if detector=='DMRS' else 'separable'
                a=adapter.receive(frame,rx,path=path,capture=detector=='NOISE_LLR')
                b=adapter.receive(frame,rx,path=path,capture=detector=='NOISE_LLR')
                oa=inspect_reception(frame.payload,a);ob=inspect_reception(frame.payload,b)
                valid=(oa['valid_output'] and ob['valid_output'] and oa['crc']==[0] and ob['crc']==[0]
                       and oa['bit_errors']==0 and ob['bit_errors']==0)
                diff=first_difference(np.unpackbits(a.payloads[0]),np.unpackbits(b.payloads[0])) if valid else None
                crc_changed=bool(valid and not np.array_equal(a.crc,b.crc))
                extra={}
                if detector=='NOISE_LLR':
                    c=adapter.receive(frame,rx,path=path,capture=True)
                    observed=llr_difference(a.intermediate['llrs'],b.intermediate['llrs'])
                    baseline=llr_difference(a.intermediate['llrs'],c.intermediate['llrs'])
                    estimates=[x.intermediate['applied_noise_db'].tolist() for x in (a,b,c)]
                    same_noise=all(np.allclose(estimates[0],x,rtol=0,atol=1e-4) for x in estimates[1:])
                    valid=bool(valid and same_noise and observed.get('comparable') and baseline.get('comparable'))
                    detected=noise_llr_difference_detector(observed,baseline) if valid else None
                    extra={'llr_observed':observed,'llr_baseline':baseline,'applied_noise_db':estimates,
                           'same_noise':same_noise,'clean_receives':3,
                           'scope':'existing numeric LLR threshold; injection-presence gate evaluated separately'}
                else:
                    detected=dmrs_difference_detector(diff,crc_changed) if valid else None
                    extra={'payload_difference':diff,'crc_changed':crc_changed,'clean_receives':2}
                iq_hash_after=hash_array(frame.iq.get())
                valid=bool(valid and iq_hash_before==iq_hash_after)
                config_hash=canonical_sha256(case.model_dump(mode='json'))
                results.append({'detector':detector,'case_id':case.case_id,'seed':seed,
                    'iq_hash_a':iq_hash_before,'iq_hash_b':iq_hash_after,
                    'config_hash_a':config_hash,'config_hash_b':config_hash,
                    'same_configuration':True,'fault_injected':False,'path':path,
                    'path_a':oa,'path_b':ob,'valid':valid,'detector_executed':detected is not None,
                    'detected':detected,'config':case.model_dump(mode='json'),**extra})
        adapter.stream.synchronize()
    finally:
        adapter.close()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'environment':env,'gpu_receiver_executed':True,'samples':results},indent=2)+'\n')


if __name__=='__main__': main()
