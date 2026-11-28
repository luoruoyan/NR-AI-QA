"""Run and summarize clean-vs-clean observations, reporting binomial uncertainty."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.cli import ROOT
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.coverage_v2.v22_cli import load_run


def summarize(samples):
    report={}
    for detector in ('DMRS','NOISE_LLR'):
        rows=[x for x in samples if x.get('detector')==detector]
        valid=[x for x in rows if x.get('valid') is True and x.get('fault_injected') is False and
               x.get('same_configuration') is True and x.get('iq_hash_a')==x.get('iq_hash_b') and
               bool(x.get('config_hash_a')) and x.get('config_hash_a')==x.get('config_hash_b') and
               x.get('detector_executed') is True and type(x.get('detected')) is bool and
               x.get('clean_receives',0)>=2]
        if len({x['seed'] for x in valid})!=len(valid) or len({x['iq_hash_a'] for x in valid})!=len(valid):
            raise ValueError('Duplicate seeds or IQs cannot count as independent samples')
        n=len(valid);k=sum(x['detected'] for x in valid)
        if n:
            z=1.959963984540054;p=k/n;den=1+z*z/n
            center=(p+z*z/(2*n))/den;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
            ci=[0.0 if k==0 else max(0,center-radius),1.0 if k==n else min(1,center+radius)]
        else: ci=None
        report[detector]={'valid_clean_pairs':n,'false_positive_pairs':k if n else None,
                          'invalid_or_incomplete_pairs':len(rows)-n,
                          'empirical_false_alarm_rate':k/n if n else None,'wilson_95':ci,
                          'qualification':'MEASURED' if n>=8 else 'INSUFFICIENT_EVIDENCE',
                          'performance_claim':None,
                          'detector_scope':('paired payload/CRC difference' if detector=='DMRS' else
                                            'existing numerical LLR threshold, excluding injection-verification gate')}
    return report


def write_clean_report(root, identity):
    out=root/'clean_control_matrix.json';log=root/'clean_control_container.log'
    data=json.loads(out.read_text())
    previous=root/'false_alarm_report.json'
    if previous.exists():
        old=json.loads(previous.read_text()).get('_provenance',{})
        if (old.get('matrix_sha256')!=hashlib.sha256(out.read_bytes()).hexdigest() or
                old.get('container_log_sha256')!=hashlib.sha256(log.read_bytes()).hexdigest()):
            raise ValueError('Clean-control evidence hash mismatch')
    env=data.get('environment') or {}
    if (data.get('gpu_receiver_executed') is not True or env.get('commit')!=identity['sdk_commit'] or
            env.get('GPU')!='NVIDIA H20' or env.get('compute_capability')!='9.0' or
            env.get('CUDA_version')!='13.3' or
            env.get('image_digest')!='sha256:fe79b31fe1703d6dbca78c72fa4463b0192804c97fb45f97d8ce740513affa24'):
        raise ValueError('Clean-control GPU provenance mismatch')
    report=summarize(data['samples'])
    report['_provenance']={'SDK_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
        'gpu_receiver_executed':data.get('gpu_receiver_executed'),
        'matrix_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
        'container_log_sha256':hashlib.sha256(log.read_bytes()).hexdigest(),
        'calibration':'no calibration on evaluation data; existing fixed numerical thresholds',
        'environment':data.get('environment')}
    write_json(root/'false_alarm_report.json',report)
    with (root/'false_alarm_report.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['detector','valid_clean_pairs','false_positive_pairs','empirical_false_alarm_rate','wilson_95','qualification']);w.writeheader()
        for detector in ('DMRS','NOISE_LLR'): w.writerow({'detector':detector,**{k:report[detector][k] for k in w.fieldnames if k!='detector'}})
    print(json.dumps({k:v for k,v in report.items() if k!='_provenance'}))
    return int(any(report[d]['qualification']!='MEASURED' for d in ('DMRS','NOISE_LLR')))


def run_container(run_id):
    root,identity=load_run(run_id)
    out=root/'clean_control_matrix.json';log=root/'clean_control_container.log';cid=root/'clean_control.cid'
    if out.exists() or log.exists(): raise ValueError('Clean-control results already exist')
    argv=['scripts/run_qa_container.sh','-m','nr_ai_qa.coverage_v2.clean_controls_gpu',
          '--out',out.relative_to(ROOT).as_posix()]
    env={k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ}
    env['NRQA_CONTAINER_CIDFILE']=str(cid)
    with log.open('w') as stream:
        with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as process:
            try: rc=process.wait(timeout=180)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                GpuExecutor._cancel(process,cid,stream,env);raise
    if rc or not out.exists(): raise RuntimeError('Clean-control GPU container failed')
    return write_clean_report(root,identity)
