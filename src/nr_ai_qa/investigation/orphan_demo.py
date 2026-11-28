"""Real GPU orphan-recovery demonstration without deleting any evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.probe_pipeline import run_probe
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.investigation.cli import ROOT,load_run
from nr_ai_qa.investigation.experiments import catalog,validate_experiment
from nr_ai_qa.investigation.reconcile import reconcile_orphan,sha
from nr_ai_qa.investigation.runner import canonical_hash


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    root,identity=load_run(args.run_id);folder=root/'rounds/round_01/NOISE-NUMERIC'
    folder.mkdir(parents=True,exist_ok=False);exp=validate_experiment(catalog()['NOISE-NUMERIC'])
    cfg=exp['parameters'];deadline=time.monotonic()+120
    probe_case=build_case(case_id='V23-PROBE-NOISE-NUMERIC',mcs=cfg['mcs'],num_prbs=cfg['num_prbs'],
                          snr_db=cfg['snr_db'],seed=cfg['seed']).model_dump(mode='json')
    run_probe(ROOT,root,'round_01',[probe_case],identity['model_sha256'],deadline)
    source=ROOT/'src/nr_ai_qa/investigation/gpu_experiments.py';(folder/'oracle_source.txt').write_bytes(source.read_bytes())
    launch={'run_id':args.run_id,'sdk_commit':identity['sdk_commit'],'model_sha256':identity['model_sha256'],
            'oracle_version':identity['oracle_version'],'experiment':exp,'experiment_sha256':canonical_hash(exp),
            'probe_case':probe_case,'sdk_probe_scope':'separate PUSCH API probe'}
    write_json(folder/'input.json',launch)
    log=folder/'container.log';cid=folder/'container.cid'
    argv=['scripts/run_qa_container.sh','-m','nr_ai_qa.investigation.gpu_experiments',
          '--experiment','NOISE-NUMERIC','--out',folder.relative_to(ROOT).as_posix()]
    env={k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ};env['NRQA_CONTAINER_CIDFILE']=str(cid)
    with log.open('w') as stream:
        with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as proc:
            try:rc=proc.wait(timeout=max(.1,deadline-time.monotonic()))
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                GpuExecutor._cancel(proc,cid,stream,env);raise
    if rc:raise RuntimeError('Orphan demonstration GPU execution failed')
    # Deliberately omit the host checkpoint and manifest to reproduce the crash window.
    first=reconcile_orphan(root,folder,identity)
    if first['status']!='RECOVERED_VALIDATED':raise ValueError(str(first))
    checkpoint={'run_id':args.run_id,'model_sha256':identity['model_sha256'],'sdk_commit':identity['sdk_commit'],
                'oracle_version':identity['oracle_version'],'result_sha256':sha(folder/'result.json'),
                'counted_experiment_ids':['NOISE-NUMERIC'],'recovery':first}
    write_json(root/'orphan_recovery_checkpoint.json',checkpoint)
    second=reconcile_orphan(root,folder,identity)
    if second['status']!='ALREADY_COUNTED_NO_GPU_REEXECUTION':raise ValueError('Recovery checkpoint changed')
    write_json(root/'orphan_reconciliation.json',{'first':first,'second':second,
               'real_gpu':True,'case_count':1,'note':'Host checkpoint intentionally withheld; original evidence preserved.'})
    print(json.dumps({'run_id':args.run_id,'first':first['status'],'second':'ALREADY_COUNTED_NO_GPU_REEXECUTION'}))


if __name__=='__main__': main()
