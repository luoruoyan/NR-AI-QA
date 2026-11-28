"""Bounded, evidence-driven V2.3 investigation entry point."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import yaml
from nr_ai_qa.ai.llm_client import LlmClient, LlmError
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.investigation.ai_investigator import ask
from nr_ai_qa.investigation.experiments import catalog
from nr_ai_qa.investigation.registry import ROOT,MODEL,file_hash,hypotheses,load_anomalies

OUT=ROOT/'reports/investigation'
PROMPT='nrqa-v23-v1'


def run_path(run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',run_id): raise ValueError('Invalid run id')
    return OUT/run_id


def prepare(run_id):
    anomalies=load_anomalies(); hyps=hypotheses(); exps=catalog(); model_hash=file_hash(MODEL)
    root=run_path(run_id);root.mkdir(parents=True,exist_ok=False)
    noise=next(x for x in anomalies if x['anomaly_id']=='NOISE-VARIANCE')
    context={'task':'DIAGNOSTIC_INVESTIGATION','model_sha256':model_hash,
        'sdk_commit':'4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c',
        'observations':[noise], 'known_facts':['Observed controlled noise offset and LLR changes; no established BLER regression.'],
        'unknown_facts':['Whether paired error probability changes at the fixed -3.5 dB point.'],
        'hypotheses':[h for h in hyps if h['anomaly_id']=='NOISE-VARIANCE'],
        'allowed_evidence_ids':noise['evidence_ids'], 'allowed_experiment_ids':['NOISE-NUMERIC'],
        'experiments':[exps['NOISE-NUMERIC']], 'budget':{'gpu_seconds':600,'tb':128},
        'rules':['Select the registered experiment only; never choose a verdict, issue shell commands, or claim a product defect.']}
    identity={'run_id':run_id,'model_sha256':model_hash,'sdk_commit':context['sdk_commit'],
              'oracle_version':'nrqa-v23-oracles-v1','budget':{'max_rounds':3,'max_experiments_per_round':4,
                  'max_llm_calls':4,'max_gpu_seconds':600,'max_statistical_tb':64}}
    for name,obj in [('run_identity.json',identity),('anomaly_registry.json',anomalies),('hypothesis_registry.json',hyps),
                     ('experiment_candidates.json',list(exps.values())),('ai_context.json',context),
                     ('experiment_plan.json',{'round_1':['BG-COMPONENT','NOISE-NUMERIC','HARNESS-AUDIT'],
                                               'round_2':'selected after round-1 evidence','fixed_confirmation':'NOISE-STAT'})]:
        write_json(root/name,obj)
    print(json.dumps({'run_id':run_id,'anomalies':len(anomalies),'hypotheses':len(hyps),'experiments':len(exps)}))
    return 0


def load_run(run_id):
    root=run_path(run_id)
    identity=json.loads((root/'run_identity.json').read_text())
    if identity['run_id']!=run_id or identity['model_sha256']!=file_hash(MODEL): raise ValueError('MODEL_HASH_MISMATCH')
    return root,identity


def plan(run_id, mode, replay=None):
    root,identity=load_run(run_id); context=json.loads((root/'ai_context.json').read_text());exps=catalog()
    prior=sorted(root.glob('ai_live_attempt_*.json')) if mode=='live' else []
    if mode=='live' and len(prior)>=identity['budget']['max_llm_calls']: raise ValueError('LLM_BUDGET_EXHAUSTED')
    if mode=='live':
        context['rules'] += ['Return exactly one recommendation. Keep explanation under 200 characters and expected_discriminator under 200 characters.']
        write_json(root/f'ai_context_live_attempt_{len(prior)+1:02d}.json',context)
    cfg=yaml.safe_load((ROOT/'configs/ai_config.yaml').read_text())['llm'] | {'max_retries':0,'max_completion_tokens':1800}
    try:
        client=LlmClient(mode,cfg,PROMPT,replay=Path(replay) if replay else None)
        result=ask(client,context,exps)
    except LlmError as exc:
        result={'mode':mode,'accepted':[],'rejected':[{'reason':type(exc).__name__}], 'response':None,'calls':[]}
    if mode=='live': write_json(root/f'ai_live_attempt_{len(prior)+1:02d}.json',result)
    write_json(root/f'ai_{mode}.json',result)
    if mode=='mock':
        write_json(root/'replay_fixture.json',{'format_version':1,'prompt_version':PROMPT,'source':'offline_fixture',
             'responses':[{'purpose':'triage','suite':'pusch','response':result['response']}]})
    print(json.dumps({'mode':mode,'accepted':len(result['accepted']),'rejected':result['rejected'],
                      'calls':result['calls']},ensure_ascii=False))
    return int(not result['accepted'])


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--run-id',required=True)
    q=sub.add_parser('plan');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=['mock','replay','live'],required=True);q.add_argument('--replay')
    q=sub.add_parser('execute');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=['mock','replay','live','deterministic'],default='deterministic')
    q=sub.add_parser('resume');q.add_argument('--run-id',required=True)
    q=sub.add_parser('audit-harness');q.add_argument('--run-id',required=True)
    q=sub.add_parser('report');q.add_argument('--run-id',required=True)
    args=p.parse_args()
    if args.command=='prepare':return prepare(args.run_id)
    if args.command=='plan':return plan(args.run_id,args.mode,args.replay)
    if args.command=='audit-harness':
        from nr_ai_qa.investigation.host_audit import execute
        return execute(args.run_id)
    if args.command=='report':
        from nr_ai_qa.investigation.runner import refresh_report
        return refresh_report(args.run_id)
    from nr_ai_qa.investigation.runner import execute,resume
    return execute(args.run_id,args.mode) if args.command=='execute' else resume(args.run_id)


if __name__=='__main__': raise SystemExit(main())
