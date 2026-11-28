"""V2.2 fixed-domain planning and bounded coverage loop CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import yaml
from nr_ai_qa.ai.coverage_planner import choose, make_context
from nr_ai_qa.ai.llm_client import LlmClient, LlmError
from nr_ai_qa.coverage_v2.candidate_generator import generate_candidates
from nr_ai_qa.coverage_v2.candidate_ranker import rank_candidates
from nr_ai_qa.coverage_v2.gap_planner import load_baseline, uncovered
from nr_ai_qa.coverage_v2.cli import ROOT, OUT_ROOT
from nr_ai_qa.coverage_v2.reporting import write_json

PROMPT = 'nrqa-v22-v1'


def run_root(run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', run_id):
        raise ValueError('Invalid run ID')
    return OUT_ROOT / run_id


def load_run(run_id):
    root = run_root(run_id)
    if not root.is_dir() or not (root/'workflow_identity.json').is_file():
        raise ValueError('Unknown V2.2 run')
    identity = json.loads((root/'workflow_identity.json').read_text())
    if identity['model_sha256'] != hashlib.sha256((ROOT/'specs/coverage_models/pusch_v2_1.yaml').read_bytes()).hexdigest():
        raise ValueError('MODEL_HASH_MISMATCH')
    return root, identity


def prepare(run_id, max_cases=20, max_rounds=4, max_gpu_seconds=600, max_llm_calls=3):
    if not (1 <= max_cases <= 20 and 1 <= max_rounds <= 4 and 1 <= max_gpu_seconds <= 600 and 0 <= max_llm_calls <= 3):
        raise ValueError('Budget exceeds configured V2.2 bounds')
    snapshot = load_baseline()
    gaps = uncovered(snapshot)
    config = yaml.safe_load((ROOT/'configs/coverage_v2_2.yaml').read_text())
    pool = generate_candidates(snapshot, gaps)
    ranked = rank_candidates(pool, gaps, config['weights'])
    remaining = {g['obligation_id'] for g in gaps}
    proposed = []
    for c in ranked:
        hits = remaining & set(c['target_obligation_ids'])
        if hits:
            proposed.append({'candidate_id':c['candidate_id'], 'predicted_new_targets':sorted(hits)})
            remaining -= hits
    root = run_root(run_id)
    root.mkdir(parents=True, exist_ok=False)
    identity = {'run_id':run_id, 'model_sha256':snapshot['model_sha256'],
                'sdk_commit':'4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c',
                'budget':{'max_cases':max_cases, 'max_rounds':max_rounds, 'max_cases_per_round':6,
                          'max_gpu_seconds':max_gpu_seconds, 'max_llm_calls':max_llm_calls}}
    context = make_context(snapshot,gaps,ranked,min(6,max_cases))
    write_json(root/'workflow_identity.json',identity)
    write_json(root/'coverage_model_snapshot.json',snapshot['model'])
    write_json(root/'coverage_snapshot_before.json',snapshot['summary'])
    write_json(root/'coverage_gaps_before.json',gaps)
    write_json(root/'historical_requalification.json',snapshot['audits'])
    write_json(root/'baseline_status.json',snapshot['statuses'])
    write_json(root/'obligations.json',snapshot['obligations'])
    write_json(root/'candidate_pool.json',pool)
    write_json(root/'candidate_ranking.json',ranked)
    write_json(root/'ai_context.json',context)
    write_json(root/'dry_run.json',{'predicted_plan':proposed, 'unreachable_targets':sorted(remaining),
                                   'goal_count':len(gaps), 'candidate_count':len(pool),
                                   'not_gpu_evidence':True})
    return root, len(pool), len(gaps), sorted(remaining)


def call_ai(run_id, mode, replay=None):
    root, identity = load_run(run_id)
    if mode not in ('mock','replay','live'):
        raise ValueError('Invalid mode')
    context = json.loads((root/'ai_context.json').read_text())
    candidates = json.loads((root/'candidate_ranking.json').read_text())
    gaps = json.loads((root/'coverage_gaps_before.json').read_text())
    attempt = 1
    if mode == 'live':
        prior = sorted(root.glob('ai_live_attempt_*.json'))
        legacy = root/'ai_live.json'
        if legacy.exists() and not prior:
            previous = json.loads(legacy.read_text())
            write_json(root/'ai_live_attempt_01.json', previous)
            prior = [root/'ai_live_attempt_01.json']
        if prior and json.loads(prior[-1].read_text()).get('accepted'):
            raise ValueError('Accepted live response already exists for this run')
        attempt = len(prior)+1
        if attempt > identity['budget']['max_llm_calls']:
            raise ValueError('LLM call budget exhausted')
    config = yaml.safe_load((ROOT/'configs/ai_config.yaml').read_text())['llm']
    if mode == 'live':
        config = config | {'max_retries': 0, 'max_completion_tokens': 2500}
        # Keep live output bounded: the deterministic planner fills the batch.
        context['budget']['max_cases'] = min(context['budget']['max_cases'], 3)
        write_json(root/f'ai_context_live_attempt_{attempt:02d}.json',context)
    try:
        client = LlmClient(mode, config, PROMPT, replay=Path(replay) if replay else None)
    except LlmError as exc:
        result = {'mode': mode, 'accepted': [], 'rejected': [{'reason': type(exc).__name__,
                    'detail': str(exc)[:200]}], 'calls': [], 'response': None, 'response_sha256': None}
        if mode == 'live':
            result['context_snapshot'] = f'ai_context_live_attempt_{attempt:02d}.json'
            write_json(root/f'ai_live_attempt_{attempt:02d}.json',result)
        write_json(root/f'ai_{mode}.json',result)
        print(json.dumps({'mode':mode,'accepted':0,'status':'LIVE_NOT_VERIFIED' if mode=='live' else 'REJECTED'}))
        return 1
    result = choose(client, context, candidates, gaps)
    if mode == 'live':
        result['context_snapshot'] = f'ai_context_live_attempt_{attempt:02d}.json'
        write_json(root/f'ai_live_attempt_{attempt:02d}.json',result)
    write_json(root/f'ai_{mode}.json',result)
    if mode == 'mock':
        fixture = {'format_version':1,'prompt_version':PROMPT,'source':'offline_fixture',
                   'responses':[{'purpose':'coverage','suite':'pusch','response':result['response']}]}
        write_json(root/'replay_fixture.json',fixture)
    print(json.dumps({'mode':mode, 'accepted':len(result['accepted']), 'rejected':result['rejected'],
                      'model_id':client.model_id, 'calls':client.calls},ensure_ascii=False))
    return int(not result['accepted'])


def main(argv=None):
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--run-id',required=True);q.add_argument('--max-cases',type=int,default=20)
    q.add_argument('--max-rounds',type=int,default=4);q.add_argument('--max-gpu-seconds',type=int,default=600)
    q.add_argument('--max-llm-calls',type=int,default=3)
    q=sub.add_parser('plan');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=('mock','replay','live'),required=True)
    q.add_argument('--replay')
    q=sub.add_parser('execute');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=('deterministic','live','mock','replay'),default='deterministic');q.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('resume');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=('deterministic','live','mock','replay'),default='deterministic')
    q=sub.add_parser('clean-control');q.add_argument('--run-id',required=True)
    q=sub.add_parser('gap');q.add_argument('--run-id',required=True)
    q=sub.add_parser('report');q.add_argument('--run-id',required=True)
    q=sub.add_parser('run');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=('deterministic','live','mock'),default='deterministic')
    q.add_argument('--max-cases',type=int,default=20);q.add_argument('--max-rounds',type=int,default=4)
    q.add_argument('--max-gpu-seconds',type=int,default=600);q.add_argument('--max-llm-calls',type=int,default=3)
    q.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv)
    if args.command=='prepare':
        root,n,g,missing=prepare(args.run_id,args.max_cases,args.max_rounds,args.max_gpu_seconds,args.max_llm_calls)
        print(json.dumps({'run':str(root),'candidates':n,'gaps':g,'unreachable':missing}));return 0
    if args.command=='plan':
        return call_ai(args.run_id,args.mode,args.replay)
    if args.command=='gap':
        root,_=load_run(args.run_id)
        f=root/'coverage_gaps_after.json' if (root/'coverage_gaps_after.json').exists() else root/'coverage_gaps_before.json'
        print(f.read_text());return 0
    if args.command=='report':
        root,_=load_run(args.run_id)
        path=root/'report.html'
        if not path.is_file(): raise ValueError('Report has not been generated')
        print(path);return 0
    if args.command=='run':
        prepare(args.run_id,args.max_cases,args.max_rounds,args.max_gpu_seconds,args.max_llm_calls)
        if args.dry_run:
            print((run_root(args.run_id)/'dry_run.json').read_text());return 0
        if args.mode!='deterministic' and call_ai(args.run_id,args.mode):
            print('AI selection unavailable; deterministic fallback')
            args.mode='deterministic'
        from nr_ai_qa.coverage_v2.adaptive_runner import run
        return run(args.run_id,args.mode)
    if args.command in ('execute','resume'):
        if args.command=='execute' and args.dry_run:
            root,_=load_run(args.run_id);print((root/'dry_run.json').read_text());return 0
        from nr_ai_qa.coverage_v2.adaptive_runner import run
        return run(args.run_id,args.mode,resume=args.command=='resume')
    if args.command=='clean-control':
        from nr_ai_qa.coverage_v2.clean_controls import run_container
        return run_container(args.run_id)


if __name__=='__main__':
    raise SystemExit(main())
