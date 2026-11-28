"""Exercise mock/replay planning against previously qualified real GPU evidence."""
import argparse
import json
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.investigation.cli import load_run
from nr_ai_qa.investigation.feedback import evaluate,next_experiments
from nr_ai_qa.investigation.reconcile import verify_experiment
from nr_ai_qa.investigation.registry import hypotheses
from nr_ai_qa.investigation.runner import verify_ai


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--mode',choices=['mock','replay'],required=True);a=p.parse_args()
    root,identity=load_run(a.run_id);accepted=verify_ai(root,a.mode)
    if not accepted:raise ValueError('No approved offline proposal')
    results={}
    for eid in ('NOISE-NUMERIC','BG-COMPONENT'):
        results[eid]=verify_experiment(root,root/'rounds/round_01'/eid,identity)
    _,first=evaluate(hypotheses(),results);next_ids=next_experiments(first,set(results))
    for eid in next_ids:
        results[eid]=verify_experiment(root,root/'rounds/round_02'/eid,identity)
    _,final=evaluate(hypotheses(),results)
    output={'mode':a.mode.upper(),'new_gpu_executions':0,'evidence_source':'REPLAYED_QUALIFIED_REAL_GPU_RECORDS',
            'accepted_proposals':accepted,'round_1_updates':first,'round_2_selected_from_feedback':next_ids,
            'round_2_updates':final,'note':'Historical execution is replayed, not a new GPU run or live LLM call.'}
    write_json(root/f'offline_workflow_{a.mode}.json',output)
    print(json.dumps({'mode':a.mode,'new_gpu_executions':0,'round_2_selected':next_ids}))


if __name__=='__main__':main()
