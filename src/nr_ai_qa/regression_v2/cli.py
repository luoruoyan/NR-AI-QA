"""V2.4 change planning and bounded synthetic noise execution."""
import argparse
import json
import re
from pathlib import Path

from nr_ai_qa.qa.runner import ROOT
from nr_ai_qa.regression_v2.policy import import_candidates,validate_manifest,plan,verify_selection,review


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('candidates')
    sub.add_parser('assets')
    q=sub.add_parser('git-diff');q.add_argument('--before',required=True);q.add_argument('--after',required=True)
    q=sub.add_parser('impact');q.add_argument('--change-manifest',required=True);q.add_argument('--max-cases',type=int,default=20)
    q=sub.add_parser('plan');q.add_argument('--change-manifest',required=True);q.add_argument('--max-cases',type=int,default=20);q.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('execute');q.add_argument('--change-manifest',required=True);q.add_argument('--run-id',required=True);q.add_argument('--max-cases',type=int,default=20);q.add_argument('--max-gpu-seconds',type=int,default=600)
    q=sub.add_parser('resume');q.add_argument('--run-id',required=True)
    q=sub.add_parser('baseline-create');q.add_argument('--run-id',required=True);q.add_argument('--max-gpu-seconds',type=int,default=600)
    q.add_argument('--provenance-policy',choices=['strict','core-runtime'],default='core-runtime')
    q=sub.add_parser('baseline-compare');q.add_argument('--before',required=True);q.add_argument('--after',required=True)
    q=sub.add_parser('baseline-recover');q.add_argument('--run-id',required=True)
    q=sub.add_parser('workflow');q.add_argument('--run-id',required=True);q.add_argument('--mode',choices=['mock','replay','live','deterministic'],default='replay');q.add_argument('--max-gpu-seconds',type=int,default=600);q.add_argument('--change-manifest');q.add_argument('--git-root');q.add_argument('--base-ref');q.add_argument('--head-ref');q.add_argument('--scenario',choices=['noise','bg','harness'],default='noise');q.add_argument('--dry-run',action='store_true')
    q.add_argument('--provenance-policy',choices=['strict','core-runtime'],default='core-runtime')
    q.add_argument('--max-cases',type=int,default=20);q.add_argument('--max-expansion-rounds',type=int,default=2);q.add_argument('--synthetic-trigger',action='store_true')
    q=sub.add_parser('review');q.add_argument('operation',choices=['list','show','approve','reject']);q.add_argument('--id');q.add_argument('--reviewer');q.add_argument('--reason');q.add_argument('--evidence-digest');q.add_argument('--revision',type=int,default=1)
    args=p.parse_args()
    if args.command=='candidates':out=import_candidates()
    elif args.command=='baseline-create':
        from nr_ai_qa.regression_v2.baseline import create
        out=create(args.run_id,args.max_gpu_seconds,provenance_policy=args.provenance_policy)
    elif args.command=='baseline-compare':
        from nr_ai_qa.regression_v2.baseline import compare_runs
        out=compare_runs(args.before,args.after)
    elif args.command=='baseline-recover':
        from nr_ai_qa.regression_v2.baseline_recovery import recover_finalizing
        out=recover_finalizing(args.run_id)
    elif args.command=='workflow':
        from nr_ai_qa.regression_v2.workflow_v241 import execute
        out=execute(args.run_id,args.mode,args.max_gpu_seconds,args.change_manifest,args.git_root,args.base_ref,args.head_ref,args.scenario,args.dry_run,args.provenance_policy,args.max_cases,args.max_expansion_rounds,args.synthetic_trigger)
    elif args.command=='assets':
        from nr_ai_qa.regression_v2.policy import derive_assets
        out=derive_assets()
    elif args.command=='git-diff':
        from nr_ai_qa.regression_v2.change_source import git_diff
        out=git_diff(ROOT,args.before,args.after)
    elif args.command=='resume':
        from nr_ai_qa.regression_v2.execution import resume_completed
        out=resume_completed(args.run_id)
    elif args.command=='review':
        from nr_ai_qa.regression_v2.policy import derive_assets
        bank=import_candidates()+derive_assets();by_id={x['regression_id']:x for x in bank}
        if args.operation=='list':out=bank
        elif args.id not in by_id:raise ValueError('Unknown regression candidate')
        elif args.operation=='show':out=by_id[args.id]
        else:
            if not args.reviewer or not args.reason:raise ValueError('Explicit reviewer and reason are required')
            if not args.evidence_digest or args.evidence_digest!=by_id[args.id].get('evidence_digest'):
                raise ValueError('Explicit evidence digest must match the displayed candidate')
            print(json.dumps({'candidate_under_review':by_id[args.id]},indent=2,ensure_ascii=False),flush=True)
            out=review(by_id[args.id],args.reviewer,args.operation.upper()+'D' if args.operation=='approve' else 'REJECTED',args.reason,args.revision)
            folder=ROOT/'reports/regression_v2/reviews';folder.mkdir(parents=True,exist_ok=True)
            if not re.fullmatch(r'[A-Za-z0-9_-]+',args.id):raise ValueError('Invalid ID')
            from nr_ai_qa.regression_v2.review_store import record_review
            record_review(folder,out,by_id[args.id])
    else:
        change=validate_manifest(json.loads(Path(args.change_manifest).read_text()))
        if args.command in {'impact','plan'}:
            import uuid
            from nr_ai_qa.regression_v2.workflow_v241 import execute
            rid='v242-plan-'+uuid.uuid4().hex[:12]
            out=execute(rid,mode='deterministic',scenario=change['scenario'],dry_run=True,
                        max_cases=args.max_cases,supplied_change=change)
            out['artifacts']=str(ROOT/'reports/regression_v2'/rid)
        else:
            from nr_ai_qa.regression_v2.execution import execute_noise
            out=execute_noise(change,args.run_id,args.max_cases,args.max_gpu_seconds)
    print(json.dumps(out,indent=2,ensure_ascii=False))
    return 2 if (out.get('status') in {'PLAN_BLOCKED','BLOCKED'} or
                 args.command=='baseline-recover' and out.get('status')=='NEEDS_MANUAL_REVIEW') else 0


if __name__=='__main__':raise SystemExit(main())
