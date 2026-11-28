"""Bounded advisor integration: reorder only existing optional legacy profiles."""


def approved_experiment_ids(candidates):
    # Only known reviewed assets can map to the fixed experiment dispatcher.
    mapping={'REG-NOISE-INJECTION':'NOISE-NUMERIC','REG-BG-COMPONENT':'BG-COMPONENT',
             'BG-R067-BOUNDARY':'BG-COMPONENT','BG-R067-DECODER':'BG-DECODER'}
    result=[]
    for candidate in candidates:
        from nr_ai_qa.regression_v2.review_store import validate_review
        validate_review(candidate.get('review',{}),candidate)
        cid=candidate.get('regression_id')
        if candidate.get('review_status')!='APPROVED' or cid not in mapping:
            raise ValueError('Approved candidate lacks an allowed executor')
        if mapping[cid] in result:raise ValueError('Duplicate approved execution')
        result.append(mapping[cid])
    return result


def apply_advice(deterministic,proposal,mandatory):
    if (len(proposal)!=len(set(proposal)) or set(proposal)!=set(deterministic) or
        not set(mandatory)<=set(proposal) or proposal[:len(mandatory)]!=deterministic[:len(mandatory)]):
        raise ValueError('Advisor cannot remove, add or move mandatory cases')
    return {'deterministic_order':deterministic,'actual_order':proposal,
            'effect':'OPTIONAL_ORDER_CHANGED' if proposal!=deterministic else 'NO_SELECTION_EFFECT'}


def execute(run_id,mode='replay',max_gpu_seconds=600,change_manifest=None,git_root=None,base_ref=None,head_ref=None,scenario='noise',dry_run=False,provenance_policy='core-runtime',max_cases=20,max_expansion_rounds=2,synthetic_trigger=False,supplied_change=None):
    """One admitted plan controls every profile, component, Host and adaptive execution."""
    import json,re,time,html
    from pathlib import Path
    from nr_ai_qa.qa.runner import ROOT
    from nr_ai_qa.regression_v2.provenance import digest
    from nr_ai_qa.coverage_v2.reporting import write_json
    from nr_ai_qa.regression_v2.case_registry import registry,verify_selection
    from nr_ai_qa.regression_v2.execution_plan import freeze,validate_plan,admit_case
    from nr_ai_qa.regression_v2.selector import select,get_approved_regression_candidates
    from nr_ai_qa.regression_v2.policy import validate_manifest,import_candidates,derive_assets
    from nr_ai_qa.regression_v2.impact import analyze_change
    from nr_ai_qa.regression_v2.change_integration import normalize_manifest,normalize_git
    from nr_ai_qa.regression_v2.case_qualification import qualify_case
    from nr_ai_qa.regression_v2.comparison import quality_verdicts
    from nr_ai_qa.regression_v2.batch_execution import execute_profiles
    from nr_ai_qa.regression_v2.experiment_qualification import qualify_experiment,counters
    from nr_ai_qa.regression_v2.feedback_loop import run_feedback
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,40}',run_id) or not 0<max_gpu_seconds<=600 or
        type(max_cases) is not int or not 0<=max_cases<=20 or not 0<=max_expansion_rounds<=2):raise ValueError('Invalid execution budget/run ID')
    root=ROOT/'reports/regression_v2'/run_id;root.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+max_gpu_seconds
    try:
        if git_root:change,impact=normalize_git(git_root,base_ref,head_ref,scenario,execution_root=ROOT)
        else:
            data=(supplied_change if supplied_change is not None else json.loads(Path(change_manifest).read_text()) if change_manifest else
                  json.loads((ROOT/f'configs/regression_v2/scenario_{scenario}.json').read_text()))
            if data.get('source_type')=='VERIFIED_MANIFEST':change,impact=normalize_manifest(data,ROOT)
            else:change=validate_manifest(data);impact=analyze_change(change)
        write_json(root/'change_qualification.json',change);write_json(root/'impact_qualification.json',impact)
        if (impact['status'] not in {'SCENARIO_ANALYZED','IMPACT_ANALYZED'} or impact.get('unmapped_changes') or impact.get('unmapped_requirements') or
            not impact.get('admission_checks') or not all(impact['admission_checks'].values())):
            raise ValueError('IMPACT_REVIEW_REQUIRED')
        rows=registry();pool=[rows[cid]|{'priority':'P0'} for cid in impact['candidate_case_ids']]
        available={o for row in rows.values() for o in row['required_oracles']}
        # Only immutable, evidence/review-bound candidate definitions can upgrade a diagnostic row.
        approved=[];pending=[]
        for category in change['change_categories']:
            bank=get_approved_regression_candidates({'category':category},available)
            for c in bank['approved']:
                if c['regression_id'] not in {x['regression_id'] for x in approved}:approved.append(c)
            pending+=bank['pending']
        mapping={'REG-NOISE-INJECTION':'NOISE-NUMERIC','REG-BG-COMPONENT':'BG-COMPONENT',
                 'BG-R067-BOUNDARY':'BG-COMPONENT','BG-R067-DECODER':'BG-DECODER'}
        approved_by_case={}
        approved_targets=[]
        for c in approved:
            eid=mapping.get(c['regression_id'])
            if eid not in rows or not set(c['required_oracle_ids'])<=set(rows[eid]['required_oracles']):raise ValueError('Approved executor unavailable')
            approved_by_case.setdefault(eid,[]).append(c)
            target='reviewed_candidate:'+c['regression_id']+':'+c['candidate_sha256']
            approved_targets.append(target)
            rows[eid]=rows[eid]|{'source':'APPROVED_REGRESSION','candidate_definitions':approved_by_case[eid],
                                'targets':rows[eid]['targets']+[target]}
            pool=[p for p in pool if p['case_id']!=eid]+[rows[eid]|{'priority':'P0'}]
        if any(not row['required_oracles'] or not set(row['required_oracles'])<=available for row in pool):raise ValueError('REQUIRED_ORACLE_UNAVAILABLE')
        mandatory=list(impact['mandatory_targets'])+approved_targets
        impact=impact|{'mandatory_targets':mandatory}
        write_json(root/'impact_qualification.json',impact)
        selection=select(pool,mandatory,max_cost=sum(x['cost'] for x in pool),registry_rows=rows)
        verification=verify_selection(pool,selection['selected'],mandatory,rows)
        planned_count=sum((2 if scenario=='noise' and rows[c]['execution_type']=='PROFILE_GPU' else 1)
                          for c in selection['selected'] if rows[c]['execution_type']!='HOST')
        if selection['status']!='READY' or not verification['mandatory_complete'] or planned_count>max_cases:raise ValueError('PLAN_BLOCKED: mandatory budget/coverage')
        write_json(root/'mandatory_targets.json',mandatory);write_json(root/'selection_plan.json',selection)
        write_json(root/'requirement_test_oracle_registry.json',rows)
        write_json(root/'selection_independent_verification.json',verification)
        context={'task':'REGRESSION_SELECTION','change_id':change['change_id'],'mandatory':selection['selected'],
                 'approved_cases':selection['selected'],'budget':len(selection['selected']),'impact':impact}
        advice={'mode':mode,'status':'NOT_USED','accepted':[],'calls':[]}
        if mode!='deterministic':
            import yaml
            from nr_ai_qa.ai.llm_client import LlmClient,LlmError
            from nr_ai_qa.ai.regression_advisor import ask
            replay=None
            if mode=='replay':
                replay=root/'replay.json';write_json(replay,{'format_version':1,'prompt_version':'nrqa-v242','source':'offline_fixture','scenario_origin':'SYNTHETIC_REPLAY_FIXTURE',
                  'responses':[{'purpose':'triage','suite':'pusch','response':{'change_id':change['change_id'],
                  'recommended_case_ids':selection['selected'],'rationale':[],'additional_risks':[]}}]})
            try:
                client=LlmClient(mode,yaml.safe_load((ROOT/'configs/ai_config.yaml').read_text())['llm']|{'max_retries':0},'nrqa-v242',replay=replay)
                advice=ask(client,context)
                if advice.get('accepted'):selection['selected']=apply_advice(selection['selected'],advice['accepted'],set(context['mandatory']))['actual_order']
            except (LlmError,ValueError):advice={'mode':mode,'status':'LIVE_NOT_VERIFIED' if mode=='live' else 'DETERMINISTIC_FALLBACK','calls':[]}
        write_json(root/'ai_context.json',context);write_json(root/'ai_response.json',advice)
        write_json(root/'approved_candidate_qualification.json',{'approved':approved,'pending':sorted(set(pending))})
        plan=freeze(change,impact,selection,rows);write_json(root/'execution_plan.json',plan)
        (root/'execution_plan_sha256.txt').write_text(plan['plan_sha256']+'\n')
        if dry_run:
            summary={'status':'DRY_RUN','plan_sha256':plan['plan_sha256'],'selected':selection['selected'],'planned_gpu_cases':planned_count}
            write_json(root/'workflow_summary.json',summary);return summary
    except (OSError,ValueError,KeyError,TypeError) as exc:
        summary={'status':'PLAN_BLOCKED','reason':str(exc),'actual_gpu_cases':0,'current':'BLOCKED','change_qualification':'BLOCKED'}
        write_json(root/'quality_gate.json',summary);write_json(root/'workflow_summary.json',summary);return summary
    results=[];experiments=[];actual_gpu=0;comparison={'comparison_qualification':'NO_BASELINE'}
    def confirm_plan():
        if json.loads((root/'execution_plan.json').read_text())!=plan:raise ValueError('Frozen plan changed')
        validate_plan(plan,rows)
    try:
        confirm_plan()
        profiles=[e for e in plan['entries'] if e['execution_type']=='PROFILE_GPU']
        if scenario=='noise':
            from nr_ai_qa.regression_v2.baseline import create,compare_runs,_requalify,_id
            baseline_ids=[]
            for number in (1,2):
                confirm_plan();bid=run_id+f'-b{number}';baseline_ids.append(bid)
                for entry in profiles:admit_case(plan,entry['case_id'],entry['input'],rows)
                remaining=int(deadline-time.monotonic())
                if remaining<=0:raise TimeoutError('STOP_BUDGET_EXHAUSTED')
                q=create(bid,remaining,[e['case_id'] for e in profiles if e['family']=='pusch'],
                         {'change_sha256':digest(change),'plan_sha256':plan['plan_sha256']},provenance_policy,planned_cases=profiles)
                _,cases,raw,paths=_requalify(_id(bid))
                for f,out in raw.items():
                    for row in out['records']:
                        c=row['test_parameters'];checked=qualify_case(row,c,project=ROOT)
                        if not set(rows[c['case_id']]['required_oracles'])<=set(checked['observed_oracles']):
                            checked.update(status='BLOCKED',qualified=False)
                        checked.update(gpu_executed=True,actual_execution=True,evidence_path=row['evidence_path'],
                          plan_sha256=plan['plan_sha256'],baseline_id=bid,source='REAL_GPU')
                        results.append(checked);actual_gpu+=1
            comparison=compare_runs(*baseline_ids)
        elif profiles:
            results+=execute_profiles(plan,profiles,root,deadline,rows)
            actual_gpu+=sum(r['gpu_executed'] is True for r in results)
        diag_root=None
        for e in plan['entries']:
            confirm_plan();admit_case(plan,e['case_id'],e['input'],rows)
            if e['execution_type']=='HOST':
                from nr_ai_qa.regression_v2.host_invariants import run
                host=run(e,plan,rows)
                host['evidence_path']=str((root/'evidence'/(e['case_id']+'.json')).relative_to(ROOT))
                write_json(ROOT/host['evidence_path'],host);results.append(host)
            elif e['execution_type']=='GPU_EXPERIMENT':
                if diag_root is None:
                    from nr_ai_qa.investigation.cli import prepare,load_run
                    did=run_id+'-diag';prepare(did);diag_root,identity=load_run(did)
                from nr_ai_qa.investigation.runner import run_gpu
                rid='round_'+str(len(experiments)+1).zfill(2)
                returned=run_gpu(diag_root,identity,rid,e['case_id'],deadline)
                folder=diag_root/'rounds'/rid/e['case_id']
                for c in approved_by_case.get(e['case_id'],[]):
                    validate_review=__import__('nr_ai_qa.regression_v2.review_store',fromlist=['validate_review']).validate_review
                    validate_review(c['review'],c)
                checked=qualify_experiment(diag_root,folder,identity,e,returned,candidate=approved_by_case.get(e['case_id'],[None])[0])
                checked.update(case_id=e['case_id'],actual_execution=True,plan_sha256=plan['plan_sha256'],input_sha256=e['input_sha256'],
                               source='REAL_GPU',execution_policy=e['source'])
                results.append(checked);experiments.append(checked);actual_gpu+=checked['gpu_executed'] is True
        write_json(root/'case_execution_results.json',results)
        write_json(root/'functional_numerical_diff.json',comparison)
        differential_events=[]
        if comparison.get('comparison_qualification')=='COMPARABLE_EXACT':
            for cid,fields in comparison.get('cases',{}).items():
                for name,value in fields.items():
                    if isinstance(value,dict) and value.get('status') in {'NEW_FAILURE','NEW_NUMERICAL_DEVIATION'}:
                        differential_events.append({'event_type':'COMPARISON','case_id':cid,'field':name,
                            'status':value['status'],'comparison_sha256':digest(comparison)})
        known_evidence={}
        def register_feedback(values):
            for value in values:
                name=value.get('evidence_path')
                if name:
                    path=(ROOT/name).resolve()
                    if not path.is_relative_to(ROOT/'reports'):raise ValueError('Feedback path outside reports')
                    known_evidence[name]={'raw_sha256':digest(json.loads(path.read_text())),
                         'case_id':value['case_id'],'input_sha256':value['input_sha256'],
                         'plan_sha256':value['plan_sha256'],'baseline_id':value.get('baseline_id')}
            write_json(root/'feedback_evidence_registry.json',known_evidence)
        register_feedback(results)
        def load_event(reference):
            if reference.get('event_type')=='COMPARISON':
                from nr_ai_qa.regression_v2.baseline import compare_runs
                saved=json.loads((root/'functional_numerical_diff.json').read_text())
                actual=compare_runs(saved['before'],saved['after'])
                if digest(actual)!=reference['comparison_sha256'] or saved!=actual:raise ValueError('Differential evidence changed')
                finding=actual['cases'][reference['case_id']][reference['field']]['status']
                if finding!=reference['status']:raise ValueError('Differential status mismatch')
                return {'evidence_id':'comparison:'+digest(reference),'trigger_source':'REAL_GPU',
                        'classification':'NEW_NUMERICAL_DEVIATION' if finding=='NEW_NUMERICAL_DEVIATION' else 'CONFIRMED_NEW_FUNCTIONAL_FAILURE'}
            if reference.get('trigger_source')=='SYNTHETIC_TRIGGER':
                if not synthetic_trigger:raise ValueError('Synthetic trigger not authorized')
                return {'evidence_id':'SYNTHETIC:'+plan['plan_sha256'],'trigger_source':'SYNTHETIC_TRIGGER','classification':'SYNTHETIC_SCENARIO'}
            if reference.get('source')!='REAL_GPU':return None
            if 'evidence_path' not in reference:return None
            # Re-read the actual raw case rather than trusting a qualification boolean.
            binding=known_evidence.get(reference['evidence_path'])
            if binding is None:raise ValueError('Unregistered feedback evidence')
            path=(ROOT/reference['evidence_path']).resolve()
            if not path.is_relative_to(ROOT/'reports'):raise ValueError('Untrusted feedback path')
            raw=json.loads(path.read_text());cid=raw.get('case_id',raw.get('experiment_id'))
            if (digest(raw)!=binding['raw_sha256'] or cid!=binding['case_id'] or
                rows[cid]['input_sha256']!=binding['input_sha256']):raise ValueError('Feedback case/input/evidence hash mismatch')
            if raw.get('experiment_id'):
                from nr_ai_qa.investigation.reconcile import verify_experiment
                folder=path.parent;runroot=folder.parents[2];identity=json.loads((runroot/'run_identity.json').read_text())
                actual=verify_experiment(runroot,folder,identity)
                from nr_ai_qa.regression_v2.experiment_qualification import check_result
                checked=check_result(actual,rows[cid])
                if checked['status']!='FAIL':return None
                return {'evidence_id':str(path)+':'+digest(raw),'trigger_source':'REAL_GPU','classification':'CONFIRMED_NEW_FUNCTIONAL_FAILURE'}
            if binding['baseline_id']:
                from nr_ai_qa.regression_v2.baseline import _requalify,_id
                qualifier,_,_,_=_requalify(_id(binding['baseline_id']))
                if qualifier['plan_sha256']!=binding['plan_sha256']:raise ValueError('Feedback plan mismatch')
            c=rows[cid]['input'];q=qualify_case(raw,c,project=ROOT,evidence_path=path)
            if not q['evidence_qualified']:raise ValueError('Feedback observation integrity failed')
            if q['status']!='FAIL':return None
            return {'evidence_id':str(path)+':'+digest(raw),'trigger_source':'REAL_GPU','classification':'CONFIRMED_NEW_FUNCTIONAL_FAILURE'}
        def choose(events,executed):
            targets={'noise':['receiver_neighbor'],'bg':['rx_consistency'],'harness':[]}[scenario]
            covered={t for r in results for t in rows[r['case_id']]['targets'] if r.get('qualified',r.get('oracle_qualified'))}
            return [row for row in rows.values() if set(row['targets'])&set(targets)-covered and row['case_id'] not in executed and row['execution_type']=='PROFILE_GPU']
        def expand(batch,number):
            nonlocal actual_gpu
            extra_impact={'status':'SCENARIO_ANALYZED','stage':'adaptive','mandatory_targets':sorted({t for e in batch for t in e['targets']})}
            ext=freeze(change,extra_impact,{'selected':[e['case_id'] for e in batch]},rows)
            extroot=root/('adaptive_%02d'%number);extroot.mkdir();write_json(extroot/'execution_plan.json',ext)
            values=execute_profiles(ext,batch,extroot,deadline,rows)
            actual_gpu+=sum(r['gpu_executed'] is True for r in values)
            results.extend(values);register_feedback(values);return values
        feedback=run_feedback(results+differential_events+([{'trigger_source':'SYNTHETIC_TRIGGER'}] if synthetic_trigger else []),load_event,choose,expand,
                 max_rounds=max_expansion_rounds,remaining_cases=max_cases-actual_gpu,deadline=deadline)
        write_json(root/'adaptive_rounds.json',feedback)
        if feedback['rounds']:
            write_json(root/'investigation_handoff.json',{'change_id':change['change_id'],'evidence_ids':[r['trigger_evidence_ids'] for r in feedback['rounds']],
                       'classification':'SYNTHETIC_SCENARIO' if synthetic_trigger else 'REQUIRES_INVESTIGATION','review_status':'PENDING_REVIEW','confirmed_product_defect':False})
        write_json(root/'case_execution_results.json',results)
        complete=[r['case_id'] for r in results if r.get('actual_execution')]
        confirm_plan()
        from collections import Counter
        execution_counts=Counter(complete)
        if any(execution_counts[e['case_id']]!=e['repetitions'] for e in plan['entries']):raise ValueError('Actual executions differ from frozen repetitions')
        # Recompute achieved impact from the independent registry, not supplied result targets.
        targets={t for cid in complete for t in rows[cid]['targets']}
        missing=set(impact['mandatory_targets'])-targets
        differences=[x['status'] for case in comparison.get('cases',{}).values() for x in case.values() if isinstance(x,dict) and 'status' in x]
        verdict=quality_verdicts(results+(['NOT_RUN'] if missing else []),comparison['comparison_qualification'],change['source'],differences,
                                mandatory=selection['selected'],completed=complete)
        if scenario=='harness' and verdict['current']=='PASS' and change['source']=='SYNTHETIC_CHANGE_SCENARIO':
            verdict['change_qualification']='SCENARIO_VALIDATED'
        if feedback['stop_reason']=='STOP_EVIDENCE_REVIEW_REQUIRED':verdict.update(current='BLOCKED',change_qualification='NOT_ASSESSED')
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,TimeoutError) as exc:
        verdict={'current':'BLOCKED','differential':'INCOMPARABLE','change_qualification':'NOT_ASSESSED'}
        write_json(root/'execution_error.json',{'error':type(exc).__name__,'reason':str(exc)[:500]})
        feedback={'stop_reason':'STOP_EVIDENCE_REVIEW_REQUIRED','rounds':[]}
    write_json(root/'adaptive_rounds.json',feedback)
    write_json(root/'functional_numerical_diff.json',comparison)
    write_json(root/'oracle_qualification.json',[{'case_id':r['case_id'],'oracle_qualified':r.get('oracle_qualified'),'observed_oracles':r.get('observed_oracles',[])} for r in results])
    write_json(root/'evidence_qualification.json',[{'case_id':r['case_id'],'evidence_qualified':r.get('evidence_qualified'),'evidence_path':r.get('evidence_path')} for r in results])
    approved_outputs=[r for r in experiments if r.get('execution_policy')=='APPROVED_REGRESSION']
    write_json(root/'approved_candidate_results.json',counters(approved_outputs)|{'results':approved_outputs})
    write_json(root/'approved_candidate_qualification.json',{'approved':approved,'pending':sorted(set(pending)),
               'execution_counts':counters(approved_outputs),'results':approved_outputs})
    write_json(root/'diagnostic_execution_results.json',counters(experiments)|{'results':experiments})
    write_json(root/'quality_gate.json',verdict)
    summary={'run_id':run_id,'status':'COMPLETED' if verdict['current'] in {'PASS','WARN'} else 'BLOCKED','scenario':scenario,'verdicts':verdict,
             'actual_gpu_cases':actual_gpu,'selected_cases':selection['selected'],'pending_candidates':sorted(set(pending)),
             'actual_product_change':False,'evidence_policy':provenance_policy,'adaptive_stop':feedback['stop_reason'],
             'elapsed_seconds':round(time.monotonic()-start,3),'ai_mode':mode,
             'llm_calls':sum(c.get('mode')=='live' for c in advice.get('calls',[])),
             'recorded_or_mock_responses':sum(c.get('mode')!='live' for c in advice.get('calls',[]))}
    write_json(root/'workflow_summary.json',summary)
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><h1>Regression decision integrity</h1><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre><p><a href="execution_plan.json">Frozen plan</a> | <a href="case_execution_results.json">Actual results</a> | <a href="quality_gate.json">Quality gate</a></p>')
    return summary
