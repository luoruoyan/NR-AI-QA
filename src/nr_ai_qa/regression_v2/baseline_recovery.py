"""Fail-closed recovery after both baseline subprocesses wrote exit journals.

No GPU is launched here. Earlier crash windows, missing inputs, or source changes
remain NEEDS_MANUAL_REVIEW; only complete, requalified artifacts are counted.
"""
import json
from pathlib import Path
from nr_ai_qa.regression_v2 import baseline
from nr_ai_qa.regression_v2.exit_journal import verify_exit_journal
from nr_ai_qa.regression_v2.provenance import source_manifest,compare_provenance,digest,completeness
from nr_ai_qa.regression_v2.runtime_attestation import build_attestation
from nr_ai_qa.regression_v2.core_provenance import qualify_core,POLICY_SHA256


def recover_finalizing(run_id):
    root=baseline._id(run_id);project=baseline.ROOT
    try:
        if (root/'baseline_qualification.json').exists():
            qualified,cases,_,_=baseline._requalify(root)
            if not qualified.get('qualified'):raise ValueError('Existing baseline is not qualified')
            return {'run_id':run_id,'status':'ALREADY_COUNTED_NO_REEXECUTION',
                    'case_ids':[case['case_id'] for family in ('pusch','ldpc') for case in cases[family]]}
        manifest=json.loads((root/'baseline_manifest.json').read_text())
        policy=manifest.get('provenance_policy','strict')
        if policy not in {'strict','core-runtime'}:raise ValueError('Unknown evidence policy')
        source=json.loads((root/'source_manifest.json').read_text())
        after=json.loads((root/'source_manifest_after.json').read_text())
        cases=json.loads((root/'baseline_inputs.json').read_text())
        context=json.loads((root/'exit_journal_context.json').read_text())
        if (manifest.get('run_id')!=run_id or digest(source)!=manifest.get('source_sha256') or
            digest(cases)!=manifest.get('input_sha256') or not compare_provenance(source,after)):
            raise ValueError('Source, input or run binding mismatch')
        if (context.get('run_id')!=run_id or context.get('sdk_commit')!=manifest.get('sdk_commit') or
            context.get('oracle_sha256')!=manifest.get('source_sha256') or context.get('model_sha256')!=manifest.get('model_sha256') or
            context.get('change_sha256')!=manifest.get('change_sha256') or context.get('plan_sha256')!=manifest.get('plan_sha256')):
            raise ValueError('Journal identity mismatch')
        snapshot={k:v for k,v in source.items() if k not in {'runtime_dependency_audit','runtime_mounts'}}
        if not compare_provenance(snapshot,source_manifest(project,baseline.policy_dependencies(policy))):
            raise ValueError('Current evaluator/source changed')
        git=baseline.subprocess.run(['git','-C',str(project/'sdk/aerial-cuda-accelerated-ran'),'rev-parse','HEAD'],
                                     check=True,capture_output=True,text=True).stdout.strip()
        if git!=manifest['sdk_commit'] or git!=baseline.PINNED_COMMIT:raise ValueError('SDK commit mismatch')
        model=baseline._sha_file(project/'specs/coverage_models/pusch_v2_1.yaml')
        if model!=manifest['model_sha256']:raise ValueError('Coverage model mismatch')
        probe=project/'reports/investigation'/('v241-probe-'+run_id)/'rounds/round_01'
        if baseline._sha_file(probe/'sdk_probe_manifest.json')!=context['probe_sha256']:raise ValueError('Probe hash mismatch')
        probes=baseline.verify_probe(probe,model,cases['pusch'])
        for case in cases['pusch']:
            p=probes[case['case_id']];t=baseline.tbs_trace(case['mcs'],case['num_prbs'])
            if (p['sdk_tbs']!=t['expected_tbs'] or p['sdk_qm']!=t['Qm'] or p['sdk_rate_numerator']/1024!=t['target_code_rate']):
                raise ValueError('SDK probe disagreement')
        runtime_root=project/'reports/investigation'/('v241-runtime-'+run_id)
        if baseline._sha_file(runtime_root/'image_before.json')!=context['image_preflight_sha256']:
            raise ValueError('Preflight binding mismatch')
        paths=json.loads((runtime_root/'image_paths.json').read_text())['paths']
        image_before=json.loads((runtime_root/'image_before.json').read_text())
        image_after=json.loads((runtime_root/'image_after.json').read_text())
        for stage in ('before','after'):
            if not (runtime_root/f'image_{stage}.log').is_file():raise ValueError('Preflight log missing')
        mounts=([json.loads((root/'runtime'/name).read_text()) for name in ('qa_before.json','qa_after.json','venv_before.json','venv_after.json')]
                if policy=='strict' else [])
        loaded=[];traces=[];case_rows=[];journal_hashes={};envs=[]
        for family in ('pusch','ldpc'):
            folder=(project/'reports/ai'/('v241-'+run_id)/family).resolve()
            if not folder.is_relative_to((project/'reports/ai').resolve()):raise ValueError('Invalid GPU output path')
            expected={c['case_id']:c for c in cases[family]};args=['--suite',family]
            for cid in expected:args+=['--case',cid]
            args+=['--runtime-inventory']
            if family=='ldpc':args+=['--capture-passing-arrays']
            argv=['scripts/run_qa_container.sh','-m','nr_ai_qa.cli',*args,'--out',folder.relative_to(project).as_posix()]
            exit_check=verify_exit_journal(folder,context,expected,argv)
            if exit_check.get('status')!='EXIT_JOURNAL_VALID' or exit_check.get('returncode')!=0:
                raise ValueError('Exit, input, log or raw artifact journal invalid')
            raw=json.loads((folder/'results.json').read_text())
            if [r.get('case_id') for r in raw]!=list(expected):raise ValueError('Case order mismatch')
            for row in raw:
                cid=row['case_id'];evidence=(folder/row['evidence_path']).resolve()
                if (not evidence.is_relative_to(folder) or json.loads(evidence.read_text())!=row or
                    row['test_parameters']!=expected[cid] or
                    not baseline.evidence_is_gpu(row)):
                    raise ValueError('GPU oracle or observation binding failed')
                from nr_ai_qa.regression_v2.case_qualification import qualify_case
                bound=row | {'evidence_path':evidence.relative_to(project).as_posix()}
                if not qualify_case(bound,expected[cid],project=project)['qualified']:raise ValueError('Recovered case outcome contract failed')
                envs.append(row['actual_result']['environment'])
                case_rows.append({'case_id':cid,'status':row['status'],'evidence_sha256':baseline._sha_file(evidence),
                                  'exit_journal_sha256':baseline._sha_file(folder/'process_exit.json')})
            loaded.append(json.loads((folder/'runtime_loaded.json').read_text()))
            if policy=='strict':traces.append(baseline.verified_runtime_trace(folder,loaded[-1]))
            journal_hashes[family]=baseline._sha_file(folder/'process_exit.json')
        if not envs or any(e!=envs[0] for e in envs):raise ValueError('Environment differs between cases')
        if (envs[0].get('GPU')!='NVIDIA H20' or envs[0].get('commit')!=baseline.PINNED_COMMIT or
            envs[0].get('image_digest')!=baseline.IMAGE_DIGEST):raise ValueError('Environment provenance mismatch')
        attestation=(build_attestation(source,after,*mounts,paths,image_before,image_after,loaded,traces)
                     if policy=='strict' else qualify_core(source,after,loaded,image_before,image_after,envs))
        core_fields={}
        if policy=='core-runtime':
            core=qualify_core(source,after,loaded,image_before,image_after,envs)
            if (manifest.get('evidence_policy_sha256')!=POLICY_SHA256 or core['status']!='CORE_RUNTIME_QUALIFIED' or
                json.loads((root/'core_runtime_qualification.json').read_text())!=core):raise ValueError('Core runtime binding failed')
            core_fields={'core_runtime_sha256':baseline._sha_file(root/'core_runtime_qualification.json')}
        elif attestation['status']!='RUNTIME_BOUND':raise ValueError('PROVENANCE_INCOMPLETE: runtime attestation')
        finalized=source
        if attestation['status']=='RUNTIME_BOUND':
            finalized=source | {'runtime_dependency_audit':source['runtime_dependency_audit'] | {'loaded_native_libraries':'HASH_BOUND'},
                       'native_runtime_binding':{'before_sha256':digest(image_before),'after_sha256':digest(image_after),'unresolved':[]}}
        source_quality=completeness(finalized)
        if policy=='core-runtime':source_quality={'status':core['status'],'policy_id':core['policy_id'],'failed_checks':core['failed_checks']}
        if policy=='strict' and source_quality['status']!='PROVENANCE_COMPLETE':raise ValueError('Incomplete source proof')
        # Only the final-checkpoint loss window is automatically recoverable:
        # indexes and full raw observations must already exist and agree with
        # the exit-journal-bound subprocess output. Earlier windows fail closed.
        saved_results=json.loads((root/'baseline_results.json').read_text())
        saved_index=json.loads((root/'baseline_evidence.json').read_text())
        observed={x['case_id']:x for x in case_rows}
        if set(saved_index)!=set(observed) or set(saved_results)!={'pusch','ldpc'}:
            raise ValueError('Baseline indexes incomplete')
        for family in ('pusch','ldpc'):
            rows=saved_results[family].get('records') or []
            if [x['case_id'] for x in rows]!=[x['case_id'] for x in cases[family]]:
                raise ValueError('Saved baseline case order mismatch')
            for row in rows:
                cid=row['case_id'];entry=saved_index[cid]
                if row['status']!=observed[cid]['status'] or entry['evidence_sha256']!=observed[cid]['evidence_sha256']:
                    raise ValueError('Saved baseline observation mismatch')
                for kind in ('evidence','arrays'):
                    artifact=(project/entry[kind]).resolve()
                    if not artifact.is_relative_to((project/'reports/ai').resolve()) or baseline._sha_file(artifact)!=entry[kind+'_sha256']:
                        raise ValueError('Saved baseline artifact mismatch')
        attestation_path=root/'runtime_attestation.json'
        if attestation_path.exists():
            if json.loads(attestation_path.read_text())!=attestation:raise ValueError('Saved runtime attestation mismatch')
        else:
            with attestation_path.open('x') as stream:json.dump(attestation,stream,sort_keys=True,indent=2)
        ai_root=project/'reports/ai'/('v241-'+run_id)
        env=envs[0]|{'python_venv':(project/'sdk/aerial-cuda-accelerated-ran/pyaerial/.venv/pyvenv.cfg').read_text()}
        qualification=manifest|core_fields|{'qualified':True,'status':'CURRENT_BASELINE_QUALIFIED',
            'functional_evidence_qualified':True,'source_completeness':source_quality,
            'environment_sha256':digest(env),'environment':env,'source_after_sha256':digest(after),
            'probe_manifest_sha256':context['probe_sha256'],'probe_path':probe.parent.parent.relative_to(project).as_posix(),
            'gpu_cases':len(case_rows),'results_sha256':baseline._sha_file(root/'baseline_results.json'),
            'evidence_index_sha256':baseline._sha_file(root/'baseline_evidence.json'),
            'runtime_attestation_sha256':baseline._sha_file(attestation_path),'runtime_root':runtime_root.relative_to(project).as_posix(),
            'runtime_path_list_sha256':baseline._sha_file(runtime_root/'image_paths.json'),
            'runtime_preflight_log_sha256':{stage:baseline._sha_file(runtime_root/f'image_{stage}.log') for stage in ('before','after')},
            'exit_journal_context_sha256':baseline._sha_file(root/'exit_journal_context.json'),
            'exit_journal_sha256':journal_hashes,
            'runner_logs':{family:{'path':(ai_root/family/'container.log').relative_to(project).as_posix(),
                           'returncode':0,'sha256':baseline._sha_file(ai_root/family/'container.log')} for family in ('pusch','ldpc')},
            'runtime_loaded_paths':{family:(ai_root/family/'runtime_loaded.json').relative_to(project).as_posix() for family in ('pusch','ldpc')},
            'runtime_loaded_sha256':{family:baseline._sha_file(ai_root/family/'runtime_loaded.json') for family in ('pusch','ldpc')}}
        baseline._requalify(root,qualification=qualification)
        # Exclusive creation prevents overwriting an existing historical result.
        with (root/'baseline_qualification.json').open('x') as stream:
            json.dump(qualification,stream,sort_keys=True,indent=2);stream.write('\n')
        record={'run_id':run_id,'status':'RECOVERED_VALIDATED','case_rows':case_rows,'source_sha256':manifest['source_sha256'],
                'change_sha256':context['change_sha256'],'plan_sha256':context['plan_sha256'],
                'probe_sha256':context['probe_sha256'],'image_preflight_sha256':context['image_preflight_sha256'],
                'preflight_log_sha256':{stage:baseline._sha_file(runtime_root/f'image_{stage}.log') for stage in ('before','after')},
                'journal_sha256':journal_hashes,'runtime_attestation_sha256':digest(attestation),'new_gpu_executions':0,
                'scope':'Recovered completed evidence only; not a new GPU execution or product change.'}
        folder=root/'recovery';folder.mkdir(exist_ok=True);checkpoint=folder/'finalization.json'
        if checkpoint.exists():
            if json.loads(checkpoint.read_text())!=record:raise ValueError('Recovered checkpoint mismatch')
            return {'run_id':run_id,'status':'ALREADY_COUNTED_NO_REEXECUTION','case_ids':[x['case_id'] for x in case_rows]}
        with checkpoint.open('x') as f:json.dump(record,f,indent=2,sort_keys=True);f.write('\n')
        return {'run_id':run_id,'status':'RECOVERED_VALIDATED','case_ids':[x['case_id'] for x in case_rows]}
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:
        return {'run_id':run_id,'status':'NEEDS_MANUAL_REVIEW','reason':str(exc)[:350]}
