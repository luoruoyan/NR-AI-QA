"""Fresh, provenance-bound fixed-input GPU baselines; historical runs are never rewritten."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.coverage_v2.hardening import tbs_trace
from nr_ai_qa.coverage_v2.probe_pipeline import run_probe,verify_probe
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.qa.coverage_registry import CoverageRegistry,evidence_is_gpu,IMAGE_DIGEST
from nr_ai_qa.qa.runner import ROOT,validate_case,PINNED_COMMIT
from nr_ai_qa.regression_v2.provenance import source_manifest,digest,compare_provenance,completeness
from nr_ai_qa.regression_v2.comparison import qualify_comparison,numerical_diff,quality_verdicts
from nr_ai_qa.regression_v2.runtime_inventory import tree_snapshot,attach_mount_attestation,parse_native_trace
from nr_ai_qa.regression_v2.runtime_preflight import run_image_preflight,validate_paths
from nr_ai_qa.regression_v2.runtime_attestation import build_attestation
from nr_ai_qa.regression_v2.core_provenance import qualify_core, POLICY_SHA256

PUSCH=['P01-GOLDEN','P02-CONSISTENCY','P05-NOISE-FAULT','P04-DMRS']
LDPC=['GOLD-QPSK']


def dependencies():
    result={}
    for d in ('src/nr_ai_qa','configs','specs'):
        for p in (ROOT/d).rglob('*'):
            if p.is_file() and p.suffix in {'.py','.yaml','.json'} and '__pycache__' not in p.parts:
                result[p.relative_to(ROOT).as_posix()]='project source/configuration'
    for p in (ROOT/'sdk/aerial-cuda-accelerated-ran/pyaerial/src/aerial').rglob('*.py'):
        result[p.relative_to(ROOT).as_posix()]='SDK Python source'
    for p in (ROOT/'sdk/aerial-cuda-accelerated-ran/build-pyaerial-x86').rglob('*.so*'):
        if p.is_file():result[p.relative_to(ROOT).as_posix()]='SDK native shared library'
    for name in ('scripts/run_qa_container.sh',
      'sdk/aerial-cuda-accelerated-ran/pyaerial/.venv/pyvenv.cfg',
      'sdk/aerial-cuda-accelerated-ran/build-pyaerial-x86/cuPHY/src/cuphy/libcuphy.so',
      'sdk/aerial-cuda-accelerated-ran/build-pyaerial-x86/cuPHY/src/cuphy/libcuphy_ldpc.so'):
        result[name]='native binary or execution environment'
    matches=list((ROOT/'sdk/aerial-cuda-accelerated-ran/pyaerial/src/aerial/pycuphy').glob('_pycuphy*.so'))
    if len(matches)!=1:raise ValueError('PROVENANCE_INCOMPLETE: _pycuphy extension')
    result[matches[0].relative_to(ROOT).as_posix()]='native extension'
    return result


def _id(run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',run_id):raise ValueError('Invalid run ID')
    return ROOT/'reports/regression_v2'/run_id


def _sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def policy_dependencies(policy):
    sources=dependencies()
    if policy=='core-runtime':
        sources={p:role for p,role in sources.items() if role!='SDK native shared library' or
                 Path(p).name in {'libcuphy.so','libcuphy_ldpc.so'}}
    return sources


def capture_source(runtime_dir,stage,policy):
    if stage not in {'before','after'} or policy not in {'strict','core-runtime'}:raise ValueError('Invalid source capture')
    if policy=='core-runtime':return source_manifest(ROOT,policy_dependencies(policy)),None,None
    qa=tree_snapshot(ROOT/'environment/stage1-python')
    venv=tree_snapshot(ROOT/'sdk/aerial-cuda-accelerated-ran/pyaerial/.venv/lib/python3.12/site-packages')
    write_json(runtime_dir/f'qa_{stage}.json',qa);write_json(runtime_dir/f'venv_{stage}.json',venv)
    return attach_mount_attestation(source_manifest(ROOT,dependencies()),qa,venv),qa,venv


def verified_runtime_trace(folder,loaded):
    """Re-derive the workload trace from its bound container log; never trust a summary alone."""
    trace=json.loads((folder/'runtime_trace.json').read_text())
    actual=parse_native_trace((folder/'container.log').read_text(errors='replace'),loaded.get('process_id'))
    if trace!=actual:raise ValueError('Native loader trace/log mismatch')
    return trace


def create(run_id,max_gpu_seconds=600,pusch_order=None,execution_context=None,provenance_policy='strict',planned_cases=None):
    if not 0<max_gpu_seconds<=600:raise ValueError('Budget exceeded')
    if provenance_policy not in {'strict','core-runtime'}:raise ValueError('Unknown provenance policy')
    pusch_order=list(PUSCH if pusch_order is None else pusch_order)
    if planned_cases is None and (len(pusch_order)!=len(set(pusch_order)) or set(pusch_order)!=set(PUSCH) or pusch_order[:2]!=PUSCH[:2]):
        raise ValueError('Baseline ordering must preserve mandatory cases and approved legacy pool')
    root=_id(run_id);root.mkdir(parents=True,exist_ok=False)
    deadline=time.monotonic()+max_gpu_seconds
    runtime_dir=root/'runtime';runtime_dir.mkdir()
    try:
        source,qa_before,venv_before=capture_source(runtime_dir,'before',provenance_policy);source_hash=digest(source)
        write_json(root/'source_manifest.json',source);(root/'source_manifest_sha256.txt').write_text(source_hash+'\n')
        git=subprocess.run(['git','-C',str(ROOT/'sdk/aerial-cuda-accelerated-ran'),'rev-parse','HEAD'],check=True,capture_output=True,text=True).stdout.strip()
        if git!=PINNED_COMMIT:raise ValueError('SDK commit mismatch')
        registry=CoverageRegistry();families={'pusch':pusch_order,'ldpc':LDPC}
        if planned_cases is not None:
            families={f:[e['case_id'] for e in planned_cases if e['family']==f] for f in ('pusch','ldpc')}
            if any(e['execution_type']!='PROFILE_GPU' for e in planned_cases) or len({e['case_id'] for e in planned_cases})!=len(planned_cases):raise ValueError('Invalid profile plan')
        if not families['pusch']:raise ValueError('Baseline requires PUSCH probe path; use component dispatcher for LDPC-only plans')
        cases={family:[validate_case(registry.profiles[family][cid]).model_dump(mode='json') for cid in ids] for family,ids in families.items()}
        baseline_plan=[{'case_id':c['case_id'],'family':f,'input_sha256':digest(c),'input':c} for f,items in cases.items() for c in items]
        if planned_cases is not None and any(next(e for e in planned_cases if e['case_id']==c['case_id'])['input_sha256']!=digest(c) for items in cases.values() for c in items):raise ValueError('Frozen baseline input differs')
        write_json(root/'baseline_execution_plan.json',baseline_plan)
        inputs=digest(cases);model=hashlib.sha256((ROOT/'specs/coverage_models/pusch_v2_1.yaml').read_bytes()).hexdigest()
        write_json(root/'baseline_inputs.json',cases)
        binding=execution_context or {'change_sha256':digest({'kind':'BASELINE_ONLY'}),
                                      'plan_sha256':digest({'families':families})}
        if set(binding)!={'change_sha256','plan_sha256'} or any(not re.fullmatch(r'[0-9a-f]{64}',str(v)) for v in binding.values()):
            raise ValueError('Invalid change/plan binding')
        identity={'run_id':run_id,'source_sha256':source_hash,'input_sha256':inputs,'sdk_commit':git,'model_sha256':model,
                  'provenance_policy':provenance_policy,
                  'evidence_policy_sha256':POLICY_SHA256 if provenance_policy=='core-runtime' else digest({'policy':'strict-runtime-v1'}),
                  'baseline_plan_sha256':digest(baseline_plan),
                  **binding,
                  'case_revisions':{cid:1 for ids in families.values() for cid in ids},'budget_seconds':max_gpu_seconds}
        write_json(root/'baseline_manifest.json',identity)
    except Exception as exc:
        write_json(root/'baseline_qualification.json',{'run_id':run_id,'qualified':False,'status':'BLOCKED',
                   'reason':type(exc).__name__+': '+str(exc)[:300]})
        raise
    probe_root=ROOT/'reports/investigation'/('v241-probe-'+run_id)
    runtime_root=ROOT/'reports/investigation'/('v241-runtime-'+run_id)
    results={};paths={};ai_root=ROOT/'reports/ai'/('v241-'+run_id)
    try:
        image_paths=validate_paths(json.loads((ROOT/'configs/regression_v2/runtime_paths_v241.json').read_text())['paths'])
        if provenance_policy=='core-runtime':
            image_paths=[p for p in image_paths if re.match(r'lib(?:cuda|cudart)\.so(?:\.|$)',Path(p).name)]
            if not image_paths:raise ValueError('Core library preflight paths missing')
        image_before=run_image_preflight(ROOT,runtime_root,'before',image_paths,deadline)
        run_probe(ROOT,probe_root,'round_01',cases['pusch'],model,deadline)
        probes=verify_probe(probe_root/'rounds/round_01',model,cases['pusch'])
        for c in cases['pusch']:
            p=probes[c['case_id']];t=tbs_trace(c['mcs'],c['num_prbs'])
            if (p['sdk_tbs']!=t['expected_tbs'] or p['sdk_qm']!=t['Qm'] or p['sdk_rate_numerator']/1024!=t['target_code_rate']):raise ValueError('SDK probe disagreement')
        journal_context={'run_id':run_id,'change_sha256':binding['change_sha256'],'plan_sha256':binding['plan_sha256'],
            'oracle_sha256':source_hash,'model_sha256':model,'probe_sha256':_sha_file(probe_root/'rounds/round_01/sdk_probe_manifest.json'),
            'image_preflight_sha256':_sha_file(runtime_root/'image_before.json'),
            'sdk_commit':git}
        write_json(root/'exit_journal_context.json',journal_context)
        ex=GpuExecutor(registry)
        for family,ids in families.items():
            args=['--suite',family]
            for cid in ids:args+=['--case',cid]
            args+=['--runtime-inventory']
            if family=='ldpc':args+=['--capture-passing-arrays']
            expected={c['case_id']:c for c in cases[family]}
            out=ex._run(args,ai_root/family,ids,deadline,expected_cases=expected,journal_context=journal_context)
            results[family]=out
            if out.get('status')!='COMPLETED' or len(out.get('records',[]))!=len(ids):raise ValueError('GPU execution evidence unavailable')
            for row in out['records']:
                from nr_ai_qa.regression_v2.case_qualification import qualify_case
                contract=qualify_case(row,expected[row['case_id']],project=ROOT)
                if not contract['qualified']:raise ValueError('Case outcome contract failed: '+str(contract['failed_checks']))
                if not row.get('real_gpu') or not evidence_is_gpu(row) or not contract['qualified']:
                    raise ValueError('GPU or Oracle result not qualified')
                arr=row['actual_result'].get('array_evidence')
                if not arr:raise ValueError('Raw observation missing: '+row['case_id'])
                path=(ai_root/family/arr).resolve()
                if not path.is_relative_to((ai_root/family).resolve()) or not path.is_file():raise ValueError('Invalid raw observation path')
                evidence=(ROOT/row['evidence_path']).resolve()
                paths[row['case_id']]={'arrays':path.relative_to(ROOT).as_posix(),'arrays_sha256':_sha_file(path),
                    'evidence':evidence.relative_to(ROOT).as_posix(),'evidence_sha256':_sha_file(evidence)}
        after,qa_after,venv_after=capture_source(runtime_dir,'after',provenance_policy)
        write_json(root/'source_manifest_after.json',after)
        if not compare_provenance(source,after):raise ValueError('PROVENANCE_CHANGED_DURING_EXECUTION')
        image_after=run_image_preflight(ROOT,runtime_root,'after',image_paths,deadline)
        loaded=[json.loads((ai_root/family/'runtime_loaded.json').read_text()) for family in families]
        envs=[r['actual_result']['environment'] for out in results.values() for r in out['records']]
        for env in envs:
            if env.get('commit')!=PINNED_COMMIT or env.get('image_digest')!=IMAGE_DIGEST or env.get('GPU')!='NVIDIA H20':raise ValueError('Environment mismatch')
        if any(env!=envs[0] for env in envs):raise ValueError('Environment changed between cases')
        env=envs[0]|{'python_venv':(ROOT/'sdk/aerial-cuda-accelerated-ran/pyaerial/.venv/pyvenv.cfg').read_text()}
        if provenance_policy=='core-runtime':
            attestation=qualify_core(source,after,loaded,image_before,image_after,envs)
        else:
            traces=[verified_runtime_trace(ai_root/family,entry) for family,entry in zip(families,loaded)]
            attestation=build_attestation(source,after,qa_before,qa_after,venv_before,venv_after,
                                          image_paths,image_before,image_after,loaded,traces)
        write_json(root/'runtime_attestation.json',attestation)
        write_json(root/'baseline_results.json',results);write_json(root/'baseline_evidence.json',paths)
        # Runtime binding is only finalized after checking observed loaded paths
        # against the actual pre/post snapshots; the pre-run manifest stays immutable.
        finalized=source
        if attestation['status']=='RUNTIME_BOUND':
            image_before_hash=digest(image_before);image_after_hash=digest(image_after)
            finalized=source | {'runtime_dependency_audit':source['runtime_dependency_audit'] | {'loaded_native_libraries':'HASH_BOUND'},
                'native_runtime_binding':{'before_sha256':image_before_hash,'after_sha256':image_after_hash,'unresolved':[]}}
        source_quality=completeness(finalized)
        qualified=source_quality['status']=='PROVENANCE_COMPLETE'
        core_fields={}
        if provenance_policy=='core-runtime':
            core=attestation
            write_json(root/'core_runtime_qualification.json',core)
            qualified=core['status']=='CORE_RUNTIME_QUALIFIED'
            source_quality={'status':core['status'],'policy_id':core['policy_id'],'failed_checks':core['failed_checks']}
            core_fields={'core_runtime_sha256':_sha_file(root/'core_runtime_qualification.json')}
        qualification=identity|core_fields|{'qualified':qualified,
             'status':'CURRENT_BASELINE_QUALIFIED' if qualified else 'PROVENANCE_INCOMPLETE',
             'functional_evidence_qualified':True,'source_completeness':source_quality,'environment_sha256':digest(env),
             'environment':env,'source_after_sha256':digest(after),'probe_manifest_sha256':_sha_file(probe_root/'rounds/round_01/sdk_probe_manifest.json'),
             'probe_path':probe_root.relative_to(ROOT).as_posix(),'gpu_cases':sum(map(len,families.values())),
             'results_sha256':_sha_file(root/'baseline_results.json'),'evidence_index_sha256':_sha_file(root/'baseline_evidence.json'),
             'runtime_attestation_sha256':_sha_file(root/'runtime_attestation.json'),
             'runtime_root':runtime_root.relative_to(ROOT).as_posix(),
             'runtime_path_list_sha256':_sha_file(runtime_root/'image_paths.json'),
             'runtime_preflight_log_sha256':{stage:_sha_file(runtime_root/f'image_{stage}.log') for stage in ('before','after')},
             'exit_journal_context_sha256':_sha_file(root/'exit_journal_context.json'),
             'exit_journal_sha256':{family:_sha_file(ai_root/family/'process_exit.json') for family in families},
             'runner_logs':{family:{'path':out['commands'][0]['log'],'returncode':out['commands'][0]['returncode'],
                 'sha256':_sha_file(ROOT/out['commands'][0]['log'])} for family,out in results.items()},
             'runtime_loaded_paths':{family:(ai_root/family/'runtime_loaded.json').relative_to(ROOT).as_posix() for family in families},
             'runtime_loaded_sha256':{family:_sha_file(ai_root/family/'runtime_loaded.json') for family in families}}
        write_json(root/'baseline_qualification.json',qualification)
        return qualification
    except Exception as exc:
        write_json(root/'baseline_qualification.json',identity|{'qualified':False,'status':'BLOCKED','reason':str(exc)[:400]})
        raise


def _requalify(root,qualification=None):
    q=qualification if qualification is not None else json.loads((root/'baseline_qualification.json').read_text())
    policy=q.get('provenance_policy','strict')
    if policy not in {'strict','core-runtime'}:raise ValueError('Unknown provenance policy')
    if policy=='strict' and q.get('evidence_policy_sha256') not in {None,digest({'policy':'strict-runtime-v1'})}:raise ValueError('Strict policy mismatch')
    source=json.loads((root/'source_manifest.json').read_text())
    after=json.loads((root/'source_manifest_after.json').read_text())
    runtime_root_value=q.get('runtime_root')
    if not runtime_root_value or not q.get('runtime_attestation_sha256'):
        raise ValueError('PROVENANCE_INCOMPLETE: runtime dependencies are not fully bound')
    runtime_root=(ROOT/runtime_root_value).resolve()
    if not runtime_root.is_relative_to((ROOT/'reports/investigation').resolve()):raise ValueError('Runtime preflight path outside allowed directory')
    if _sha_file(root/'runtime_attestation.json')!=q['runtime_attestation_sha256']:raise ValueError('Runtime attestation mismatch')
    if (_sha_file(runtime_root/'image_paths.json')!=q.get('runtime_path_list_sha256') or
        set(q.get('runtime_preflight_log_sha256',{}))!={'before','after'} or
        any(_sha_file(runtime_root/f'image_{stage}.log')!=q['runtime_preflight_log_sha256'][stage] for stage in ('before','after'))):
        raise ValueError('Runtime preflight log or path binding mismatch')
    saved=json.loads((root/'runtime_attestation.json').read_text())
    inputs=json.loads((runtime_root/'image_paths.json').read_text())['paths']
    image_before=json.loads((runtime_root/'image_before.json').read_text())
    image_after=json.loads((runtime_root/'image_after.json').read_text())
    if set(q.get('runtime_loaded_paths',{}))!={'pusch','ldpc'} or set(q.get('runtime_loaded_sha256',{}))!={'pusch','ldpc'}:
        raise ValueError('Runtime process bindings incomplete')
    loaded=[]
    for family in ('pusch','ldpc'):
        path=(ROOT/q['runtime_loaded_paths'][family]).resolve()
        if not path.is_relative_to((ROOT/'reports/ai').resolve()) or _sha_file(path)!=q['runtime_loaded_sha256'][family]:raise ValueError('Runtime process binding mismatch')
        loaded.append(json.loads(path.read_text()))
    if policy=='strict':
        mounts=[json.loads((root/'runtime'/name).read_text()) for name in ('qa_before.json','qa_after.json','venv_before.json','venv_after.json')]
        traces=[verified_runtime_trace((ROOT/q['runtime_loaded_paths'][family]).resolve().parent,entry)
                for family,entry in zip(('pusch','ldpc'),loaded)]
        verified=build_attestation(source,after,*mounts,inputs,image_before,image_after,loaded,traces)
    else:
        raw_results=json.loads((root/'baseline_results.json').read_text())
        environments=[r['actual_result']['environment'] for records in raw_results.values() for r in records['records']]
        verified=qualify_core(source,after,loaded,image_before,image_after,environments)
    if verified!=saved:raise ValueError('Runtime attestation data mismatch')
    if policy=='core-runtime':
        if q.get('evidence_policy_sha256')!=POLICY_SHA256:raise ValueError('Core evidence policy mismatch')
        if _sha_file(root/'core_runtime_qualification.json')!=q.get('core_runtime_sha256'):raise ValueError('Core runtime digest mismatch')
        raw_results=json.loads((root/'baseline_results.json').read_text())
        environments=[r['actual_result']['environment'] for records in raw_results.values() for r in records['records']]
        core=qualify_core(source,after,loaded,image_before,image_after,environments)
        if core!=json.loads((root/'core_runtime_qualification.json').read_text()) or core['status']!='CORE_RUNTIME_QUALIFIED':
            raise ValueError('Core runtime qualification failed')
    elif verified['status']!='RUNTIME_BOUND':raise ValueError('PROVENANCE_INCOMPLETE: runtime attestation failed')
    if policy=='strict':
        finalized=source | {'runtime_dependency_audit':source['runtime_dependency_audit'] | {'loaded_native_libraries':'HASH_BOUND'},
            'native_runtime_binding':{'before_sha256':digest(image_before),'after_sha256':digest(image_after),'unresolved':[]}}
        if completeness(finalized)['status']!='PROVENANCE_COMPLETE':raise ValueError('PROVENANCE_INCOMPLETE: runtime dependency metadata')
    if not q.get('qualified') or digest(source)!=q['source_sha256'] or not compare_provenance(source,after) or q['source_after_sha256']!=digest(after):raise ValueError('Source provenance invalid')
    cases=json.loads((root/'baseline_inputs.json').read_text())
    if q.get('baseline_plan_sha256'):
        declared=json.loads((root/'baseline_execution_plan.json').read_text())
        actual=[{'case_id':c['case_id'],'family':f,'input_sha256':digest(c),'input':c} for f,items in cases.items() for c in items]
        if digest(declared)!=q['baseline_plan_sha256'] or sorted(declared,key=lambda x:x['case_id'])!=sorted(actual,key=lambda x:x['case_id']):raise ValueError('Baseline execution plan mismatch')
    if digest(cases)!=q['input_sha256'] or digest(q['environment'])!=q['environment_sha256']:raise ValueError('Input/environment mismatch')
    if _sha_file(root/'baseline_results.json')!=q['results_sha256'] or _sha_file(root/'baseline_evidence.json')!=q['evidence_index_sha256']:raise ValueError('Result index mismatch')
    if _sha_file(root/'exit_journal_context.json')!=q.get('exit_journal_context_sha256'):raise ValueError('Exit context mismatch')
    context=json.loads((root/'exit_journal_context.json').read_text())
    if (context.get('run_id')!=q['run_id'] or context.get('sdk_commit')!=q['sdk_commit'] or
        context.get('model_sha256')!=q['model_sha256'] or context.get('oracle_sha256')!=q['source_sha256'] or
        context.get('probe_sha256')!=q['probe_manifest_sha256'] or context.get('change_sha256')!=q['change_sha256'] or
        context.get('plan_sha256')!=q['plan_sha256'] or context.get('image_preflight_sha256')!=_sha_file(runtime_root/'image_before.json')):
        raise ValueError('Exit journal identity mismatch')
    if set(q.get('exit_journal_sha256',{}))!={'pusch','ldpc'}:raise ValueError('Exit journals missing')
    from nr_ai_qa.regression_v2.exit_journal import verify_exit_journal
    for family in ('pusch','ldpc'):
        folder=(ROOT/q['runtime_loaded_paths'][family]).resolve().parent
        if not folder.is_relative_to((ROOT/'reports/ai').resolve()) or _sha_file(folder/'process_exit.json')!=q['exit_journal_sha256'][family]:
            raise ValueError('Exit journal digest mismatch')
        expected={c['case_id']:c for c in cases[family]};args=['--suite',family]
        for cid in expected:args+=['--case',cid]
        args+=['--runtime-inventory']
        if family=='ldpc':args+=['--capture-passing-arrays']
        command=['scripts/run_qa_container.sh','-m','nr_ai_qa.cli',*args,'--out',folder.relative_to(ROOT).as_posix()]
        verdict=verify_exit_journal(folder,context,expected,command)
        if verdict.get('status')!='EXIT_JOURNAL_VALID' or verdict.get('returncode')!=0:raise ValueError('Exit journal validation failed')
    if set(q.get('runner_logs',{}))!={'pusch','ldpc'}:raise ValueError('Runner logs missing')
    for info in q['runner_logs'].values():
        path=(ROOT/info['path']).resolve()
        if (not path.is_relative_to((ROOT/'reports/ai').resolve()) or info['returncode']!=0 or
            _sha_file(path)!=info['sha256']):raise ValueError('Runner log or exit code mismatch')
    probe=(ROOT/q['probe_path']/'rounds/round_01').resolve()
    if not probe.is_relative_to((ROOT/'reports/investigation').resolve()) or _sha_file(probe/'sdk_probe_manifest.json')!=q['probe_manifest_sha256']:raise ValueError('Probe binding mismatch')
    probes=verify_probe(probe,q['model_sha256'],cases['pusch'])
    for case in cases['pusch']:
        p=probes[case['case_id']];t=tbs_trace(case['mcs'],case['num_prbs'])
        if (p['sdk_tbs']!=t['expected_tbs'] or p['sdk_qm']!=t['Qm'] or p['sdk_rate_numerator']/1024!=t['target_code_rate']):raise ValueError('SDK probe disagreement')
    result=json.loads((root/'baseline_results.json').read_text());paths=json.loads((root/'baseline_evidence.json').read_text())
    for family,records in result.items():
        expected={c['case_id']:c for c in cases[family]}
        if {r['case_id'] for r in records['records']}!=set(expected):raise ValueError('Missing case')
        for r in records['records']:
            cid=r['case_id'];p=paths[cid]
            if r['test_parameters']!=expected[cid] or not evidence_is_gpu(r):raise ValueError('Case qualification failed')
            for kind in ('arrays','evidence'):
                path=(ROOT/p[kind]).resolve()
                if not path.is_relative_to((ROOT/'reports/ai').resolve()) or _sha_file(path)!=p[kind+'_sha256']:raise ValueError('Evidence hash mismatch')
            from nr_ai_qa.regression_v2.case_qualification import qualify_case
            if not qualify_case(r,expected[cid],project=ROOT,evidence_path=ROOT/p['evidence'],arrays_path=ROOT/p['arrays'])['qualified']:
                raise ValueError('Per-case outcome or raw binding failed')
    return q,cases,result,paths


def compare_runs(before_id,after_id):
    a,ac,ar,ap=_requalify(_id(before_id));b,bc,br,bp=_requalify(_id(after_id))
    qualification=qualify_comparison(a,b)
    report={'before':before_id,'after':after_id,'comparison_qualification':qualification,'cases':{},
            'limitations':['Same fixed SDK/environment, not a product change or repair comparison.']}
    if qualification!='COMPARABLE_EXACT':return report
    snapshot=json.loads((_id(before_id)/'source_manifest.json').read_text())
    snapshot={k:v for k,v in snapshot.items() if k not in {'runtime_dependency_audit','runtime_mounts'}}
    current=source_manifest(ROOT,policy_dependencies(a.get('provenance_policy','strict')))
    if not compare_provenance(snapshot,current):
        report['comparison_qualification']='COMPARABLE_WITH_REQUALIFICATION'
        report['limitations'].append('Current declared source differs from the historical snapshots; current evaluator requires review before reusing the old verdict.')
        return report
    for family in ar:
        before={r['case_id']:r for r in ar[family]['records']};after={r['case_id']:r for r in br[family]['records']}
        for cid,r in before.items():
            s=after[cid];fields={}
            with np.load(ROOT/ap[cid]['arrays'],allow_pickle=False) as x, np.load(ROOT/bp[cid]['arrays'],allow_pickle=False) as y:
                required={'P01-GOLDEN':{'iq','tx_payload','rx_payload','crc'},
                          'P02-CONSISTENCY':{'iq','tx_payload','fused_payload','separable_payload','fused_crc','separable_crc','llrs','eq_symbols'},
                          'P05-NOISE-FAULT':{'iq','tx_payload','clean_payload','injected_payload','clean_crc','injected_crc','clean_llrs','injected_llrs'},
                          'P04-DMRS':{'iq','tx_payload','rx_payload','crc'},
                          'GOLD-QPSK':{'payload_bytes','received_bytes','matched','decoded'}}.get(cid,{'iq','tx_payload','rx_payload','crc'})
                if not required<=set(x.files) or not required<=set(y.files):raise ValueError('Required raw observation absent: '+cid)
                common=set(x.files)&set(y.files)
                iq_same='iq' not in common or np.array_equal(x['iq'],y['iq'])
                for key in sorted(common):
                    u,v=x[key],y[key]
                    if key in {'llrs','eq_symbols','clean_llrs','injected_llrs'}:
                        fields[key]=numerical_diff(u,v,atol=1e-3,rtol=3e-3) if iq_same else {'status':'INCOMPARABLE','reason':'IQ differs'}
                    elif key in {'payload_bytes','received_bytes','tx_payload','rx_payload','fused_payload','separable_payload','crc','tb_crc','fused_crc','separable_crc','clean_crc','injected_crc'}:
                        fields[key]={'status':'UNCHANGED_PASS' if np.array_equal(u,v) else 'NEW_FAILURE'}
            fields['oracle_status']={'status':'UNCHANGED_PASS' if r['status']==s['status'] else 'NEW_FAILURE','before':r['status'],'after':s['status']}
            fields['iq_same']=iq_same
            if r['test_parameters'].get('test_type')=='awgn':fields['statistical_conclusion']={'status':'STATISTICAL_INCONCLUSIVE'}
            report['cases'][cid]=fields
    return report
