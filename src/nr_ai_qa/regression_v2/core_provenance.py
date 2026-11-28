"""Versioned, user-approved qualification of the primary GPU execution stack."""
import re
from pathlib import PurePosixPath
from nr_ai_qa.regression_v2.provenance import digest, compare_provenance
from nr_ai_qa.qa.runner import PINNED_COMMIT
from nr_ai_qa.qa.coverage_registry import IMAGE_DIGEST

POLICY={'policy_id':'NRQA-CORE-EXECUTION-V1',
        'approval_basis':'User explicitly requested main execution libraries, GPU and SDK qualification on 2026-11-28',
        'required_libraries':['_pycuphy','libcuphy','libcuphy_ldpc','libcudart','libcuda'],
        'required_environment':['commit','image_digest','GPU','compute_capability','CUDA_version','pyaerial','cupy_runtime','driver_api'],
        'retained_controls':['source stability','case/input binding','SDK probe','oracle checks','raw output/log digests'],
        'excluded_from_gate':['complete third-party dependency inventory','all glibc loader aliases']}
POLICY_SHA256=digest(POLICY)


def qualify_core(source_before,source_after,loaded_reports,image_before,image_after,environments):
    failures=[];bindings=[]
    if not compare_provenance(source_before,source_after):failures.append('SOURCE_CHANGED')
    source={x['relative_path']:x['sha256'] for x in source_before.get('files',[])}
    def images(report):
        return {x.get('resolved_path'):x.get('sha256') for x in report.get('entries',[]) if x.get('resolved_path')}
    pre,post=images(image_before),images(image_after)
    if not environments:failures.append('ENVIRONMENT_MISSING')
    for env in environments:
        expected={'commit':PINNED_COMMIT,'image_digest':IMAGE_DIGEST,'GPU':'NVIDIA H20',
                  'compute_capability':'9.0','CUDA_version':'13.3','pyaerial':'2026.2+build.1'}
        if any(env.get(k)!=v for k,v in expected.items()):failures.append('ENVIRONMENT_VERSION_MISMATCH')
        if any(type(env.get(k)) is not int or env[k]<=0 for k in ('cupy_runtime','driver_api')):
            failures.append('CUDA_API_VERSION_MISSING')
    if environments and any(env!=environments[0] for env in environments):failures.append('ENVIRONMENT_CHANGED')
    if not loaded_reports:failures.append('ACTUAL_LOADED_LIBRARIES_MISSING')
    for number,loaded in enumerate(loaded_reports):
        rows=loaded.get('entries',[])
        if not rows or loaded.get('entries_sha256')!=digest(rows):
            failures.append(f'LOADED_INVENTORY_INVALID:{number}');continue
        if not loaded.get('python_version') or not loaded.get('python_executable'):
            failures.append(f'PYTHON_VERSION_MISSING:{number}')
        matches={name:[] for name in POLICY['required_libraries']}
        for entry in rows:
            path=entry.get('resolved_path','');base=PurePosixPath(path).name
            for name in matches:
                if ((name=='_pycuphy' and base.startswith('_pycuphy.') and base.endswith('.so')) or
                    (name!='_pycuphy' and (base==name+'.so' or base.startswith(name+'.so.')))):
                    matches[name].append(entry)
        for name,entries in matches.items():
            if not entries:failures.append(f'MAIN_LIBRARY_MISSING:{number}:{name}')
            for entry in entries:
                path=entry['resolved_path'];sha=entry.get('sha256')
                if path.startswith('/opt/nvidia/cuBB/'):
                    expected=source.get('sdk/aerial-cuda-accelerated-ran/'+path[len('/opt/nvidia/cuBB/'):])
                else:
                    expected=pre.get(path) if pre.get(path)==post.get(path) else None
                if not re.fullmatch(r'[0-9a-f]{64}',str(sha)) or expected!=sha:
                    failures.append(f'MAIN_LIBRARY_HASH_UNBOUND:{number}:{name}');continue
                bindings.append({'process':number,'library':name,'path':path,'sha256':sha,
                                 'version_basis':'SDK commit and binary hash' if name in {'_pycuphy','libcuphy','libcuphy_ldpc'} else 'CUDA API versions and resolved binary filename'})
    return {'status':'CORE_RUNTIME_INVALID' if failures else 'CORE_RUNTIME_QUALIFIED',
            'policy_id':POLICY['policy_id'],'policy_sha256':POLICY_SHA256,'policy':POLICY,
            'failed_checks':sorted(set(failures)),'main_library_bindings':bindings,
            'python_versions':[r.get('python_version') for r in loaded_reports]}
