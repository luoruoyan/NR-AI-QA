"""Recompute provenance from pre/post image and mount snapshots plus loaded files."""
import hashlib
import json
import posixpath
from nr_ai_qa.regression_v2.provenance import compare_provenance,digest
from nr_ai_qa.regression_v2.runtime_inventory import bind_loaded,_verified_tree_summary
from nr_ai_qa.regression_v2.runtime_preflight import validate_report


def _prehashed_trace_path(path,source,qa,venv,image_before,image_after):
    """Bind a loader path to an exact stable preflight alias or mounted regular file."""
    if not isinstance(path,str) or not path.startswith('/') or '\x00' in path:
        return False
    before={x.get('path'):x for x in image_before.get('entries',[])}
    after={x.get('path'):x for x in image_after.get('entries',[])}
    if path in before and path in after:
        a,b=before[path],after[path]
        return bool(a.get('resolved_path') and a.get('resolved_path')==b.get('resolved_path') and
                    a.get('sha256') and a.get('sha256')==b.get('sha256'))
    # Only snapshot-backed, regular files with no symlink component can use
    # lexical normalization. A traced alias outside these mounts needs a
    # preflight entry that proves its actual resolution.
    normalized=posixpath.normpath(path)
    mounts=[('/qa-deps/',qa),('/opt/nvidia/cuBB/pyaerial/.venv/lib/python3.12/site-packages/',venv)]
    for prefix,snapshot in mounts:
        if not normalized.startswith(prefix) or not path.startswith(prefix):continue
        rel=normalized[len(prefix):];parts=rel.split('/')
        if any(part in ('','.','..') for part in parts):return False
        rows={x['path']:x for x in snapshot.get('entries',[])}
        stack=[]
        for part in path[len(prefix):].split('/'):
            if part in ('','.'):continue
            if part=='..':
                if not stack:return False
                stack.pop()
            else:
                stack.append(part)
                if rows.get('/'.join(stack),{}).get('kind')=='symlink':return False
        if any(rows.get('/'.join(parts[:i]),{}).get('kind')=='symlink' for i in range(1,len(parts))):return False
        return rows.get(rel,{}).get('kind')=='file'
    return False


def build_attestation(source_before,source_after,qa_before,qa_after,venv_before,venv_after,
                      image_paths,image_before,image_after,loaded_reports,native_traces=None):
    reasons=[];bindings=[]
    if not compare_provenance(source_before,source_after):reasons.append('PROJECT_OR_SDK_SOURCE_CHANGED')
    try:
        summaries=[_verified_tree_summary(x) for x in (qa_before,qa_after,venv_before,venv_after)]
        if qa_before!=qa_after:reasons.append('QA_DEPENDENCY_MOUNT_CHANGED')
        if venv_before!=venv_after:reasons.append('VENV_MOUNT_CHANGED')
        mounts=source_before.get('runtime_mounts') or {}
        audit=source_before.get('runtime_dependency_audit') or {}
        if (mounts.get('qa_dependency_mount')!=summaries[0] or mounts.get('venv_loaded_modules')!=summaries[2] or
            audit.get('qa_dependency_mount')!='HASH_BOUND' or audit.get('venv_loaded_modules')!='HASH_BOUND'):
            reasons.append('SOURCE_MOUNT_BINDING_MISMATCH')
    except (ValueError,KeyError,TypeError):reasons.append('MOUNT_SNAPSHOT_INVALID')
    image=validate_report(image_paths,image_before,image_after)
    if image['status']!='IMAGE_FILES_HASH_BOUND':reasons.append('IMAGE_PREFLIGHT_INCOMPLETE')
    if not loaded_reports:reasons.append('LOADED_RUNTIME_INVENTORY_MISSING')
    if not isinstance(native_traces,list) or len(native_traces)!=len(loaded_reports):
        reasons.append('NATIVE_LOADER_TRACE_MISSING')
        native_traces=[]
    for number,loaded in enumerate(loaded_reports):
        rows=loaded.get('entries')
        if not isinstance(rows,list) or not rows:
            reasons.append(f'LOADED_RUNTIME_EMPTY:{number}');continue
        actual=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if loaded.get('entries_sha256')!=actual or loaded.get('status')!='LOADED_FILES_HASHED' or loaded.get('unresolved'):
            reasons.append(f'LOADED_RUNTIME_INVALID:{number}');continue
        if number < len(native_traces):
            trace=native_traces[number];paths=trace.get('paths')
            aliases={p for row in rows for p in (row.get('path'),row.get('resolved_path')) if p}
            if (not loaded.get('native_trace_requested') or trace.get('status')!='TRACE_OBSERVED' or
                trace.get('process_id')!=loaded.get('process_id') or not trace.get('control_marker_seen') or
                not isinstance(paths,list) or not paths or len(paths)!=len(set(paths)) or
                any(path not in aliases and not _prehashed_trace_path(path,source_before,qa_before,venv_before,image_before,image_after)
                    for path in paths)):
                reasons.append(f'NATIVE_LOADER_TRACE_UNBOUND:{number}')
        try:
            bound=bind_loaded(loaded,source_before,qa_before,venv_before,image.get('file_hashes',{}))
        except (ValueError,KeyError,TypeError):
            reasons.append(f'LOADED_RUNTIME_BINDING_INVALID:{number}');continue
        bindings.append(bound)
        if bound['status']!='LOADED_FILES_BOUND':reasons.append(f'LOADED_RUNTIME_UNBOUND:{number}')
    summary={'source_sha256':digest(source_before),'qa_tree_sha256':qa_before.get('entries_sha256'),
             'venv_tree_sha256':venv_before.get('entries_sha256'),
             'image_before_sha256':digest(image_before),'image_after_sha256':digest(image_after),
             'loaded_inventory_sha256':[digest(x) for x in loaded_reports],
             'native_trace_sha256':[digest(x) for x in native_traces]}
    return {'status':'PROVENANCE_INCOMPLETE' if reasons else 'RUNTIME_BOUND','failed_checks':reasons,
            'summary':summary,'binding_counts':[x['counts'] for x in bindings],
            'unbound':[x['unbound'] for x in bindings if x['unbound']]}
