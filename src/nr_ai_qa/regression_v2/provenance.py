"""Explicit source provenance; capture before and after execution."""
import hashlib
import json
import re
from pathlib import Path


def source_manifest(root, sources):
    root=Path(root).resolve();rows=[]
    if not sources:raise ValueError('PROVENANCE_INCOMPLETE')
    for name,role in sorted(sources.items()):
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError('PROVENANCE_INCOMPLETE: '+name)
        rows.append({'relative_path':name,'role':role,'applicability':'declared execution dependency',
                     'version':'sha256','sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    return {'schema':'nrqa-v241-sources-v1','files':rows}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def compare_provenance(before,after):
    return before==after and bool(before.get('files'))


def completeness(manifest):
    """Do not infer complete third-party runtime binding from a partial source list."""
    audit=manifest.get('runtime_dependency_audit') or {}
    mounts=manifest.get('runtime_mounts') or {};missing=[]
    for name in ('venv_loaded_modules','qa_dependency_mount'):
        record=mounts.get(name) or {}
        if (audit.get(name)!='HASH_BOUND' or not isinstance(record.get('file_count'),int) or record['file_count']<=0 or
            not re.fullmatch(r'[0-9a-f]{64}',str(record.get('entries_sha256','')))):
            missing.append(name)
    native=manifest.get('native_runtime_binding') or {}
    if (audit.get('loaded_native_libraries')!='HASH_BOUND' or native.get('unresolved') or
        not re.fullmatch(r'[0-9a-f]{64}',str(native.get('before_sha256',''))) or
        native.get('before_sha256')!=native.get('after_sha256')):
        missing.append('loaded_native_libraries')
    return {'status':'PROVENANCE_INCOMPLETE' if missing else 'PROVENANCE_COMPLETE',
            'missing_runtime_bindings':missing}
