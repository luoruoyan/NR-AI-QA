import json
import pytest
from nr_ai_qa.regression_v2.runtime_preflight import validate_paths, validate_report


def test_preflight_accepts_only_explicit_image_file_paths():
    paths=['/usr/lib/a.so','/lib/b.so']
    assert validate_paths(paths)==paths
    assert validate_paths(['/etc/python3.12/sitecustomize.py'])==['/etc/python3.12/sitecustomize.py']
    for bad in [['/etc/shadow'],['/usr/../etc/shadow'],['/opt/nvidia/cuBB/x'], ['/usr/x','/usr/x']]:
        with pytest.raises(ValueError):validate_paths(bad)


def test_preflight_report_requires_all_paths_and_matching_hashes():
    import hashlib
    rows=[{'path':'/usr/a','sha256':'a'*64}];h=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    before={'status':'LOADED_FILES_HASHED','entries':rows, 'entries_sha256':h,'unresolved':[]}
    after={'status':'LOADED_FILES_HASHED','entries':[{'path':'/usr/a','sha256':'a'*64}], 'entries_sha256':h,'unresolved':[]}
    assert validate_report(['/usr/a'],before,after)['status']=='IMAGE_FILES_HASH_BOUND'
    after['entries'][0]['sha256']='b'*64
    assert validate_report(['/usr/a'],before,after)['status']=='PROVENANCE_INCOMPLETE'


def test_complete_runtime_attestation_recomputes_all_bindings(tmp_path):
    import hashlib
    from nr_ai_qa.regression_v2.runtime_inventory import tree_snapshot,attach_mount_attestation
    from nr_ai_qa.regression_v2.runtime_attestation import build_attestation
    qa=tmp_path/'qa';venv=tmp_path/'venv';qa.mkdir();venv.mkdir()
    (qa/'pkg.py').write_bytes(b'a');(venv/'pkg.py').write_bytes(b'a')
    qa_snap=tree_snapshot(qa);venv_snap=tree_snapshot(venv);h=hashlib.sha256(b'a').hexdigest()
    source={'files':[{'relative_path':'src/app.py','sha256':h}]}
    rows=[{'path':'/usr/lib/a.so','resolved_path':'/usr/lib/a.so','sha256':h},
          {'path':'/qa-deps/pkg.py','resolved_path':'/qa-deps/pkg.py','sha256':h}]
    entries_hash=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    loaded={'status':'LOADED_FILES_HASHED','entries':rows,'entries_sha256':entries_hash,'unresolved':[],
            'process_id':7,'native_trace_requested':True}
    trace={'status':'TRACE_OBSERVED','process_id':7,'paths':['/usr/lib/a.so'],'control_marker_seen':True,
           'scope':'glibc dynamic-loader libs/files trace for the workload Python PID'}
    image_rows=[{'path':'/usr/lib/a.so','sha256':h}]
    image={'status':'LOADED_FILES_HASHED','entries':image_rows,'entries_sha256':hashlib.sha256(json.dumps(image_rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(), 'unresolved':[],'devices':[]}
    unattested=build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,image,[loaded])
    assert unattested['status']=='PROVENANCE_INCOMPLETE'
    source=attach_mount_attestation(source,qa_snap,venv_snap)
    assert build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,image,[loaded])['status']=='PROVENANCE_INCOMPLETE'
    good=build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,image,[loaded],[trace])
    assert good['status']=='RUNTIME_BOUND'
    missing=trace | {'paths':['/usr/lib/unobserved.so']}
    assert build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,image,[loaded],[missing])['status']=='PROVENANCE_INCOMPLETE'
    changed=image|{'entries':[{'path':'/usr/lib/a.so','sha256':'b'*64}]}
    assert build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,changed,[loaded])['status']=='PROVENANCE_INCOMPLETE'
    altered=loaded|{'entries':rows+[{'path':'/usr/lib/new.so','resolved_path':'/usr/lib/new.so','sha256':h}]}
    assert build_attestation(source,source,qa_snap,qa_snap,venv_snap,venv_snap,['/usr/lib/a.so'],image,image,[altered])['status']=='PROVENANCE_INCOMPLETE'


def test_preflight_runner_rejects_untrusted_output_root(tmp_path):
    from nr_ai_qa.regression_v2.runtime_preflight import run_image_preflight
    import time
    with pytest.raises(ValueError):run_image_preflight(tmp_path,tmp_path/'outside','before',['/usr/lib/a.so'],time.monotonic()+5)
    with pytest.raises(ValueError):run_image_preflight(tmp_path,tmp_path/'reports/investigation/x','evil',['/usr/lib/a.so'],time.monotonic()+5)


def test_native_loader_trace_is_observed_from_a_real_host_process():
    import os, subprocess, sys
    from nr_ai_qa.regression_v2.runtime_inventory import parse_native_trace
    proc=subprocess.run([sys.executable,'-c','import os; print(os.getpid())'],
                        env=os.environ | {'LD_DEBUG':'libs,files'},capture_output=True,text=True,check=True)
    trace=parse_native_trace(proc.stderr,int(proc.stdout.strip()))
    assert trace['status']=='TRACE_OBSERVED'
    assert trace['paths'] and trace['control_marker_seen']


def test_loader_alias_requires_preflight_binding_and_stable_resolution(tmp_path):
    import hashlib
    from nr_ai_qa.regression_v2.runtime_inventory import tree_snapshot,attach_mount_attestation
    from nr_ai_qa.regression_v2.runtime_attestation import build_attestation
    qa=tmp_path/'qa';venv=tmp_path/'venv';qa.mkdir();venv.mkdir()
    (qa/'x').write_bytes(b'x');(venv/'x').write_bytes(b'x')
    q=tree_snapshot(qa);v=tree_snapshot(venv);h=hashlib.sha256(b'a').hexdigest()
    source=attach_mount_attestation({'files':[{'relative_path':'src/app.py','sha256':h}]},q,v)
    rows=[{'path':'/usr/lib/a.so','resolved_path':'/usr/lib/a.so','sha256':h}]
    encode=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    loaded={'status':'LOADED_FILES_HASHED','entries':rows,'entries_sha256':encode(rows),'unresolved':[],
            'process_id':7,'native_trace_requested':True}
    trace={'status':'TRACE_OBSERVED','process_id':7,'paths':['/lib/a.so'], 'control_marker_seen':True}
    aliases=rows+[{'path':'/lib/a.so','resolved_path':'/usr/lib/a.so','sha256':h}]
    image={'status':'LOADED_FILES_HASHED','entries':aliases,'entries_sha256':encode(aliases),'unresolved':[],'devices':[]}
    result=build_attestation(source,source,q,q,v,v,['/usr/lib/a.so','/lib/a.so'],image,image,[loaded],[trace])
    assert result['status']=='RUNTIME_BOUND'
    changed=aliases[:1]+[aliases[1]|{'resolved_path':'/usr/lib/other.so'}]
    after=image|{'entries':changed,'entries_sha256':encode(changed)}
    assert build_attestation(source,source,q,q,v,v,['/usr/lib/a.so','/lib/a.so'],image,after,[loaded],[trace])['status']=='PROVENANCE_INCOMPLETE'


def test_loader_transient_venv_path_requires_real_prehashed_file(tmp_path):
    import hashlib
    from nr_ai_qa.regression_v2.runtime_inventory import tree_snapshot,attach_mount_attestation
    from nr_ai_qa.regression_v2.runtime_attestation import build_attestation
    qa=tmp_path/'qa';venv=tmp_path/'venv';qa.mkdir();venv.mkdir()
    (qa/'x').write_bytes(b'x');(venv/'module').mkdir();(venv/'libs').mkdir();(venv/'libs'/'lib.so').write_bytes(b'v')
    q=tree_snapshot(qa);v=tree_snapshot(venv);h=hashlib.sha256(b'a').hexdigest()
    source=attach_mount_attestation({'files':[{'relative_path':'src/app.py','sha256':h}]},q,v)
    rows=[{'path':'/usr/lib/a.so','resolved_path':'/usr/lib/a.so','sha256':h}]
    encode=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    loaded={'status':'LOADED_FILES_HASHED','entries':rows,'entries_sha256':encode(rows),'unresolved':[],
            'process_id':7,'native_trace_requested':True}
    trace={'status':'TRACE_OBSERVED','process_id':7,'paths':['/opt/nvidia/cuBB/pyaerial/.venv/lib/python3.12/site-packages/module/../libs/lib.so'], 'control_marker_seen':True}
    image={'status':'LOADED_FILES_HASHED','entries':rows,'entries_sha256':encode(rows),'unresolved':[],'devices':[]}
    assert build_attestation(source,source,q,q,v,v,['/usr/lib/a.so'],image,image,[loaded],[trace])['status']=='RUNTIME_BOUND'
    trace['paths']=[trace['paths'][0].replace('lib.so','missing.so')]
    assert build_attestation(source,source,q,q,v,v,['/usr/lib/a.so'],image,image,[loaded],[trace])['status']=='PROVENANCE_INCOMPLETE'
    trace['paths']=[trace['paths'][0].replace('missing.so','lib.so')]
    (venv/'module').rmdir();(venv/'module').symlink_to('libs')
    v=tree_snapshot(venv)
    source=attach_mount_attestation({'files':[{'relative_path':'src/app.py','sha256':h}]},q,v)
    assert build_attestation(source,source,q,q,v,v,['/usr/lib/a.so'],image,image,[loaded],[trace])['status']=='PROVENANCE_INCOMPLETE'
