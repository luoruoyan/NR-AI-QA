import os
import pytest
from nr_ai_qa.regression_v2.runtime_inventory import tree_snapshot, verify_tree


def test_inventory_binds_content_and_detects_additions_and_changes(tmp_path):
    root=tmp_path/'mount';root.mkdir();(root/'a.py').write_text('v1');(root/'child').mkdir();(root/'child'/'lib.so').write_bytes(b'lib')
    snapshot=tree_snapshot(root)
    assert snapshot['status']=='TREE_HASHED' and snapshot['file_count']==2
    assert verify_tree(root,snapshot)
    (root/'a.py').write_text('v2')
    assert not verify_tree(root,snapshot)
    (root/'a.py').write_text('v1');(root/'new').write_text('new')
    assert not verify_tree(root,snapshot)


def test_external_symlink_cannot_be_called_complete(tmp_path):
    root=tmp_path/'mount';root.mkdir();external=tmp_path/'outside';external.write_text('outside')
    (root/'link').symlink_to(external)
    snapshot=tree_snapshot(root)
    assert snapshot['status']=='INCOMPLETE_EXTERNAL_SYMLINK'
    assert not verify_tree(root,snapshot)


def test_missing_or_non_directory_mount_is_rejected(tmp_path):
    with pytest.raises(ValueError):tree_snapshot(tmp_path/'missing')


def test_tree_attestation_must_verify_digest_before_qualifying(tmp_path):
    from nr_ai_qa.regression_v2.runtime_inventory import attach_mount_attestation
    qa=tmp_path/'qa';venv=tmp_path/'venv';qa.mkdir();venv.mkdir()
    (qa/'a').write_text('a');(venv/'b').write_text('b')
    a=tree_snapshot(qa);b=tree_snapshot(venv)
    source={'schema':'fixture','files':[{'role':'test'}]}
    out=attach_mount_attestation(source,a,b)
    assert out['runtime_dependency_audit']['qa_dependency_mount']=='HASH_BOUND'
    assert out['runtime_dependency_audit']['venv_loaded_modules']=='HASH_BOUND'
    assert out['runtime_dependency_audit']['loaded_native_libraries']=='UNVERIFIED'
    b['entries'][0]['sha256']='0'*64
    with pytest.raises(ValueError):attach_mount_attestation(source,a,b)


def test_runtime_loaded_files_and_unreadable_paths_are_not_hidden(tmp_path):
    from nr_ai_qa.regression_v2.runtime_inventory import inventory_loaded_paths
    f=tmp_path/'lib.so';f.write_bytes(b'abc')
    result=inventory_loaded_paths([str(f),str(tmp_path/'missing.so')])
    assert result['status']=='PROVENANCE_INCOMPLETE'
    assert result['entries'][0]['sha256']
    assert result['unresolved']==[str(tmp_path/'missing.so')]


def test_proc_maps_parser_ignores_nonfile_mappings():
    from nr_ai_qa.regression_v2.runtime_inventory import parse_proc_maps
    lines='1000-2000 r-xp 0 00:00 0 /usr/lib/libx.so\n2000-3000 rw-p 0 00:00 0 [heap]\n'
    assert parse_proc_maps(lines)==['/usr/lib/libx.so']


def test_cli_runtime_capture_is_explicit_and_writes_inside_output(tmp_path,monkeypatch):
    from nr_ai_qa import cli
    class FakeRunner:
        def __init__(self,evidence_root):self.root=evidence_root
        def __enter__(self):return self
        def __exit__(self,*args):return None
        def execute_case(self,case):
            from nr_ai_qa.qa.runner import Result
            return Result(case['case_id'],[], 'sdk','gpu','cuda',case,None,{}, {},'PASS',None,0.)
    monkeypatch.setattr(cli,'QaRunner',FakeRunner)
    monkeypatch.setattr(cli,'load_profiles',lambda:{'X':{'case_id':'X'}})
    monkeypatch.setattr(cli,'write_reports',lambda *args,**kwargs:None)
    out=tmp_path/'report'
    assert cli.main(['--case','X','--out',str(out),'--runtime-inventory'])==0
    assert (out/'runtime_loaded.json').is_file()


def test_device_mapping_is_recorded_as_device_not_a_missing_library():
    from nr_ai_qa.regression_v2.runtime_inventory import inventory_loaded_paths
    r=inventory_loaded_paths(['/dev/zero (deleted)'])
    assert r['status']=='LOADED_FILES_HASHED'
    assert r['devices'][0]['kind']=='CHAR_DEVICE'
    assert r['devices'][0]['observed_path']=='/dev/zero (deleted)'


def test_bind_loaded_paths_against_actual_pre_execution_inventories(tmp_path):
    from nr_ai_qa.regression_v2.runtime_inventory import bind_loaded
    import hashlib
    h=hashlib.sha256(b'a').hexdigest()
    source={'files':[{'relative_path':'src/app.py','sha256':h}]}
    (tmp_path/'qa').mkdir();(tmp_path/'venv').mkdir()
    (tmp_path/'qa'/'pkg.py').write_bytes(b'a');(tmp_path/'venv'/'pkg.py').write_bytes(b'a')
    qa=tree_snapshot(tmp_path/'qa');venv=tree_snapshot(tmp_path/'venv')
    loaded={'entries':[{'resolved_path':'/workspace/src/app.py','sha256':h},
                       {'resolved_path':'/qa-deps/pkg.py','sha256':h},
                       {'resolved_path':'/opt/nvidia/cuBB/pyaerial/.venv/lib/python3.12/site-packages/pkg.py','sha256':h},
                       {'resolved_path':'/opt/nvidia/cuBB/build/libmissing.so','sha256':h}],
            'unresolved':[]}
    result=bind_loaded(loaded,source,qa,venv)
    assert result['status']=='PROVENANCE_INCOMPLETE'
    assert result['counts']['HASH_BOUND_MOUNT']==3
    assert result['unbound'][0]['path'].endswith('libmissing.so')
    loaded['entries']=loaded['entries'][:3]
    assert bind_loaded(loaded,source,qa,venv)['status']=='LOADED_FILES_BOUND'


def test_native_trace_is_pid_bound_and_requires_loader_marker():
    from nr_ai_qa.regression_v2.runtime_inventory import parse_native_trace
    text=''' 7: calling init: /lib/a.so\n 8: calling init: /lib/other.so\n 7: transferring control: python\n 7: opening file=/opt/b.so [0]; direct_opencount=1\n'''
    r=parse_native_trace(text,7)
    assert r['status']=='TRACE_OBSERVED' and r['paths']==['/lib/a.so','/opt/b.so']
    assert parse_native_trace('7: calling init: /lib/a.so\n',7)['status']=='TRACE_INCOMPLETE'
