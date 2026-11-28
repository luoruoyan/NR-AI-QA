"""The user-approved core policy still requires actual main-library bindings."""
import copy
import hashlib
import json
import pytest
from nr_ai_qa.regression_v2.core_provenance import qualify_core, POLICY, POLICY_SHA256


def fixture():
    from nr_ai_qa.qa.coverage_registry import IMAGE_DIGEST
    from nr_ai_qa.qa.runner import PINNED_COMMIT
    h='a'*64
    sdk=['build-pyaerial-x86/cuPHY/src/cuphy/libcuphy.so',
         'build-pyaerial-x86/cuPHY/src/cuphy/libcuphy_ldpc.so',
         'pyaerial/src/aerial/pycuphy/_pycuphy.cpython-312.so']
    source={'files':[{'relative_path':'sdk/aerial-cuda-accelerated-ran/'+p,'sha256':h} for p in sdk]}
    paths=['/opt/nvidia/cuBB/'+p for p in sdk]+['/usr/lib/libcuda.so.610','/usr/lib/libcudart.so.13.3']
    rows=[{'path':p,'resolved_path':p,'sha256':h} for p in paths]
    loaded={'entries':rows,'entries_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'python_version':'3.12.3','python_executable':'/opt/nvidia/cuBB/pyaerial/.venv/bin/python'}
    image={'entries':rows[-2:]}
    env={'commit':PINNED_COMMIT,'image_digest':IMAGE_DIGEST,'GPU':'NVIDIA H20','compute_capability':'9.0',
         'CUDA_version':'13.3','pyaerial':'2026.2+build.1','cupy_runtime':13020,'driver_api':13030}
    return source,loaded,image,env


def test_core_policy_qualifies_main_libraries_without_full_dependency_tree():
    source,loaded,image,env=fixture()
    out=qualify_core(source,source,[loaded,loaded],image,image,[env,env])
    assert out['status']=='CORE_RUNTIME_QUALIFIED'
    assert len(out['main_library_bindings'])==10
    assert out['policy_id']==POLICY['policy_id'] and out['policy_sha256']==POLICY_SHA256


def test_baseline_comparison_never_silently_mixes_evidence_policies():
    from nr_ai_qa.regression_v2.comparison import qualify_comparison
    a={'qualified':True,'source_sha256':'s','input_sha256':'i','environment_sha256':'e',
       'provenance_policy':'core-runtime','evidence_policy_sha256':POLICY_SHA256}
    assert qualify_comparison(a,a)=='COMPARABLE_EXACT'
    assert qualify_comparison(a,a|{'provenance_policy':'strict'})=='EVIDENCE_POLICY_DIFFERENCE_REVIEW'


def test_core_capture_does_not_scan_full_virtualenv(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2 import baseline
    (tmp_path/'oracle.py').write_text('check = True\n')
    monkeypatch.setattr(baseline,'ROOT',tmp_path)
    monkeypatch.setattr(baseline,'dependencies',lambda:{'oracle.py':'oracle'})
    def forbidden(*args):raise AssertionError('Core policy must not scan full dependency trees')
    monkeypatch.setattr(baseline,'tree_snapshot',forbidden)
    source,qa,venv=baseline.capture_source(tmp_path/'runtime','before','core-runtime')
    assert qa is None and venv is None
    assert source['files'][0]['relative_path']=='oracle.py'


@pytest.mark.parametrize('fault',['missing_library','sdk','image','gpu','source','hash','cuda','python'])
def test_core_policy_rejects_missing_or_inconsistent_main_execution_binding(fault):
    source,loaded,image,env=fixture();after=copy.deepcopy(source)
    if fault=='missing_library':loaded['entries']=loaded['entries'][1:]
    elif fault=='sdk':env['commit']='0'*40
    elif fault=='image':env['image_digest']='sha256:'+'0'*64
    elif fault=='gpu':env['GPU']='other'
    elif fault=='source':after['files'][0]['sha256']='b'*64
    elif fault=='hash':image['entries'][0]['sha256']='b'*64
    elif fault=='cuda':env['CUDA_version']=None
    elif fault=='python':loaded['python_version']=None
    assert qualify_core(source,after,[loaded],image,image,[env])['status']=='CORE_RUNTIME_INVALID'
