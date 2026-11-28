import hashlib
import pytest
from nr_ai_qa.regression_v2.impact import impact_from_manifest, impact_from_git


@pytest.mark.parametrize('scenario,path,needle',[
 ('noise','src/nr_ai_qa/adapters/pusch_adapter.py','llr'),
 ('bg','src/nr_ai_qa/adapters/ldpc_adapter.py','wrapper_slice'),
 ('harness','src/nr_ai_qa/regression_v2/execution.py','sdk_probe')])
def test_verified_manifest_is_mapped_only_after_hash_verification(tmp_path,scenario,path,needle):
    target=tmp_path/path;target.parent.mkdir(parents=True);target.write_text('after')
    old=tmp_path/'snapshots'/scenario;old.parent.mkdir(exist_ok=True);old.write_text('before')
    h=lambda x:hashlib.sha256(x).hexdigest()
    manifest={'source_type':'VERIFIED_MANIFEST','version_bindings':{'before':'fixture','after':'fixture'},
      'files':[{'path':path,'before_snapshot':str(old.relative_to(tmp_path)),
                'before_sha256':h(b'before'),'after_sha256':h(b'after')}], 'scenario':scenario}
    out=impact_from_manifest(manifest,tmp_path)
    assert out['status']=='IMPACT_ANALYZED' and needle in out['affected_modules']
    assert out['source_qualification']=='SNAPSHOT_VERIFIED'
    target.write_text('tampered')
    with pytest.raises(ValueError):impact_from_manifest(manifest,tmp_path)


def test_unknown_path_does_not_turn_into_pass(tmp_path):
    target=tmp_path/'unknown.py';target.write_text('new');old=tmp_path/'old';old.write_text('old')
    h=lambda x:hashlib.sha256(x).hexdigest()
    m={'source_type':'VERIFIED_MANIFEST','version_bindings':{'before':'a','after':'b'},'scenario':'noise',
       'files':[{'path':'unknown.py','before_snapshot':'old','before_sha256':h(b'old'),'after_sha256':h(b'new')}]}
    assert impact_from_manifest(m,tmp_path)['status']=='IMPACT_REVIEW_REQUIRED'


def test_change_source_normalization_accepts_verified_snapshot_and_blocks_unmapped(tmp_path):
    from nr_ai_qa.regression_v2.change_integration import normalize_manifest
    target=tmp_path/'src/nr_ai_qa/adapters/pusch_adapter.py';target.parent.mkdir(parents=True);target.write_text('after')
    old=tmp_path/'old.py';old.write_text('before')
    h=lambda x:hashlib.sha256(x).hexdigest()
    m={'change_id':'X','source_type':'VERIFIED_MANIFEST','scenario':'noise','change_categories':['PHY_COMPONENT_CHANGE'],
       'version_bindings':{'before':'fixture','after':'fixture'},
       'files':[{'path':str(target.relative_to(tmp_path)),'before_snapshot':'old.py','before_sha256':h(b'before'),'after_sha256':h(b'after')}]}
    change,impact=normalize_manifest(m,tmp_path)
    assert change['source']=='VERIFIED_MANIFEST' and impact['status']=='IMPACT_ANALYZED'
    assert change['source_qualification']=='SNAPSHOT_VERIFIED'
    assert change['change_categories']==['PHY_COMPONENT_CHANGE']


def test_workflow_resolver_rejects_untrusted_changes_without_execution(tmp_path):
    from nr_ai_qa.regression_v2.change_integration import normalize_manifest
    with pytest.raises(ValueError):normalize_manifest({'change_id':'X','source_type':'VERIFIED_MANIFEST','scenario':'noise','files':[],'version_bindings':{}},tmp_path)


@pytest.mark.parametrize('scenario,path,needle',[
 ('noise','src/nr_ai_qa/adapters/pusch_adapter.py','llr'),
 ('bg','src/nr_ai_qa/adapters/ldpc_adapter.py','wrapper_slice'),
 ('harness','src/nr_ai_qa/regression_v2/execution.py','sdk_probe')])
def test_real_git_fixture_diff_maps_to_expected_impact(tmp_path,scenario,path,needle):
    import subprocess
    from nr_ai_qa.regression_v2.change_integration import normalize_git
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    def git(*args):return subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True,text=True).stdout.strip()
    git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    target=tmp_path/path;target.parent.mkdir(parents=True);target.write_text('def f():\n return 1\n')
    git('add',path);git('commit','-qm','before');a=git('rev-parse','HEAD')
    target.write_text('def f():\n return 2\n');git('commit','-qam','after');b=git('rev-parse','HEAD')
    change,impact=normalize_git(tmp_path,a,b,scenario,execution_root=tmp_path)
    assert change['source']=='GIT_DIFF' and needle in impact['affected_modules']
    assert 'f' in change['source_details']['changed_symbols'][path]
