import subprocess
import pytest
from nr_ai_qa.regression_v2.change_source import git_diff


def test_git_diff_records_real_versioned_bytes(tmp_path):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    def git(*args):return subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True,text=True).stdout.strip()
    git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    (tmp_path/'file.py').write_text('before\n');git('add','file.py');git('commit','-qm','one');before=git('rev-parse','HEAD')
    (tmp_path/'file.py').write_text('after\n');git('commit','-qam','two');after=git('rev-parse','HEAD')
    result=git_diff(tmp_path,before,after)
    assert result['source']=='GIT_DIFF' and result['changed_files'][0]['path']=='file.py'
    assert result['changed_files'][0]['before_sha256']!=result['changed_files'][0]['after_sha256']
    with pytest.raises(ValueError):git_diff(tmp_path,'not-a-hash',after)


def test_no_git_root_fails_closed(tmp_path):
    with pytest.raises(ValueError):git_diff(tmp_path,'a'*40,'b'*40)


def test_git_diff_includes_actual_symbols_and_diff_hash(tmp_path):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    def git(*args):return subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True,text=True).stdout.strip()
    git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    (tmp_path/'file.py').write_text('def decode():\n    return 1\n');git('add','file.py');git('commit','-qm','one');a=git('rev-parse','HEAD')
    (tmp_path/'file.py').write_text('def decode():\n    return 2\n');git('commit','-qam','two');b=git('rev-parse','HEAD')
    result=git_diff(tmp_path,a,b)
    assert len(result['diff_sha256'])==64 and 'decode' in result['changed_symbols']['file.py']
