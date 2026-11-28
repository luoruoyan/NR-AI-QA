import json
import pytest
from nr_ai_qa.regression_v2.exit_journal import write_exit_journal,verify_exit_journal


def test_exit_journal_binds_process_and_detects_tampered_log(tmp_path):
    (tmp_path/'container.log').write_text('fixture only')
    (tmp_path/'evidence').mkdir();(tmp_path/'evidence/X.json').write_text('{}');(tmp_path/'evidence/X.npz').write_bytes(b'fixture')
    (tmp_path/'runtime_loaded.json').write_text('{}')
    (tmp_path/'runtime_trace.json').write_text('{}')
    (tmp_path/'results.json').write_text(json.dumps([{'case_id':'X','evidence_path':'evidence/X.json','actual_result':{'array_evidence':'evidence/X.npz'}}]))
    ctx={'run_id':'fixture','change_sha256':'a'*64,'plan_sha256':'b'*64,'oracle_sha256':'c'*64,
         'model_sha256':'d'*64,'probe_sha256':'e'*64,'image_preflight_sha256':'1'*64,'sdk_commit':'f'*40}
    info={'returncode':0,'argv':['fixed','fixture']}
    cases={'X':{'case_id':'X'}}
    path=write_exit_journal(tmp_path,ctx,info,cases)
    assert verify_exit_journal(tmp_path,ctx,cases,['fixed','fixture'])['status']=='EXIT_JOURNAL_VALID'
    with pytest.raises(FileExistsError):write_exit_journal(tmp_path,ctx,info,cases)
    (tmp_path/'container.log').write_text('tampered')
    assert verify_exit_journal(tmp_path,ctx,cases,['fixed','fixture'])['status']=='NEEDS_MANUAL_REVIEW'


def test_missing_or_wrong_context_cannot_be_recovered(tmp_path):
    ctx={'run_id':'fixture','change_sha256':'a'*64,'plan_sha256':'b'*64,'oracle_sha256':'c'*64,
         'model_sha256':'d'*64,'probe_sha256':'e'*64,'image_preflight_sha256':'1'*64,'sdk_commit':'f'*40}
    assert verify_exit_journal(tmp_path,ctx,{'X':{'case_id':'X'}},['fixed','fixture'])['status']=='NEEDS_MANUAL_REVIEW'


def test_exit_journal_detects_raw_evidence_or_runtime_tamper(tmp_path):
    (tmp_path/'container.log').write_text('fixture only');(tmp_path/'evidence').mkdir()
    (tmp_path/'evidence/X.json').write_text('{}');(tmp_path/'evidence/X.npz').write_bytes(b'fixture')
    (tmp_path/'runtime_loaded.json').write_text('{}')
    (tmp_path/'runtime_trace.json').write_text('{}')
    (tmp_path/'results.json').write_text(json.dumps([{'case_id':'X','evidence_path':'evidence/X.json','actual_result':{'array_evidence':'evidence/X.npz'}}]))
    ctx={'run_id':'fixture','change_sha256':'a'*64,'plan_sha256':'b'*64,'oracle_sha256':'c'*64,
         'model_sha256':'d'*64,'probe_sha256':'e'*64,'image_preflight_sha256':'1'*64,'sdk_commit':'f'*40}
    cases={'X':{'case_id':'X'}};argv=['fixed','fixture']
    write_exit_journal(tmp_path,ctx,{'returncode':0,'argv':argv},cases)
    (tmp_path/'evidence/X.npz').write_bytes(b'tampered')
    assert verify_exit_journal(tmp_path,ctx,cases,argv)['status']=='NEEDS_MANUAL_REVIEW'
