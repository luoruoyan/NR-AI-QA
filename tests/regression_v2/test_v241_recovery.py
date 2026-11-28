import hashlib,json
import pytest
from nr_ai_qa.regression_v2.recovery import reconcile


def test_orphan_reconciles_all_hashes_once_and_rejects_tampering(tmp_path):
    (tmp_path/'input.json').write_text('{"case":"fixture"}')
    (tmp_path/'result.json').write_text('{"status":"fixture"}')
    sha=lambda n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest()
    ident={'run_id':'run','change_sha256':'c','plan_sha256':'p','sdk_commit':'s','oracle_sha256':'o','case_id':'A','input_sha256':'i','probe_sha256':'b'}
    journal=ident|{'files':{'input.json':sha('input.json'),'result.json':sha('result.json')}}
    (tmp_path/'journal.json').write_text(json.dumps(journal))
    validator=lambda folder,j:True
    assert reconcile(tmp_path,ident,validator)['status']=='RECOVERED_VALIDATED'
    assert reconcile(tmp_path,ident,validator)['status']=='ALREADY_COUNTED_NO_REEXECUTION'
    (tmp_path/'result.json').write_text('{"status":"tampered"}')
    assert reconcile(tmp_path,ident,validator)['status']=='NEEDS_MANUAL_REVIEW'
    assert reconcile(tmp_path,ident|{'change_sha256':'wrong'},validator)['status']=='NEEDS_MANUAL_REVIEW'
    assert reconcile(tmp_path,ident|{'input_sha256':'wrong'},validator)['status']=='NEEDS_MANUAL_REVIEW'
    assert reconcile(tmp_path,ident|{'oracle_sha256':'wrong'},validator)['status']=='NEEDS_MANUAL_REVIEW'
