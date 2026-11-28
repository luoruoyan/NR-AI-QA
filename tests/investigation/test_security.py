import copy
import hashlib
import json

import pytest
from nr_ai_qa.ai.test_generator import mock_response
from nr_ai_qa.investigation.ai_investigator import validate_response
from nr_ai_qa.investigation.experiments import catalog
from nr_ai_qa.investigation.reconcile import reconcile_orphan,sha
from nr_ai_qa.investigation.runner import canonical_hash
from nr_ai_qa.investigation import runner
from nr_ai_qa.qa.oracle import geometry


def test_ai_rejects_fabricated_evidence_and_hypothesis_and_commands():
    exp=catalog()['NOISE-NUMERIC']
    ctx={'task':'DIAGNOSTIC_INVESTIGATION','experiments':[exp], 'allowed_experiment_ids':['NOISE-NUMERIC'],
         'allowed_evidence_ids':['EV-1'], 'budget':{'gpu_seconds':600,'tb':128}}
    raw=mock_response('triage','pusch',ctx)
    accepted,rejected=validate_response(raw,ctx,catalog());assert len(accepted)==1 and not rejected
    tampered=copy.deepcopy(raw);tampered['recommendations'][0]['evidence_ids']=['FAKE']
    accepted,rejected=validate_response(tampered,ctx,catalog());assert not accepted and rejected[0]['reason']=='UNKNOWN_EVIDENCE'
    tampered=copy.deepcopy(raw);tampered['recommendations'][0]['hypothesis_ids']=['H-FAKE']
    accepted,rejected=validate_response(tampered,ctx,catalog());assert not accepted and rejected[0]['reason']=='UNKNOWN_HYPOTHESIS'
    tampered=copy.deepcopy(raw);tampered['recommendations'][0]['shell']='arbitrary'
    with pytest.raises(ValueError):validate_response(tampered,ctx,catalog())


def orphan_fixture(tmp_path):
    root=tmp_path/'run';folder=root/'rounds/round_01/BG-COMPONENT';folder.mkdir(parents=True)
    ident={'run_id':'fixture','sdk_commit':'4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c',
           'model_sha256':'abc','oracle_version':'nrqa-v23-oracles-v1'}
    exp=catalog()['BG-COMPONENT'];launch=ident|{'experiment':exp,'experiment_sha256':canonical_hash(exp),'probe_case':None}
    (folder/'input.json').write_text(json.dumps(launch));(folder/'oracle_source.txt').write_text('unit fixture, not GPU evidence')
    rows=[]
    for a in exp['parameters']['a_values']:
        for r in exp['parameters']['rate_values']:
            geo=geometry(a,r);rows.append({'A':a,'R':r,'native_bg_evidence':geo.bg,'expected_bg':geo.bg,
                'native_N':geo.n,'Zc':geo.z,'native_K':geo.k,'parity_row_zero_weight':0,'flipped_control_weight':1})
    env={'commit':ident['sdk_commit'],'GPU':'NVIDIA H20','compute_capability':'9.0','CUDA_version':'13.3',
         'image_digest':'sha256:fe79b31fe1703d6dbca78c72fa4463b0192804c97fb45f97d8ce740513affa24'}
    (folder/'result.json').write_text(json.dumps({'experiment_id':'BG-COMPONENT','experiment':exp,
        'environment':env,'gpu_executed':True,'records':rows}))
    completion=ident|{'experiment_id':'BG-COMPONENT','experiment_sha256':canonical_hash(exp),
       'result_sha256':sha(folder/'result.json'),'oracle_source_sha256':sha(folder/'oracle_source.txt'),'gpu_completed':True}
    (folder/'gpu_completion.json').write_text(json.dumps(completion))
    (folder/'container.log').write_text('unit fixture RESULT_SAVED')
    return root,folder,ident


def test_complete_orphan_reconciles_but_tampered_input_does_not(tmp_path):
    root,folder,ident=orphan_fixture(tmp_path)
    assert reconcile_orphan(root,folder,ident)['status']=='RECOVERED_VALIDATED'
    launch=json.loads((folder/'input.json').read_text());launch['experiment_sha256']='bad'
    (folder/'input.json').write_text(json.dumps(launch))
    assert reconcile_orphan(root,folder,ident)['status']=='NEEDS_MANUAL_REVIEW'


def test_recovered_orphan_is_not_counted_twice(tmp_path):
    root,folder,ident=orphan_fixture(tmp_path)
    first=reconcile_orphan(root,folder,ident)
    assert first['status']=='RECOVERED_VALIDATED'
    checkpoint=ident|{'result_sha256':first['result_sha256'],'counted_experiment_ids':['BG-COMPONENT']}
    (root/'orphan_recovery_checkpoint.json').write_text(json.dumps(checkpoint))
    assert reconcile_orphan(root,folder,ident)['status']=='ALREADY_COUNTED_NO_GPU_REEXECUTION'


@pytest.mark.parametrize('field', ['sdk_commit','model_sha256','oracle_version','run_id'])
def test_orphan_wrong_identity_or_missing_log_cannot_recover(tmp_path,field):
    root,folder,ident=orphan_fixture(tmp_path)
    changed=ident|{field:'wrong'}
    assert reconcile_orphan(root,folder,changed)['status']=='NEEDS_MANUAL_REVIEW'
    (folder/'container.log').unlink()
    assert reconcile_orphan(root,folder,ident)['status']=='NEEDS_MANUAL_REVIEW'


def test_completed_resume_revalidates_without_gpu_repeat(tmp_path, monkeypatch):
    root, folder, identity = orphan_fixture(tmp_path)
    state = identity | {'completed': ['BG-COMPONENT'], 'rounds': [],
                        'elapsed': 1.0, 'stop_reason': 'COMPLETED_WITH_LIMITATIONS'}
    (root/'investigation_checkpoint.json').write_text(json.dumps(state))
    monkeypatch.setattr(runner, 'load_run', lambda run_id: (root, identity))
    monkeypatch.setattr(runner, 'run_gpu', lambda *a, **kw: pytest.fail('completed GPU work was repeated'))
    assert runner.resume('fixture') == 0
    verification = json.loads((root/'resume_verification.json').read_text())
    assert verification['status'] == 'REVALIDATED_NO_REPEAT'
    assert verification['executed_after_resume'] == []


def test_resume_rejects_mismatched_checkpoint(tmp_path, monkeypatch):
    root, _, identity = orphan_fixture(tmp_path)
    state = identity | {'sdk_commit': 'wrong', 'completed': [], 'rounds': [],
                        'elapsed': 0, 'stop_reason': 'RUNNING'}
    (root/'investigation_checkpoint.json').write_text(json.dumps(state))
    monkeypatch.setattr(runner, 'load_run', lambda run_id: (root, identity))
    with pytest.raises(ValueError, match='identity mismatch'):
        runner.resume('fixture')
