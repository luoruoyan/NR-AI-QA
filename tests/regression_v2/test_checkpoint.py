import json
import pytest
from nr_ai_qa.regression_v2.execution import verify_checkpoint
from nr_ai_qa.investigation.reconcile import sha


def test_checkpoint_checks_every_binding(tmp_path):
    for name in ('execution_plan.json','change_manifest.json','gpu_execution_results.json'):
        (tmp_path/name).write_text('{}')
    state={'run_id':'r','files':{name:sha(tmp_path/name) for name in ('execution_plan.json','change_manifest.json','gpu_execution_results.json')}}
    (tmp_path/'checkpoint.json').write_text(json.dumps(state))
    assert verify_checkpoint(tmp_path,'r')['status']=='HOST_HASHES_VALID_GPU_REQUALIFICATION_REQUIRED'
    (tmp_path/'execution_plan.json').write_text('{"tampered":true}')
    with pytest.raises(ValueError):verify_checkpoint(tmp_path,'r')
    with pytest.raises(ValueError):verify_checkpoint(tmp_path,'other')
