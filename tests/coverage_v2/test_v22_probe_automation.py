import json
import pytest
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.coverage_v2.partitions import build_case
from nr_ai_qa.coverage_v2.probe_pipeline import COMMIT, sha, verify_probe


def fixture_probe(folder):
    case=build_case(case_id='V22-TEST',mcs=4,num_prbs=32).model_dump(mode='json')
    raw={'case_id':case['case_id'],'input_sha256':canonical_sha256(case),'sdk_qm':2,
         'sdk_rate_numerator':308,'sdk_tbs':case['tb_size']}
    result=raw | {'probe_case_id':case['case_id'],'model_sha256':'abc','sdk_commit':COMMIT}
    for name,obj in [('probe_inputs.json',[case]),('sdk_probe_raw.json',[raw]),('sdk_probe_results.json',[result])]:
        (folder/name).write_text(json.dumps(obj))
    (folder/'sdk_probe_container.log').write_text('fixture; not GPU evidence')
    manifest={'model_sha256':'abc','sdk_commit':COMMIT,'exit_code':0,
              'input_sha256':sha(folder/'probe_inputs.json'),'raw_output_sha256':sha(folder/'sdk_probe_raw.json'),
              'result_sha256':sha(folder/'sdk_probe_results.json'),'container_log_sha256':sha(folder/'sdk_probe_container.log')}
    (folder/'sdk_probe_manifest.json').write_text(json.dumps(manifest))
    return case,manifest


def test_probe_requires_case_model_and_commit_binding(tmp_path):
    case,manifest=fixture_probe(tmp_path)
    assert verify_probe(tmp_path,'abc',[case])[case['case_id']]['sdk_tbs']==case['tb_size']
    with pytest.raises(ValueError,match='provenance'):
        verify_probe(tmp_path,'different',[case])
    with pytest.raises(ValueError,match='case binding'):
        verify_probe(tmp_path,'abc',[case | {'seed':case['seed']+1}])
    manifest['sdk_commit']='wrong'
    (tmp_path/'sdk_probe_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='provenance'):
        verify_probe(tmp_path,'abc',[case])


def test_probe_tampering_or_missing_record_rejected(tmp_path):
    case,_=fixture_probe(tmp_path)
    (tmp_path/'sdk_probe_raw.json').write_text('[]')
    with pytest.raises(ValueError,match='hash'):
        verify_probe(tmp_path,'abc',[case])
