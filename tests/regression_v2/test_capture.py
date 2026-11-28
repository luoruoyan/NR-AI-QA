import json
import numpy as np
from types import SimpleNamespace
from nr_ai_qa.qa.reporting import save_evidence


def test_optional_raw_capture_does_not_change_default(tmp_path,monkeypatch):
    from nr_ai_qa.qa.runner import Result
    r=Result('CASE',[], 'sdk','gpu','cuda',{},1,{}, {},'PASS',None,0.)
    save_evidence(tmp_path,r,{'payload':np.array([1],dtype=np.uint8)})
    assert 'array_evidence' not in r.actual_result
    monkeypatch.setenv('NRQA_CAPTURE_PASS_ARRAYS','1')
    save_evidence(tmp_path,r,{'payload':np.array([1],dtype=np.uint8)})
    assert (tmp_path/r.actual_result['array_evidence']).is_file()
