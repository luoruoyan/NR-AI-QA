import pytest
from nr_ai_qa.regression_v2.execution import check_bindings


def test_binding_detects_id_and_hash_mismatches():
    x={'candidate_id':'c','case_id':'p','input_sha256':'a','probe_case_id':'p','probe_input_sha256':'a','checkpoint_case_id':'p'}
    assert check_bindings(x)
    for key in ('case_id','input_sha256','probe_case_id','probe_input_sha256','checkpoint_case_id'):
        with pytest.raises(ValueError):check_bindings(x | {key:'wrong'})
    with pytest.raises(ValueError):check_bindings(x | {'candidate_id':''})


def test_registered_binding_rejects_unknown_duplicate_and_checkpoint_mix():
    from nr_ai_qa.regression_v2.execution import validate_binding_set
    h='a'*64
    item={'candidate_id':'C1','case_id':'P1','input_sha256':h,'probe_case_id':'P1','probe_input_sha256':h,'checkpoint_case_id':'P1'}
    assert validate_binding_set([item], {'C1':('P1',h)})
    with pytest.raises(ValueError):validate_binding_set([item | {'candidate_id':'UNKNOWN'}], {'C1':('P1',h)})
    with pytest.raises(ValueError):validate_binding_set([item,item], {'C1':('P1',h)})
    with pytest.raises(ValueError):validate_binding_set([item | {'checkpoint_case_id':'OTHER'}], {'C1':('P1',h)})
