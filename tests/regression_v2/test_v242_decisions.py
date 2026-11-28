import pytest
from nr_ai_qa.regression_v2.comparison import quality_verdicts
from nr_ai_qa.regression_v2.policy import gate


@pytest.mark.parametrize('status,expected',[
 ('VERIFIED_FAIL','FAIL'),('FAIL','FAIL'),('NEW_FUNCTIONAL_FAILURE','FAIL'),
 ('TIMEOUT','BLOCKED'),('NOT_RUN','BLOCKED'),('EVIDENCE_INVALID','BLOCKED'),
 ('ENVIRONMENT_ERROR','BLOCKED'),('GARBAGE','BLOCKED'),('EXPECTED_DETECTION','BLOCKED'),
 ('VERIFIED_PASS','PASS'),('INCONCLUSIVE','WARN'),('NEW_NUMERICAL_DEVIATION','WARN')])
def test_both_gates_are_closed_for_unknown_or_failed_states(status,expected):
    assert gate([status])==expected
    result=quality_verdicts([status],'COMPARABLE_EXACT','SYNTHETIC_CHANGE_SCENARIO',['UNCHANGED_PASS'])
    assert result['current']==expected
    if expected in {'FAIL','BLOCKED'}:
        assert result['change_qualification']!='SCENARIO_VALIDATED'
        assert result['differential']!='COMPARABLE_PASS'
