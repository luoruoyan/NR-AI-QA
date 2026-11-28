import pytest
from nr_ai_qa.regression_v2.adaptive import expansion


def test_expansion_requires_new_observed_risk_and_budget():
    assert expansion({'classification':'NO_CHANGE'},1)['status']=='NO_NEW_RISK'
    blocked=expansion({'classification':'NEW_NUMERICAL_DEVIATION','source':'SYNTHETIC_SCENARIO'},0)
    assert blocked['status']=='NOT_RUN_BUDGET'
    selected=expansion({'classification':'NEW_NUMERICAL_DEVIATION','source':'SYNTHETIC_SCENARIO'},1)
    assert selected['status']=='READY' and selected['case_ids']==['P04-SISO']
    with pytest.raises(ValueError): expansion({'classification':'NEW_NUMERICAL_DEVIATION','source':'SDK_BUG_CONFIRMED'},1)
