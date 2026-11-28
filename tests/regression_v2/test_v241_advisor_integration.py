import pytest
from nr_ai_qa.regression_v2.workflow_v241 import apply_advice


def test_ai_can_only_reorder_optional_legacy_cases():
    deterministic=['P01-GOLDEN','P02-CONSISTENCY','P05-NOISE-FAULT','P04-DMRS']
    proposal=['P01-GOLDEN','P02-CONSISTENCY','P04-DMRS','P05-NOISE-FAULT']
    result=apply_advice(deterministic,proposal,{'P01-GOLDEN','P02-CONSISTENCY'})
    assert result['actual_order']==proposal and result['effect']=='OPTIONAL_ORDER_CHANGED'
    with pytest.raises(ValueError):apply_advice(deterministic,['P02-CONSISTENCY','P04-DMRS'],{'P01-GOLDEN','P02-CONSISTENCY'})
    with pytest.raises(ValueError):apply_advice(deterministic,proposal+['NOT-REGISTERED'],{'P01-GOLDEN','P02-CONSISTENCY'})


def test_mock_advisor_proposes_optional_order_using_existing_client():
    from nr_ai_qa.ai.llm_client import LlmClient
    from nr_ai_qa.ai.regression_advisor import ask
    cfg={'timeout_seconds':5,'max_retries':0,'temperature':0,'max_completion_tokens':100,'max_total_tokens':1000}
    ctx={'task':'REGRESSION_SELECTION','change_id':'C','mandatory':['G1','G2'],
         'approved_cases':['G1','G2','A','B'],'budget':4}
    r=ask(LlmClient('mock',cfg,'v241'),ctx)
    assert r['accepted']==['G1','G2','B','A']
