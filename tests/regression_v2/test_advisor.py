import pytest
from nr_ai_qa.ai.regression_advisor import validate_advice


def test_advisor_is_untrusted_and_must_keep_mandatory():
    ctx={'change_id':'C','mandatory':['GOLD'],'approved_cases':['GOLD','CONSISTENCY'],'budget':2}
    valid={'change_id':'C','recommended_case_ids':['GOLD','CONSISTENCY'],'rationale':[],'additional_risks':[]}
    assert validate_advice(valid,ctx)==['GOLD','CONSISTENCY']
    with pytest.raises(ValueError):validate_advice(valid | {'recommended_case_ids':['FAKE']},ctx)
    with pytest.raises(ValueError):validate_advice(valid | {'recommended_case_ids':['CONSISTENCY']},ctx)
    with pytest.raises(ValueError):validate_advice(valid | {'shell':'echo nope'},ctx)
    with pytest.raises(ValueError):validate_advice(valid | {'change_id':'other'},ctx)


def test_replay_uses_recorded_response_without_network(tmp_path, monkeypatch):
    import json
    from nr_ai_qa.ai.llm_client import LlmClient
    from nr_ai_qa.ai.regression_advisor import ask
    fixture={'format_version':1,'prompt_version':'v24','source':'offline_fixture','responses':[{'purpose':'triage','suite':'pusch','response':{'change_id':'C','recommended_case_ids':['GOLD'],'rationale':[],'additional_risks':[]}}]}
    path=tmp_path/'replay.json';path.write_text(json.dumps(fixture))
    cfg={'timeout_seconds':5,'max_retries':0,'temperature':0,'max_completion_tokens':100,'max_total_tokens':1000}
    client=LlmClient('replay',cfg,'v24',replay=path)
    monkeypatch.setattr(client,'_live',lambda *a:pytest.fail('replay contacted network'))
    ctx={'change_id':'C','mandatory':['GOLD'],'approved_cases':['GOLD'],'budget':1}
    result=ask(client,ctx)
    assert result['accepted']==['GOLD'] and result['mode']=='replay'
