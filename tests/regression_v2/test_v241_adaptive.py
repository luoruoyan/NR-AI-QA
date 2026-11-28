from nr_ai_qa.regression_v2.adaptive_v241 import consider, handoff


def test_qualified_real_failure_and_expected_detection():
    incident={'status':'NEW_FUNCTIONAL_FAILURE','evidence_qualified':True,'source':'REAL_GPU','module':'equalization','evidence_ids':['E1'],'oracle':'PAYLOAD_CRC'}
    assert consider(incident,{'equalization':['llr','payload']},set(),2)['status']=='EVIDENCE_INVALID'
    synthetic=incident|{'source':'SYNTHETIC_SCENARIO'}
    assert consider(synthetic,{'equalization':['llr','payload']},set(),2)['status']=='EXPANSION_REQUIRED'
    assert consider(incident|{'evidence_qualified':False},{},set(),2)['status']=='EVIDENCE_INVALID'
    assert consider(incident|{'status':'EXPECTED_CONTROLLED_DETECTION'},{},set(),2)['status']=='NO_EXPANSION'
    assert consider(synthetic,{'equalization':['llr']},set(),0)['status']=='NOT_RUN_BUDGET'
    assert handoff(incident,'C1')['evidence_ids']==['E1']


def test_actual_recorded_pair_is_requalified_before_planning():
    from nr_ai_qa.regression_v2.adaptive_v241 import investigate_recorded_pair
    from nr_ai_qa.qa.runner import ROOT
    old=ROOT/'reports/investigation/v23-20261127/rounds/round_02/NOISE-STAT'
    new=ROOT/'reports/investigation/v241-paired-retry-20261128/rounds/round_01/NOISE-STAT'
    out=investigate_recorded_pair(old,new,remaining_cases=1)
    assert out['observation']['source']=='REAL_GPU'
    assert out['observation']['classification']=='STATISTICAL_UNCERTAINTY'
    assert out['decision']['status']=='EXPANSION_REQUIRED'
    assert not out['observation']['confirmed_product_defect']
