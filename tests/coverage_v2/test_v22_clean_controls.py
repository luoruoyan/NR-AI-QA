import pytest
from nr_ai_qa.coverage_v2.clean_controls import summarize
from nr_ai_qa.coverage_v2.detection_matrix import dmrs_difference_detector, noise_llr_difference_detector


def sample(detector, seed, detected=False):
    return {'detector':detector,'seed':seed,'valid':True,'fault_injected':False,
            'same_configuration':True,'iq_hash_a':str(seed),'iq_hash_b':str(seed),
            'config_hash_a':'same','config_hash_b':'same','clean_receives':2,
            'detector_executed':True,'detected':detected}


def test_clean_false_alarm_count_has_actual_denominator_and_interval():
    rows=[sample('DMRS',i,i==1) for i in range(8)] + [sample('NOISE_LLR',i+10) for i in range(8)]
    r=summarize(rows)
    assert (r['DMRS']['false_positive_pairs'],r['DMRS']['valid_clean_pairs'])==(1,8)
    assert r['DMRS']['empirical_false_alarm_rate']==.125
    assert r['NOISE_LLR']['false_positive_pairs']==0
    assert r['NOISE_LLR']['wilson_95'][1] > 0
    assert r['NOISE_LLR']['performance_claim'] is None


def test_missing_clean_path_or_detector_is_not_counted():
    r=summarize([sample('DMRS',1)|{'clean_receives':1},
                 sample('DMRS',2)|{'detector_executed':False}])
    assert r['DMRS']['valid_clean_pairs']==0
    assert r['DMRS']['empirical_false_alarm_rate'] is None


def test_reused_iq_cannot_fake_independent_samples():
    with pytest.raises(ValueError,match='Duplicate'):
        summarize([sample('DMRS',1),sample('DMRS',1)])


def test_real_detector_predicates_do_not_read_fault_id():
    assert not dmrs_difference_detector(None,False)
    assert dmrs_difference_detector({'flat_index':1},False)
    baseline={'comparable':True,'fraction_changed':0.0}
    assert not noise_llr_difference_detector({'comparable':True,'fraction_changed':.001},baseline)
    assert noise_llr_difference_detector({'comparable':True,'fraction_changed':.3},baseline)
