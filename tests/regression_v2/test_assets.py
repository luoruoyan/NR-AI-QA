from nr_ai_qa.regression_v2.policy import derive_assets


def test_bg_observations_become_separate_unapproved_assets():
    assets=derive_assets()
    bg=[x for x in assets if x['origin_anomaly_id']=='BG-R067']
    assert {x['regression_id'] for x in bg}=={'BG-R067-BOUNDARY','BG-R067-DECODER'}
    assert all(x['review_status']=='PENDING_REVIEW' for x in bg)
    assert {x['test_objective'] for x in bg}=={'known_component_discrepancy','single_unscheduled_decoder_recovery'}
