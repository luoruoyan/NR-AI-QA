from nr_ai_qa.dashboard.public_filters import enrich_cases, filter_cases


def test_case_filters_preserve_run_scenario_and_execution_source():
    data={'runs':[{'run_id':'v242-noise-a','scenario':'noise','ai_mode':'replay'},
                  {'run_id':'v242-harness-b','scenario':'harness','ai_mode':'mock'}],
          'cases':[{'source_run_id':'v242-noise-a','case_id':'X','status':'PASS','source':'REAL_GPU'},
                   {'source_run_id':'v242-harness-b','case_id':'X','status':'WARN','source':'HOST_TEST'}]}
    rows=enrich_cases(data)
    assert filter_cases(rows,stage='V2.4.2',run_id='v242-noise-a',scenario='noise',status='PASS',model_source='REPLAY',execution_source='REAL_GPU') == [rows[0]]
    assert rows[0]['evidence_id'] == 'DATA_NOT_AVAILABLE'
    assert filter_cases(rows,scenario='harness',execution_source='REAL_GPU') == []


def test_unknown_case_provenance_is_not_invented():
    row=enrich_cases({'runs':[],'cases':[{'source_run_id':'unknown','case_id':'x','status':'INCONCLUSIVE'}]})[0]
    assert row['stage'] == row['scenario'] == row['model_source'] == row['execution_source'] == 'DATA_NOT_AVAILABLE'


def test_v2_public_snapshot_requires_explicit_replay_provenance():
    import copy
    import pytest
    from nr_ai_qa.dashboard.release_snapshot import load, validate
    snapshot=copy.deepcopy(load())
    snapshot['schema_version']=2
    snapshot['distribution']={'execution_source':'REPLAY','policy':'NRQA-PUBLIC-RELEASE-V1'}
    assert validate(snapshot)['distribution']['execution_source']=='REPLAY'
    snapshot['distribution']['execution_source']='REAL_GPU'
    with pytest.raises(ValueError):
        validate(snapshot)
