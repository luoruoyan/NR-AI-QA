"""Offline public snapshot checks; no server reports, GPU or API credentials."""
import json
import copy
from pathlib import Path
import pytest
from nr_ai_qa.dashboard.release_snapshot import load,validate


def test_release_snapshot_is_integrity_checked_and_has_honest_states():
    data=load()
    assert data['historical_v242']['conclusion']=='PARTIAL'
    assert data['coverage']['categories']['PAIRWISE']['target_count']==60
    assert data['coverage']['obligation_states']['TDL-PENDING']=='PENDING_SPEC_REVIEW'
    assert data['fresh_baseline']['current_evaluator'] in {'COMPARABLE_EXACT','COMPARABLE_WITH_REQUALIFICATION','DATA_MISSING'}
    assert any(r.get('original_status')=='INCONCLUSIVE' for r in data['cases'])
    assert all(r.get('status') in {'PASS','WARN','FAIL','BLOCKED','KNOWN_COMPONENT_DISCREPANCY'} for r in data['cases'])


def test_corruption_is_not_qualified(tmp_path):
    (tmp_path/'snapshot.json').write_text('{}');(tmp_path/'snapshot.sha256').write_text('0'*64)
    with pytest.raises(ValueError):load(tmp_path)
    with pytest.raises(ValueError):validate({'schema_version':1})
    source=load();bad=copy.deepcopy(source);bad['cases'][0]['status']='UNRECOGNIZED'
    with pytest.raises(ValueError):validate(bad)
    bad=copy.deepcopy(source);bad['coverage']['categories']['PAIRWISE']['verified_pass_count']=61
    with pytest.raises(ValueError):validate(bad)
