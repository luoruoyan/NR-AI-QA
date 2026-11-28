import json
import pytest
from nr_ai_qa.regression_v2 import policy


def test_child_review_is_independent_and_evidence_bound(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    children=policy.derive_assets()
    boundary=next(x for x in children if x['regression_id']=='BG-R067-BOUNDARY')
    decoder=next(x for x in children if x['regression_id']=='BG-R067-DECODER')
    assert boundary['evidence_digest']!=decoder['evidence_digest']
    decision=policy.review(boundary,'reviewer','APPROVED','fixture review',boundary['regression_revision'])
    assert decision['evidence_digest']==boundary['evidence_digest']
    folder=tmp_path/'reports/regression_v2/reviews';folder.mkdir(parents=True)
    (folder/f"BG-R067-BOUNDARY-r{boundary['regression_revision']}.json").write_text(json.dumps(decision))
    after={x['regression_id']:x for x in policy.derive_assets()}
    assert after['BG-R067-BOUNDARY']['review_status']=='APPROVED'
    assert after['BG-R067-DECODER']['review_status']=='PENDING_REVIEW'
    decision['evidence_digest']='tampered'
    (folder/f"BG-R067-BOUNDARY-r{boundary['regression_revision']}.json").write_text(json.dumps(decision))
    with pytest.raises(ValueError):policy.derive_assets()


def test_review_history_persists_explicit_fixture_and_rejects_duplicates(tmp_path,monkeypatch):
    from nr_ai_qa.regression_v2.review_store import record_review
    monkeypatch.setattr(policy,'ROOT',tmp_path)
    candidate=next(x for x in policy.derive_assets() if x['regression_id']=='BG-R067-BOUNDARY')
    decision=policy.review(candidate,'fixture-reviewer','APPROVED','isolated test',candidate['regression_revision'])
    folder=tmp_path/'reviews'
    record_review(folder,decision,candidate)
    history=json.loads((folder/'review_history.json').read_text())
    assert history==[decision]
    assert (folder/f"BG-R067-BOUNDARY-r{candidate['regression_revision']}.json").is_file()
    with pytest.raises(ValueError):record_review(folder,decision,candidate)
