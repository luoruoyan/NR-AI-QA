"""Immutable revision-bound reviews; index recovery never overwrites source records."""
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime


def validate_review(decision,candidate=None):
    cid=decision.get('regression_id');revision=decision.get('candidate_revision')
    if (not isinstance(cid,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',cid) or type(revision) is not int or revision<1 or
        decision.get('decision') not in {'APPROVED','REJECTED'}):raise ValueError('Invalid review identity')
    for key in ('reviewer_identifier','reason'):
        if not isinstance(decision.get(key),str) or not decision[key].strip():raise ValueError('Blank review identity or reason')
    try:
        when=datetime.fromisoformat(decision['review_timestamp'].replace('Z','+00:00'))
        if when.tzinfo is None or when.utcoffset() is None:raise ValueError('Timezone required')
    except (ValueError,KeyError,TypeError,AttributeError):raise ValueError('Invalid timezone-aware review timestamp') from None
    for key in ('candidate_sha256','evidence_digest'):
        if not re.fullmatch(r'[0-9a-f]{64}',str(decision.get(key,''))):raise ValueError('Invalid review digest')
    ids=decision.get('evidence_ids')
    if not isinstance(ids,list) or not ids or any(not isinstance(x,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:-]{0,255}',x) for x in ids) or len(ids)!=len(set(ids)):
        raise ValueError('Invalid evidence IDs')
    if candidate is not None:
        from nr_ai_qa.regression_v2.policy import candidate_digest
        for field in ('change_categories','affected_modules','required_oracle_ids'):
            values=candidate.get(field)
            if not isinstance(values,list) or not values or any(not isinstance(x,str) or not x.strip() for x in values):raise ValueError('Incomplete candidate definition')
        if (type(candidate.get('regression_revision')) is not int or candidate['regression_revision']<1 or
            candidate.get('execution_type') not in {'HOST','GPU_EXPERIMENT'} or
            not isinstance(candidate.get('applicability_scope'),str) or not candidate['applicability_scope'].strip()):raise ValueError('Invalid candidate definition')
        if (cid!=candidate['regression_id'] or revision!=candidate['regression_revision'] or
            decision['candidate_sha256']!=candidate_digest(candidate) or decision['candidate_sha256']!=candidate['candidate_sha256'] or
            decision['evidence_digest']!=candidate.get('evidence_digest') or ids!=candidate.get('evidence_ids') or
            (decision['decision']=='APPROVED' and candidate.get('evidence_status')!='EVIDENCE_QUALIFIED')):
            raise ValueError('Review does not bind current qualified candidate revision')
    return True


def _index(folder):
    records=[]
    for path in sorted(folder.glob('*-r*.json')):
        row=json.loads(path.read_text());validate_review(row)
        if path.name!=f"{row['regression_id']}-r{row['candidate_revision']}.json":raise ValueError('Review filename mismatch')
        records.append(row)
    records.sort(key=lambda x:(x['review_timestamp'],x['regression_id'],x['candidate_revision']))
    name=None
    try:
        with tempfile.NamedTemporaryFile('w',dir=folder,prefix='.history-',delete=False) as stream:
            name=stream.name;json.dump(records,stream,sort_keys=True,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(name,folder/'review_history.json')
        descriptor=os.open(folder,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    finally:
        if name and os.path.exists(name):os.unlink(name)
    return records


def rebuild_index(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.review.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _index(folder)


def record_review(folder,decision,candidate=None):
    if candidate is None:raise ValueError('Current registry candidate required')
    validate_review(decision,candidate)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    target=folder/f"{decision['regression_id']}-r{decision['candidate_revision']}.json"
    with (folder/'.review.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.exists():raise ValueError('Candidate revision already reviewed')
        with target.open('x') as stream:
            json.dump(decision,stream,sort_keys=True,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        _index(folder)
    return target
