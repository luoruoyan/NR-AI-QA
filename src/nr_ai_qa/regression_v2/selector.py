"""Cost-aware greedy selection and independent target reconstruction."""


def approved_candidates(bank,change,oracles):
    out=[]
    for c in bank:
        r=c.get('review') or {}
        from nr_ai_qa.regression_v2.review_store import validate_review
        try:validate_review(r,c)
        except (ValueError,KeyError,TypeError):continue
        if (c.get('review_status')=='APPROVED' and c.get('evidence_status')=='EVIDENCE_QUALIFIED' and
            r.get('decision')=='APPROVED' and r.get('candidate_revision')==c.get('regression_revision') and
            r.get('candidate_sha256')==c.get('candidate_sha256') and r.get('reviewer_identifier') and r.get('reason') and
            r.get('review_timestamp') and c.get('evidence_digest') and r.get('evidence_digest')==c.get('evidence_digest') and
            c.get('evidence_ids') and r.get('evidence_ids')==c.get('evidence_ids') and
            change.get('category') in c.get('change_categories',[]) and set(c.get('required_oracle_ids',[]))<=set(oracles)):
            out.append(c)
    return out


def verify(pool,selected,mandatory,registry_rows=None):
    from nr_ai_qa.regression_v2.case_registry import verify_selection
    return verify_selection(pool,selected,mandatory,registry_rows)


def select(pool,mandatory,max_cost,registry_rows=None):
    if max_cost<0 or any(c['cost']<=0 for c in pool):raise ValueError('Invalid budget')
    byid={c['case_id']:c for c in pool}
    if len(byid)!=len(pool):raise ValueError('Duplicate case')
    remaining=set(mandatory);chosen=[];cost=0.
    while remaining:
        eligible=[c for c in pool if c['case_id'] not in chosen and c['cost']+cost<=max_cost and remaining.intersection(c['targets'])]
        if not eligible:break
        eligible.sort(key=lambda c:(-len(remaining.intersection(c['targets']))/c['cost'],c['cost'],c['case_id']))
        best=eligible[0];chosen.append(best['case_id']);cost+=best['cost'];remaining-=set(best['targets'])
    if not remaining:
        covered={target for cid in chosen for target in byid[cid]['targets']}
        weights={'P0':3.,'P1':2.,'P2':1.}
        while True:
            eligible=[c for c in pool if c['case_id'] not in chosen and c['cost']+cost<=max_cost and set(c['targets'])-covered]
            if not eligible:break
            eligible.sort(key=lambda c:(-weights.get(c.get('priority'),0.)*len(set(c['targets'])-covered)/c['cost'],c['cost'],c['case_id']))
            best=eligible[0];chosen.append(best['case_id']);cost+=best['cost'];covered.update(best['targets'])
    check=verify(pool,chosen,mandatory,registry_rows)
    return {'status':'READY' if check['mandatory_complete'] else 'PLAN_BLOCKED','selected':chosen,
            'estimated_cost':cost,**check}


def candidate_pool(bank,change,oracles):
    relevant=[c for c in bank if change.get('category') in c.get('change_categories',[])]
    return {'approved':approved_candidates(relevant,change,oracles),
            'pending':[c['regression_id'] for c in relevant if c.get('review_status')=='PENDING_REVIEW']}


def get_approved_regression_candidates(change,oracles):
    """Load the authoritative evidence/review-bound bank; do not accept model-supplied records."""
    from nr_ai_qa.regression_v2.policy import import_candidates,derive_assets
    return candidate_pool(import_candidates()+derive_assets(),change,oracles)
