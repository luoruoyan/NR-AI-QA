"""Finite feedback orchestration; evidence loading and execution are trusted callbacks."""
from nr_ai_qa.regression_v2.provenance import digest


def run_feedback(initial,load_event,select_batch,execute_batch,*,max_rounds=2,max_per_round=5,remaining_cases=5,deadline=None):
    import time
    if not 0<=max_rounds<=2 or not 1<=max_per_round<=5:raise ValueError('Adaptive budget outside policy')
    seen=set();executed=set();rounds=[];pending=list(initial);stop='STOP_NO_NEW_RISK'
    for number in range(max_rounds+1):
        events=[]
        for reference in pending:
            try:event=load_event(reference)
            except (ValueError,OSError,KeyError,TypeError):
                return {'rounds':rounds,'stop_reason':'STOP_EVIDENCE_REVIEW_REQUIRED','remaining_cases':remaining_cases}
            if not event:continue
            key=event['evidence_id']
            if key in seen:continue
            seen.add(key);events.append(event)
        if not events:break
        if number==max_rounds:stop='STOP_MAX_EXPANSION_ROUNDS';break
        if remaining_cases<=0 or (deadline is not None and time.monotonic()>=deadline):stop='STOP_BUDGET_EXHAUSTED';break
        batch=select_batch(events,executed)[:min(max_per_round,remaining_cases)]
        if not batch:break
        if any(x['case_id'] in executed for x in batch):raise ValueError('Duplicate adaptive execution')
        output=execute_batch(batch,number+1)
        if len(output)!=len(batch):stop='STOP_EVIDENCE_REVIEW_REQUIRED';break
        executed.update(x['case_id'] for x in batch);remaining_cases-=len(batch)
        rounds.append({'round':number+1,'trigger_evidence_ids':[e['evidence_id'] for e in events],
                       'trigger_sources':[e['trigger_source'] for e in events],
                       'selected_cases':[x['case_id'] for x in batch],'results':output})
        pending=output
    return {'rounds':rounds,'stop_reason':stop,'remaining_cases':remaining_cases,'seen_evidence_ids':sorted(seen)}
