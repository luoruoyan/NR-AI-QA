"""Untrusted model advice; deterministic mandatory selection remains authoritative."""
from pydantic import Field
from nr_ai_qa.ai.schemas import StrictModel


class Reason(StrictModel):
    case_id:str
    affected_module:str
    reason:str=Field(max_length=500)


class RegressionAdvice(StrictModel):
    change_id:str
    recommended_case_ids:list[str]
    rationale:list[Reason]
    additional_risks:list[str]


def validate_advice(raw,context):
    try: advice=RegressionAdvice.model_validate(raw)
    except Exception as exc:raise ValueError('Invalid advisor schema') from exc
    ids=advice.recommended_case_ids
    if (advice.change_id!=context['change_id'] or len(ids)!=len(set(ids)) or
        not set(ids)<=set(context['approved_cases']) or not set(context['mandatory'])<=set(ids) or
        len(ids)>context['budget'] or any(r.case_id not in ids for r in advice.rationale)):
        raise ValueError('Unknown, unapproved, over-budget or missing mandatory selection')
    if context.get('affected_modules') is not None and any(r.affected_module not in context['affected_modules'] for r in advice.rationale):
        raise ValueError('Unknown affected module')
    return ids


def ask(client,context):
    try:
        raw=client.request('triage','pusch',context,RegressionAdvice)
        accepted=validate_advice(raw,context)
        client.calls[-1]['structure_validation']='ACCEPTED'
        return {'mode':client.mode,'accepted':accepted,'rejected':[],'response':raw,'calls':client.calls}
    except ValueError as exc:
        if client.calls:client.calls[-1]['structure_validation']='REJECTED'
        return {'mode':client.mode,'accepted':[],'rejected':[{'reason':str(exc)}],'calls':client.calls,
                'fallback':'DETERMINISTIC_PLANNER'}
