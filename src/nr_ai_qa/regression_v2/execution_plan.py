"""Frozen plan admission shared by profile, component and Host dispatch."""
from copy import deepcopy
from nr_ai_qa.regression_v2.provenance import digest
from nr_ai_qa.regression_v2.case_registry import registry,verify_selection,VERSION


def freeze(change,impact,selection,rows=None):
    rows=registry() if rows is None else rows
    ids=selection['selected'];mandatory=impact['mandatory_targets']
    checked=verify_selection([rows[x] for x in ids],ids,mandatory,rows)
    if not checked['mandatory_complete'] or impact['status'] not in {'SCENARIO_ANALYZED','IMPACT_ANALYZED'}:
        raise ValueError('PLAN_BLOCKED: incomplete impact or selection')
    entries=[]
    for cid in ids:
        row=deepcopy(rows[cid]);row['mandatory_reason']='Required impact objective' if set(row['targets'])&set(mandatory) else 'Optional neighbor'
        row['group']=('APPROVED_REGRESSION' if row['source']=='APPROVED_REGRESSION' else 'DIAGNOSTIC' if row['source']=='UNAPPROVED_DIAGNOSTIC' else
                      'BASELINE' if cid in {'GOLD-QPSK','P01-GOLDEN'} else 'IMPACT')
        row['execution_policy']=row['source'];entries.append(row)
        row['repetitions']=2 if change['scenario']=='noise' and row['execution_type']=='PROFILE_GPU' and impact.get('stage','initial')=='initial' else 1
    body={'version':VERSION,'change_sha256':digest(change),'scenario':change['scenario'],'stage':impact.get('stage','initial'),'mandatory_targets':mandatory,
          'registry_sha256':digest(rows),'entries':entries}
    return body|{'plan_sha256':digest(body)}


def validate_plan(plan,rows=None):
    rows=registry() if rows is None else rows
    body={k:v for k,v in plan.items() if k!='plan_sha256'}
    if plan.get('plan_sha256')!=digest(body) or plan.get('registry_sha256')!=digest(rows):raise ValueError('Execution plan hash/registry mismatch')
    entries=plan.get('entries',[]);ids=[x['case_id'] for x in entries]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate execution case ID')
    for entry in entries:
        cid=entry['case_id']
        if cid not in rows:raise ValueError('Unregistered execution')
        for key in ('input','input_sha256','execution_type','family','required_oracles','targets','source','expected_outcomes'):
            if entry[key]!=rows[cid][key]:raise ValueError('Execution differs from registered plan')
        if digest(entry['input'])!=entry['input_sha256']:raise ValueError('Input digest mismatch')
        repeats=2 if plan['scenario']=='noise' and entry['execution_type']=='PROFILE_GPU' and plan['stage']=='initial' else 1
        if type(entry.get('repetitions')) is not int or entry['repetitions']!=repeats:raise ValueError('Execution repetition policy mismatch')
    return True


def admit_case(plan,cid,case,rows=None):
    validate_plan(plan,rows)
    entries=[x for x in plan['entries'] if x['case_id']==cid]
    if len(entries)!=1 or entries[0]['input_sha256']!=digest(case):raise ValueError('Case not admitted by frozen plan')
    return entries[0]
