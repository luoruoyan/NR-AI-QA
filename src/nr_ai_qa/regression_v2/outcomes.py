"""Shared decision vocabulary. Unknown states and unproved detections fail closed."""
SUCCESS={'PASS','VERIFIED_PASS','REGRESSION_PASS','UNCHANGED_PASS'}
FAILURES={'FAIL','VERIFIED_FAIL','NEW_FAILURE','NEW_FUNCTIONAL_FAILURE'}
WARNINGS={'WARN','INCONCLUSIVE','STATISTICAL_INCONCLUSIVE','KNOWN_OPEN_ISSUE','KNOWN_COMPONENT_DISCREPANCY',
          'BEHAVIOR_CHANGED_REVIEW_REQUIRED','NEW_NUMERICAL_DEVIATION','HUMAN_REVIEW_REQUIRED'}
BLOCKING={'NOT_RUN','TIMEOUT','EVIDENCE_INVALID','ENVIRONMENT_ERROR','ENVIRONMENT_BLOCKED','BLOCKED',
          'NOT_RUN_BUDGET','EVIDENCE_POLICY_CHANGE','ENVIRONMENT_CHANGE','EXECUTED_UNQUALIFIED'}


def normalize(value):
    context=value if isinstance(value,dict) else {};status=context.get('status') if context else value
    if not isinstance(status,str):return 'BLOCKED'
    if status in SUCCESS:
        if context and (context.get('oracle_qualified') is not True or context.get('evidence_qualified') is not True):return 'BLOCKED'
        return 'PASS'
    if status in FAILURES:return 'FAIL'
    if status in WARNINGS:
        if context and (context.get('oracle_qualified') is not True or context.get('evidence_qualified') is not True):return 'BLOCKED'
        return 'WARN'
    if status in {'EXPECTED_DETECTION','EXPECTED_CONTROLLED_DETECTION'}:
        return 'PASS' if all(context.get(k) is True for k in ('registered_injection','oracle_qualified','evidence_qualified')) else 'BLOCKED'
    return 'BLOCKED'


def current_gate(values,*,mandatory=(),completed=None):
    states=[normalize(x) for x in values]
    if not states:return 'BLOCKED'
    if 'FAIL' in states:return 'FAIL'
    if completed is not None and not set(mandatory)<=set(completed):return 'BLOCKED'
    if 'BLOCKED' in states:return 'BLOCKED'
    return 'WARN' if 'WARN' in states else 'PASS'
