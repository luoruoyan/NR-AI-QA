"""Keep source comparability, numeric observations and verdicts distinct."""
import numpy as np
import math
from nr_ai_qa.investigation.statistics import paired_statistics


def qualify_comparison(before,after):
    if not before:return 'NO_BASELINE'
    if not before.get('source_sha256') or not after.get('source_sha256'):return 'LEGACY_PROVENANCE_INSUFFICIENT'
    if before.get('qualified') is not True or after.get('qualified') is not True:return 'INCOMPARABLE'
    if (before.get('provenance_policy','strict')!=after.get('provenance_policy','strict') or
        before.get('evidence_policy_sha256')!=after.get('evidence_policy_sha256')):return 'EVIDENCE_POLICY_DIFFERENCE_REVIEW'
    if not before.get('input_sha256') or before['input_sha256']!=after.get('input_sha256'):return 'INPUT_NOT_COMPARABLE'
    if not before.get('environment_sha256') or before['environment_sha256']!=after.get('environment_sha256'):return 'ENVIRONMENT_DIFFERENCE_REVIEW'
    if before['source_sha256']!=after['source_sha256']:return 'INCOMPARABLE'
    return 'COMPARABLE_EXACT'


def functional_diff(a,b):
    keys=set(a)|set(b)
    mismatches=[k for k in sorted(keys) if k not in a or k not in b or not np.array_equal(a[k],b[k])]
    return {'status':'NEW_FAILURE' if mismatches else 'UNCHANGED_PASS','different_fields':mismatches}


def numerical_diff(a,b,*,atol,rtol):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.dtype!=b.dtype or a.size==0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {'status':'INCOMPARABLE','reason':'shape, dtype, or nonfinite data'}
    delta=np.abs(a.astype(np.complex128)-b.astype(np.complex128));denom=np.maximum(np.abs(a.astype(np.complex128)),1e-20)
    return {'status':'UNCHANGED_WITHIN_TOLERANCE' if np.allclose(a,b,atol=atol,rtol=rtol) else 'NEW_NUMERICAL_DEVIATION',
            'dtype':str(a.dtype),'shape':list(a.shape),'atol':atol,'rtol':rtol,
            'max_abs':float(np.max(delta)),'max_relative':float(np.max(delta/denom)),
            'different_count':int(np.count_nonzero(delta>atol+rtol*np.abs(a)))}


def _wilson95(errors,n):
    z=1.959963984540054;p=errors/n;denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0.,center-radius),min(1.,center+radius)]


def statistical_diff(clean,other,*,pair_ids_before=None,pair_ids_after=None,seed=24199,alpha=.05,
                     bit_errors_before=None,bit_errors_after=None,bits_per_tb=None):
    if alpha!=.05:raise ValueError('Only the prespecified two-sided 0.05 policy is supported')
    if (len(clean)!=len(other) or not clean or len(clean)>4096 or
        pair_ids_before is None or pair_ids_after is None or
        len(pair_ids_before)!=len(clean) or list(pair_ids_before)!=list(pair_ids_after) or
        not all(isinstance(x,str) and x for x in pair_ids_before) or
        len(set(pair_ids_before))!=len(pair_ids_before) or
        not all(type(x) is bool for x in list(clean)+list(other))):
        return {'status':'INCOMPARABLE','reason':'Paired qualified identities or binary observations unavailable'}
    base={'samples':len(clean),'clean_errors':sum(clean),'biased_errors':sum(other),
          'clean_bler':sum(clean)/len(clean),'biased_bler':sum(other)/len(other),
          'clean_wilson95':_wilson95(sum(clean),len(clean)),
          'biased_wilson95':_wilson95(sum(other),len(other)),
          'ber':'NOT_MEASURED','pairing_scope':'caller must bind pair IDs to qualified IQ evidence'}
    if any(v is not None for v in (bit_errors_before,bit_errors_after,bits_per_tb)):
        if (type(bits_per_tb) is not int or bits_per_tb<=0 or not isinstance(bit_errors_before,list) or
            not isinstance(bit_errors_after,list) or len(bit_errors_before)!=len(clean) or len(bit_errors_after)!=len(other) or
            any(type(x) is not int or not 0<=x<=bits_per_tb for x in bit_errors_before+bit_errors_after) or
            any(flag!=(count>0) for flag,count in zip(clean,bit_errors_before)) or
            any(flag!=(count>0) for flag,count in zip(other,bit_errors_after))):
            raise ValueError('Invalid or inconsistent paired bit-error observations')
        total=bits_per_tb*len(clean)
        base.update(clean_bit_errors=sum(bit_errors_before),biased_bit_errors=sum(bit_errors_after),total_bits=total,
                    clean_ber=sum(bit_errors_before)/total,biased_ber=sum(bit_errors_after)/total,ber='MEASURED')
    if len(clean)<64:return {'status':'STATISTICAL_INCONCLUSIVE',**base}
    data=paired_statistics(clean,other,seed=seed,alpha=alpha)
    return {'status':'PAIRED_DIFFERENCE_SUPPORTED' if data['mcnemar_exact_two_sided_p']<alpha else 'STATISTICAL_INCONCLUSIVE',**data,**base}


def quality_verdicts(current,comparison,source_type,differences=None,*,mandatory=(),completed=None):
    from nr_ai_qa.regression_v2.outcomes import current_gate
    cur=current_gate(current,mandatory=mandatory,completed=completed)
    if comparison=='COMPARABLE_EXACT':
        if not differences:diff='INCONCLUSIVE'
        elif 'NEW_FAILURE' in differences:diff='NEW_FAILURE'
        elif all(x in {'UNCHANGED_PASS','UNCHANGED_WITHIN_TOLERANCE'} for x in differences):diff='COMPARABLE_PASS'
        else:diff='INCONCLUSIVE'
    else:diff='NO_BASELINE' if comparison=='NO_BASELINE' else 'INCOMPARABLE'
    if cur=='BLOCKED':diff='INCOMPARABLE'
    elif cur=='FAIL':diff='NEW_FAILURE'
    change='NOT_ASSESSED'
    if source_type=='SYNTHETIC_CHANGE_SCENARIO':
        if cur=='FAIL' or diff=='NEW_FAILURE':change='SCENARIO_FAILED'
        elif cur=='PASS' and diff=='COMPARABLE_PASS':change='SCENARIO_VALIDATED'
    return {'current':cur,'differential':diff,'change_qualification':change}
