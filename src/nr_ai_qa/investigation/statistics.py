"""Predeclared paired binary error analysis, with no independent-sample shortcut."""
import math
import numpy as np


def paired_statistics(clean_errors,biased_errors,*,seed,alpha=.05,bootstrap_replicates=5000):
    if not clean_errors or len(clean_errors)!=len(biased_errors): raise ValueError('Paired observations required')
    if not all(type(x) is bool for x in list(clean_errors)+list(biased_errors)): raise ValueError('Binary events required')
    clean=np.asarray(clean_errors,dtype=np.int8);biased=np.asarray(biased_errors,dtype=np.int8)
    b=int(np.sum((clean==1)&(biased==0)));c=int(np.sum((clean==0)&(biased==1)));n=b+c
    pvalue=min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/(2**n)) if n else 1.
    diff=biased-clean;rng=np.random.default_rng(seed)
    indices=rng.integers(0,len(clean),size=(bootstrap_replicates,len(clean)))
    ci=np.quantile(diff[indices].mean(axis=1),[.025,.975]).tolist()
    return {'samples':len(clean),'clean_errors':int(clean.sum()),'biased_errors':int(biased.sum()),
        'clean_bler':float(clean.mean()),'biased_bler':float(biased.mean()),'biased_minus_clean':float(diff.mean()),
        'discordant_clean_only':b,'discordant_biased_only':c,'mcnemar_exact_two_sided_p':pvalue,
        'paired_bootstrap_95_ci':ci,'bootstrap_seed':seed,'bootstrap_replicates':bootstrap_replicates,
        'bootstrap_ci_degenerate':ci[0]==ci[1],'alpha_predeclared':alpha,
        'interpretation':'PAIRED_DIFFERENCE_SUPPORTED' if n and pvalue<alpha else 'INCONCLUSIVE_NO_EQUIVALENCE_CLAIM'}
