"""Independent, limited inverse-variance LLR scaling comparison."""
import hashlib
import json
from pathlib import Path
import numpy as np


def compare_scaling(clean, biased, offset_db):
    """For fixed signal/interference and linear demapping, LLR ∝ 1/noise variance.

    This is a diagnostic model, not a full equalizer correctness oracle.
    """
    a=np.asarray(clean,dtype=np.float64).ravel();b=np.asarray(biased,dtype=np.float64).ravel()
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Incomparable or nonfinite LLR arrays')
    denominator=float(np.dot(a,a));norm=float(np.linalg.norm(b))
    if denominator==0 or norm==0: raise ValueError('Degenerate LLR arrays')
    estimate=float(np.dot(a,b)/denominator);expected=float(10**(-offset_db/10))
    residual=float(np.linalg.norm(b-expected*a)/norm)
    fitted_residual=float(np.linalg.norm(b-estimate*a)/norm)
    return {'expected_inverse_variance_factor':expected,'fitted_factor':estimate,
            'expected_factor_relative_error':abs(estimate-expected)/expected,
            'relative_residual_at_expected_factor':residual,'relative_residual_at_fitted_factor':fitted_residual,
            'sign_disagreements':int(np.count_nonzero(np.signbit(a)!=np.signbit(b))),
            'sample_count':int(a.size)}


def analyze_run(root):
    root=Path(root);folder=root/'rounds/round_01/NOISE-NUMERIC';result=json.loads((folder/'result.json').read_text())
    path=folder/'noise_llr_arrays.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=result['llr_arrays_sha256']:
        raise ValueError('LLR evidence hash mismatch')
    rows=[]
    with np.load(path,allow_pickle=False) as arrays:
        for frame in result['frames']:
            i=frame['index']; rows.append({'index':i,'seed':frame['seed'],**compare_scaling(arrays[f'clean_{i}'],
                        arrays[f'biased_{i}'],result['config']['offset_db'])})
    summary={'reference':'inverse linear noise-variance scaling for fixed input and geometry',
             'assumptions':['fixed IQ','unchanged modulation and allocation','linear inverse-variance LLR response'],
             'scope':'diagnostic comparison; not independent full equalizer or 3GPP conformance oracle',
             'samples':rows,'llr_arrays_sha256':result['llr_arrays_sha256']}
    (root/'noise_scaling_reference.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary
