import copy
import pytest

from nr_ai_qa.investigation.experiments import catalog,validate_experiment
from nr_ai_qa.investigation.feedback import evaluate,next_experiments
from nr_ai_qa.investigation.models import AnomalyRecord
from nr_ai_qa.investigation.registry import hypotheses,load_anomalies
from nr_ai_qa.investigation.statistics import paired_statistics
from nr_ai_qa.investigation.numerical_reference import compare_scaling


def test_historical_classification_requires_observed_injection():
    records={x['anomaly_id']:x for x in load_anomalies()}
    assert records['NOISE-VARIANCE']['initial_classification']=='CONTROLLED_INJECTION'
    assert records['DMRS-MISMATCH']['initial_classification']=='CONTROLLED_INJECTION'
    assert records['LOW-SNR-AWGN']['initial_classification']=='EXPECTED_CHANNEL_ERROR'
    assert records['HARNESS-CANDIDATE-ID']['initial_classification']=='UNRESOLVED'
    bad=records['BG-R067']|{'evidence_ids':[]}
    with pytest.raises(ValueError): AnomalyRecord.model_validate(bad)


def test_experiment_is_catalog_bound_and_budgeted():
    c=catalog()['NOISE-STAT'];assert validate_experiment(c)==c
    with pytest.raises(ValueError): validate_experiment(c,remaining_tb=63)
    with pytest.raises(ValueError): validate_experiment(c|{'parameters':c['parameters']|{'snr_db':-4.0}})
    with pytest.raises(ValueError): validate_experiment(c|{'action':'SHELL'})


def test_no_evidence_cannot_support_and_new_evidence_changes_plan():
    initial=hypotheses();_,updates=evaluate(initial,{})
    assert all(x['status']=='INCONCLUSIVE' for x in updates)
    assert next_experiments(updates,set())==[]
    frames=[{'same_iq':True,'numeric_detector':True} for _ in range(8)]
    _,updates=evaluate(initial,{'NOISE-NUMERIC':{'frames':frames}})
    statuses={x['hypothesis_id']:x['status'] for x in updates}
    assert statuses['H-NOISE-LLR-SCALING']=='SUPPORTED'
    assert statuses['H-NOISE-NUMERICAL-STABILITY']=='REFUTED'
    assert next_experiments(updates,{'NOISE-NUMERIC'})==['NOISE-STAT']
    _,updates2=evaluate(initial,{'NOISE-NUMERIC':{'frames':frames}})
    assert updates==updates2


def test_exact_paired_mcnemar_and_bootstrap_are_not_independent_wilson():
    result=paired_statistics([False]*8,[True]*8,seed=9)
    assert result['discordant_biased_only']==8
    assert result['mcnemar_exact_two_sided_p']==pytest.approx(2/256)
    assert result['interpretation']=='PAIRED_DIFFERENCE_SUPPORTED'
    zero=paired_statistics([False]*8,[False]*8,seed=9)
    assert zero['mcnemar_exact_two_sided_p']==1
    assert zero['interpretation']=='INCONCLUSIVE_NO_EQUIVALENCE_CLAIM'
    with pytest.raises(ValueError): paired_statistics([True],[],seed=1)


def test_inverse_variance_reference_is_not_a_full_receiver_oracle():
    expected=10**(-36/10)
    result=compare_scaling([1.0,-2.0,3.0],[expected,-2*expected,3*expected],36.0)
    assert result['fitted_factor']==pytest.approx(expected)
    assert result['relative_residual_at_expected_factor'] < 1e-10
    with pytest.raises(ValueError):compare_scaling([0.0],[0.0],36.0)
