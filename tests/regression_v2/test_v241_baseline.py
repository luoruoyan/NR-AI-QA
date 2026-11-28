import pytest
from nr_ai_qa.regression_v2.provenance import source_manifest, compare_provenance
from nr_ai_qa.regression_v2.comparison import qualify_comparison, functional_diff, numerical_diff, statistical_diff, quality_verdicts


def test_source_manifest_detects_changed_oracle(tmp_path):
    (tmp_path/'oracle.py').write_text('a')
    old=source_manifest(tmp_path,{'oracle.py':'oracle'})
    (tmp_path/'oracle.py').write_text('b')
    new=source_manifest(tmp_path,{'oracle.py':'oracle'})
    assert not compare_provenance(old,new)
    assert old['files'][0]['sha256'] != new['files'][0]['sha256']


def test_comparison_rejects_missing_oracle_or_input():
    assert qualify_comparison({}, {})=='NO_BASELINE'
    assert qualify_comparison({'status':'PASS'}, {'source_sha256':'x'})=='LEGACY_PROVENANCE_INSUFFICIENT'
    a={'source_sha256':'a','input_sha256':'b','environment_sha256':'c','qualified':True}
    assert qualify_comparison(a,a)=='COMPARABLE_EXACT'
    assert qualify_comparison(a,a|{'input_sha256':'x'})=='INPUT_NOT_COMPARABLE'
    assert qualify_comparison(a,a|{'source_sha256':'x'})=='INCOMPARABLE'


def test_functional_numerical_and_statistical_are_separate():
    assert functional_diff({'payload':[1],'crc':[0]}, {'payload':[0],'crc':[0]})['status']=='NEW_FAILURE'
    assert numerical_diff([1.,2.],[1.,2.],atol=1e-3,rtol=1e-3)['status']=='UNCHANGED_WITHIN_TOLERANCE'
    assert numerical_diff([1.,2.],[1.,2.1],atol=1e-3,rtol=1e-3)['status']=='NEW_NUMERICAL_DEVIATION'
    assert statistical_diff([False,False],[False,False],pair_ids_before=['a','b'],pair_ids_after=['a','b'])['status']=='STATISTICAL_INCONCLUSIVE'
    assert statistical_diff([False]*64,[False]*64)['status']=='INCOMPARABLE'
    paired=statistical_diff([False]*64,[False]*64,pair_ids_before=list(map(str,range(64))),pair_ids_after=list(map(str,range(64))))
    assert paired['status']=='STATISTICAL_INCONCLUSIVE' and paired['clean_wilson95'][1]>0
    assert quality_verdicts(['PASS'],'LEGACY_PROVENANCE_INSUFFICIENT','SYNTHETIC_CHANGE_SCENARIO')['current']=='PASS'
    assert quality_verdicts(['PASS'],'LEGACY_PROVENANCE_INSUFFICIENT','SYNTHETIC_CHANGE_SCENARIO')['differential']=='INCOMPARABLE'
    assert quality_verdicts(['PASS'],'COMPARABLE_EXACT','SYNTHETIC_CHANGE_SCENARIO')['differential']=='INCONCLUSIVE'
    assert quality_verdicts(['PASS'],'COMPARABLE_EXACT','SYNTHETIC_CHANGE_SCENARIO',['NEW_FAILURE'])['differential']=='NEW_FAILURE'
    assert quality_verdicts(['PASS'],'COMPARABLE_EXACT','SYNTHETIC_CHANGE_SCENARIO',['NEW_FAILURE'])['change_qualification']=='SCENARIO_FAILED'


def test_missing_runtime_dependencies_cannot_be_full_provenance():
    from nr_ai_qa.regression_v2.provenance import completeness
    m={'files':[{'role':'project source/configuration'},{'role':'native binary or execution environment'}]}
    assert completeness(m)['status']=='PROVENANCE_INCOMPLETE'


def test_old_partial_runtime_baseline_is_not_requalified():
    from nr_ai_qa.regression_v2.baseline import _id,_requalify
    with pytest.raises(ValueError,match='PROVENANCE_INCOMPLETE'):
        _requalify(_id('v241-replay-20261128-b1'))


def test_self_declared_runtime_markers_cannot_qualify():
    from nr_ai_qa.regression_v2.provenance import completeness
    m={'files':[{'role':'test'}], 'runtime_dependency_audit':{'venv_loaded_modules':'HASH_BOUND','qa_dependency_mount':'HASH_BOUND','loaded_native_libraries':'HASH_BOUND'}}
    assert completeness(m)['status']=='PROVENANCE_INCOMPLETE'


def test_paired_statistical_comparison_reports_ber_when_real_bit_counts_provided():
    ids=[str(x) for x in range(64)]
    result=statistical_diff([False]*64,[True]+[False]*63,pair_ids_before=ids,pair_ids_after=ids,
                            bit_errors_before=[0]*64,bit_errors_after=[1]+[0]*63,bits_per_tb=100)
    assert result['clean_ber']==0 and result['biased_ber']==pytest.approx(1/6400)
    assert result['status']=='STATISTICAL_INCONCLUSIVE'
    with pytest.raises(ValueError):
        statistical_diff([False]*64,[False]*64,pair_ids_before=ids,pair_ids_after=ids,
                         bit_errors_before=[0],bit_errors_after=[0],bits_per_tb=100)
