"""Independent, versioned requirement/test/oracle mapping for the declared scenarios."""
from copy import deepcopy
from nr_ai_qa.qa.runner import ROOT,validate_case
from nr_ai_qa.qa.coverage_registry import CoverageRegistry
from nr_ai_qa.regression_v2.provenance import digest

VERSION='nrqa-regression-mapping-v242-1'
# Targets here are regression objectives, not new 3GPP requirement identifiers.
DEFINITIONS={
 'P01-GOLDEN':('pusch',['pusch_golden'],['PAYLOAD_CRC','TBS','SHAPE']),
 'P02-CONSISTENCY':('pusch',['rx_consistency'],['SAME_IQ','PIPELINE_COMPARE','SHAPE']),
 'P05-NOISE-FAULT':('pusch',['noise_detector'],['PAIRED_LLR_DIFFERENCE']),
 'P04-DMRS':('pusch',['dmrs'],['PAYLOAD_CRC','SHAPE']),
 'P04-SISO':('pusch',['receiver_neighbor'],['PAYLOAD_CRC','SHAPE']),
 'P03-SMOKE-HIGH':('pusch',['awgn_measurement'],['STATISTICAL_MEASUREMENT']),
 'GOLD-QPSK':('ldpc',['ldpc_golden'],['PAYLOAD_CRC','LDPC_CHECKS']),
 'BG-A3824':('ldpc',['bg_boundary'],['LDPC_CHECKS','GEOMETRY']),
 'RV-BG2-REPEAT':('ldpc',['rate_matching'],['LDPC_CHECKS','RATE_MATCH']),
 'SEG-BG2-FOUR':('ldpc',['segmentation'],['LDPC_CHECKS','GEOMETRY']),
}
EXPERIMENTS={'BG-COMPONENT':(['bg_geometry'],['R-BG','R-LDPC'],['BG_THRESHOLD','PARITY_ROW_ZERO']),
             'BG-DECODER':(['decoder_wrapper'],['R-LDPC','R-CRC'],['DECODER_SLICE','PAYLOAD_CRC']),
             'NOISE-NUMERIC':(['noise_detector'],['MODEL-PUSCH-FAULTS'],['PAIRED_LLR_DIFFERENCE'])}
MANDATORY={'noise':['pusch_golden','rx_consistency','noise_detector','dmrs','ldpc_golden','awgn_measurement'],
           'bg':['ldpc_golden','bg_boundary','bg_geometry','decoder_wrapper','rate_matching','segmentation'],
           'harness':['case_binding','input_binding','probe_binding','evidence_binding','checkpoint','resume']}


def registry():
    from nr_ai_qa.qa.pusch_oracle import load_pusch_profiles
    from nr_ai_qa.qa.runner import load_profiles,read_yaml
    profiles={'pusch':load_pusch_profiles(),'ldpc':load_profiles()};rows={}
    requirement_records={r['requirement_id']:r for f in ('pusch','ldpc') for r in read_yaml(ROOT/f'specs/{f}_requirements.yaml')['requirements']}
    known=set(requirement_records)
    for cid,(family,targets,oracles) in DEFINITIONS.items():
        case=validate_case(profiles[family][cid]).model_dump(mode='json')
        rows[cid]={'case_id':cid,'family':family,'targets':targets,'required_oracles':oracles,
                   'expected_outcomes':['EXPECTED_DETECTION','INCONCLUSIVE'] if case['test_type'] in {'noise_fault','dmrs_fault'} else ['PASS','INCONCLUSIVE'] if case['test_type']=='awgn' else ['PASS'],
                   'requirement_ids':case['requirement_ids'],'input':case,'input_sha256':digest(case),
                   'execution_type':'PROFILE_GPU','source':'BUILT_IN_QUALIFIED_TEST','cost':2.,
                   'source_category':'TEST_ASSUMPTION' if case['test_type'] in {'noise_fault','awgn'} else '3GPP_REQUIREMENT',
                   'supported_domain':'Existing validated single-UE/layer profiles only','registry_version':VERSION}
    from nr_ai_qa.investigation.experiments import catalog
    for eid,(targets,requirements,oracles) in EXPERIMENTS.items():
        case=catalog()[eid]
        rows[eid]={'case_id':eid,'family':'component','targets':targets,'required_oracles':oracles,
          'requirement_ids':requirements,'input':case,'input_sha256':digest(case),'execution_type':'GPU_EXPERIMENT',
          'source':'UNAPPROVED_DIAGNOSTIC','source_category':'SDK_INTERFACE_CONTRACT','cost':4.,
          'expected_outcomes':['KNOWN_COMPONENT_DISCREPANCY','PASS'] if eid=='BG-COMPONENT' else ['EXPECTED_DETECTION'] if eid=='NOISE-NUMERIC' else ['PASS'],
          'supported_domain':'V2.3 registered fixed diagnostic experiment','registry_version':VERSION}
    payload={'case_id':'HOST-BINDING','version':VERSION,'fault_injection':'SYNTHETIC_HOST_CONTRACT_FIXTURES'}
    rows['HOST-BINDING']={'case_id':'HOST-BINDING','family':'host','targets':MANDATORY['harness'],
      'required_oracles':['HARNESS_CALL_PATH'],'requirement_ids':['SDK-PUSCH-IO','SDK-CHAIN'],
      'input':payload,'input_sha256':digest(payload),'execution_type':'HOST','source':'BUILT_IN_CONTRACT_TEST',
      'expected_outcomes':['PASS'],
      'cost':.1,'source_category':'SDK_INTERFACE_CONTRACT','supported_domain':'QA orchestration only','registry_version':VERSION}
    if any(set(x['requirement_ids'])-known for x in rows.values()):raise ValueError('Invented requirement in mapping')
    existing={'P01-GOLDEN':['ULSCH-TB-RECOVERY'],'P02-CONSISTENCY':['IO-FUSED-SEPARABLE'],
              'P05-NOISE-FAULT':['F02-NOISE-VARIANCE-BIAS'],'NOISE-NUMERIC':['F02-NOISE-VARIANCE-BIAS'],
              'P04-DMRS':['DMRS-SCRAMBLING-ID-42'],'P03-SMOKE-HIGH':['AWGN-HIGH']}
    from nr_ai_qa.coverage_v2.obligations import load_obligations
    _,obligations=load_obligations(ROOT/'specs/coverage_models/pusch_v2_1.yaml')
    if {o for values in existing.values() for o in values}-{o.obligation_id for o in obligations}:raise ValueError('Unknown coverage obligation')
    for cid,row in rows.items():
        row['regression_obligation_ids']=['REGOBJ/'+target for target in row['targets']]
        row['coverage_obligation_ids']=existing.get(cid,[])
        row['requirement_sources']={r:requirement_records[r].get('category',{'3gpp':'3GPP_REQUIREMENT','sdk':'SDK_INTERFACE_CONTRACT','qa':'TEST_ASSUMPTION'}.get(requirement_records[r].get('kind'),'PENDING_SPEC_REVIEW')) for r in row['requirement_ids']}
        row['obligation_scope']='Versioned regression objectives; no new 3GPP IDs or coverage denominator claim'
    return rows


def verify_selection(pool,selected,mandatory,rows=None):
    rows=registry() if rows is None else rows
    if len(selected)!=len(set(selected)) or not set(selected)<=rows.keys():raise ValueError('Unregistered or duplicate selected case')
    for item in pool:
        cid=item['case_id']
        if cid not in rows or set(item['targets'])!=set(rows[cid]['targets']):raise ValueError('Forged coverage target')
    covered={t for cid in selected for t in rows[cid]['targets']}
    return {'mandatory_complete':set(mandatory)<=covered,'covered_targets':sorted(covered),
            'uncovered_mandatory':sorted(set(mandatory)-covered),'registry_version':VERSION,
            'registry_sha256':digest(rows)}
