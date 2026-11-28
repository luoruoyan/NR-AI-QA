"""Reviewable native and harness impact propagation with fail-closed unknowns."""
import hashlib
from pathlib import Path
from nr_ai_qa.regression_v2.policy import GRAPH

ROOTS={'noise':'noise_variance','bg':'base_graph','harness':'case_binding','oracle':'oracle_source'}
EXTRA={'oracle':[('oracle_source','required_checks'),('required_checks','obligation_qualification'),('obligation_qualification','historical_comparability')],
       'harness':[('evidence_qualification','resume')]}
REQUIREMENTS={'noise':['NR-PUSCH-ULSCH','SDK-PUSCH-IO','MODEL-PUSCH-AWGN','MODEL-PUSCH-FAULTS'],
              'bg':['R-BG','R-SEG','R-LDPC','R-RM','R-CRC'],
              'harness':['SDK-PUSCH-IO'],'oracle':['SDK-PUSCH-IO','R-LDPC']}
ORACLES={'noise':['PAYLOAD_CRC','PAIRED_LLR_DIFFERENCE'],'bg':['BG_THRESHOLD','DECODER_SLICE','PAYLOAD_CRC'],
         'harness':['HARNESS_CALL_PATH'],'oracle':['ORACLE_REQUALIFICATION']}


def verify_manifest(data,root):
    root=Path(root).resolve()
    if data.get('source_type')!='VERIFIED_MANIFEST' or not data.get('version_bindings'):
        raise ValueError('Unverified change source')
    rows=data.get('files')
    if not isinstance(rows,list) or not rows:raise ValueError('No snapshots')
    verified=[]
    for row in rows:
        if set(row)!={'path','before_snapshot','before_sha256','after_sha256'}:raise ValueError('Invalid snapshot schema')
        paths=[]
        for name in (row['path'],row['before_snapshot']):
            p=(root/name).resolve()
            if not p.is_relative_to(root) or not p.is_file():raise ValueError('Snapshot outside approved root')
            paths.append(p)
        before=hashlib.sha256(paths[1].read_bytes()).hexdigest();after=hashlib.sha256(paths[0].read_bytes()).hexdigest()
        if before!=row['before_sha256'] or after!=row['after_sha256'] or before==after:raise ValueError('Change fingerprint mismatch')
        verified.append(row)
    return {'source':'VERIFIED_MANIFEST','qualification':'SNAPSHOT_VERIFIED','files':verified,'version_bindings':data['version_bindings']}


def analyze_change(change):
    paths=change.get('changed_paths',[]);scenario=change.get('scenario')
    if scenario not in ROOTS:
        return {'status':'IMPACT_REVIEW_REQUIRED','unmapped_changes':paths,'affected_modules':[],
                'affected_requirements':[],'affected_obligations':[],'affected_oracles':[]}
    edges=list(GRAPH.get(scenario,[]))+EXTRA.get(scenario,[])
    nodes={ROOTS[scenario]}
    while True:
        updated=nodes|{b for a,b in edges if a in nodes}
        if updated==nodes:break
        nodes=updated
    from nr_ai_qa.qa.runner import ROOT
    from nr_ai_qa.coverage_v2.obligations import load_obligations
    _,declared=load_obligations(ROOT/'specs/coverage_models/pusch_v2_1.yaml')
    relevant=[{'obligation_id':o.obligation_id,'requirement_id':o.requirement_id,
               'required_oracle_checks':o.required_oracle_checks,'source_category':o.category,
               'mapping_scope':'potential impact via requirement, not execution evidence'}
              for o in declared if o.requirement_id in REQUIREMENTS[scenario]]
    from nr_ai_qa.regression_v2.case_registry import registry,MANDATORY
    mapping=registry()
    from nr_ai_qa.qa.runner import read_yaml
    ldpc={r['requirement_id']:r for r in read_yaml(ROOT/'specs/ldpc_requirements.yaml')['requirements']}
    known={o.requirement_id for o in declared}|set(ldpc)
    unmapped_paths=[p for p in paths if scenario not in PATH_SCENARIOS.get(p,set())]
    missing_requirements=[r for r in REQUIREMENTS[scenario] if r not in known or not any(r in x['requirement_ids'] for x in mapping.values())]
    declared_requirements={o.requirement_id for o in declared}
    return {'status':'SCENARIO_ANALYZED' if change.get('source')=='SYNTHETIC_CHANGE_SCENARIO' and not unmapped_paths and not missing_requirements else 'IMPACT_REVIEW_REQUIRED',
            'affected_modules':sorted(nodes),'affected_requirements':REQUIREMENTS[scenario],
            'affected_obligations':relevant,'affected_oracles':ORACLES[scenario],
            'requirements_without_pusch_obligation_model':sorted(set(REQUIREMENTS[scenario])-declared_requirements),
            'direct_impact_targets':[ROOTS[scenario]],'indirect_impact_targets':sorted(nodes-{ROOTS[scenario]}),
            'unmapped_changes':unmapped_paths,'unmapped_requirements':missing_requirements,
            'mandatory_targets':MANDATORY.get(scenario,[]),
            'candidate_case_ids':[cid for cid,x in mapping.items() if set(x['targets'])&set(MANDATORY.get(scenario,[]))],
            'admission_checks':{'PATH_RECOGNIZED':not unmapped_paths,'REQUIREMENT_MAPPED':not missing_requirements,
                'OBLIGATION_MAPPED':all(any(t in x['targets'] for x in mapping.values()) for t in MANDATORY.get(scenario,[])),
                'TEST_CASE_AVAILABLE':bool(MANDATORY.get(scenario)),
                'REQUIRED_ORACLE_AVAILABLE':all(x['required_oracles'] for x in mapping.values())},
            'regression_obligations':['REGOBJ/'+t for t in MANDATORY.get(scenario,[])],
            'ldpc_requirement_references':[{k:v for k,v in ldpc[r].items() if k in {'requirement_id','standard_version','clause','oracle_type'}} for r in REQUIREMENTS[scenario] if r in ldpc],
            'edges':[{'source_node':a,'target_node':b,'dependency_type':'reviewed_data_flow','impact_reason':'downstream result depends on source',
                      'source_reference':'docs/v2_4_api_audit.md','confidence_or_scope':'engineering model; not exhaustive native dependency graph'} for a,b in edges]}


# Deliberately narrow audited mappings. Everything else requires review.
PATH_SCENARIOS={
    'src/nr_ai_qa/adapters/pusch_adapter.py':{'noise'},
    'src/nr_ai_qa/qa/pusch_oracle.py':{'noise','oracle'},
    'src/nr_ai_qa/adapters/ldpc_adapter.py':{'bg'},
    'src/nr_ai_qa/qa/oracle.py':{'bg','oracle'},
    'src/nr_ai_qa/regression_v2/execution.py':{'harness'},
    'src/nr_ai_qa/coverage_v2/probe_pipeline.py':{'harness'},
    'src/nr_ai_qa/regression_v2/workflow_v241.py':{'harness'},
    'src/nr_ai_qa/regression_v2/baseline.py':{'harness'},
    'src/nr_ai_qa/regression_v2/comparison.py':{'oracle'},
    'src/nr_ai_qa/investigation/runner.py':{'harness'},
    'src/nr_ai_qa/ai/gpu_execution.py':{'harness'},
}


def _verified_impact(source,qualification,paths,scenario,details):
    if scenario not in ROOTS or not paths:raise ValueError('Scenario and changed paths required')
    unmapped=[p for p in paths if scenario not in PATH_SCENARIOS.get(p,set())]
    result=analyze_change({'scenario':scenario,'changed_paths':paths,'source':'SYNTHETIC_CHANGE_SCENARIO'})
    result.update(source=source,source_qualification=qualification,source_details=details,
                  status='IMPACT_REVIEW_REQUIRED' if unmapped or result.get('unmapped_requirements') else 'IMPACT_ANALYZED',unmapped_changes=unmapped)
    return result


def impact_from_manifest(manifest,root):
    checked=verify_manifest(manifest,root)
    return _verified_impact('VERIFIED_MANIFEST',checked['qualification'],[r['path'] for r in checked['files']],
                            manifest.get('scenario'),checked)


def impact_from_git(project,before,after,scenario):
    from nr_ai_qa.regression_v2.change_source import git_diff
    actual=git_diff(project,before,after)
    return _verified_impact('GIT_DIFF','COMMITTED_DIFF_VERIFIED',[x['path'] for x in actual['changed_files']],scenario,actual)
