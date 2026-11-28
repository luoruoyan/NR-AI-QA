"""Normalize only verifiable snapshot or committed Git changes into impact input."""
from pathlib import Path
import re
import subprocess
from nr_ai_qa.regression_v2.impact import impact_from_manifest,impact_from_git
from nr_ai_qa.regression_v2.policy import CATEGORIES

DEFAULT_CATEGORIES={'noise':'CONFIG_CHANGE','bg':'PHY_COMPONENT_CHANGE','harness':'HARNESS_CHANGE','oracle':'ORACLE_CHANGE'}


def normalize_manifest(manifest,project):
    allowed={'change_id','source_type','scenario','version_bindings','files','change_categories','changed_symbols','scenario_provenance'}
    cid=manifest.get('change_id')
    if set(manifest)-allowed or not isinstance(cid,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',cid):
        raise ValueError('Invalid manifest envelope')
    declaration=manifest.get('scenario_provenance','UNVERIFIED_CHANGE_HISTORY')
    if declaration not in {'SYNTHETIC_FIXTURE','UNVERIFIED_CHANGE_HISTORY'}:
        raise ValueError('Snapshot hashes alone cannot establish a product change')
    categories=manifest.get('change_categories',[DEFAULT_CATEGORIES.get(manifest.get('scenario'))])
    if (not isinstance(categories,list) or not categories or not all(isinstance(x,str) for x in categories) or
        len(categories)!=len(set(categories)) or not set(categories)<=CATEGORIES):raise ValueError('Invalid change categories')
    result=impact_from_manifest(manifest,project)
    if result['status']!='IMPACT_ANALYZED':raise ValueError('IMPACT_REVIEW_REQUIRED')
    return {'change_id':cid,'source':'VERIFIED_MANIFEST','scenario':manifest['scenario'],
            'changed_paths':[r['path'] for r in manifest['files']],
            'source_qualification':'SNAPSHOT_VERIFIED','source_details':result['source_details'],
            'scenario_provenance':declaration,
            'change_categories':categories,
            'version_binding_scope':'Local snapshots only; product repair is not established.'},result


def normalize_git(project,before,after,scenario,*,execution_root=None):
    project=Path(project).resolve()
    impact=impact_from_git(project,before,after,scenario)
    if impact['status']!='IMPACT_ANALYZED':raise ValueError('IMPACT_REVIEW_REQUIRED')
    if execution_root is not None:
        if project!=Path(execution_root).resolve():raise ValueError('GIT_ROOT_UNAVAILABLE: diff is not from execution project')
        head=subprocess.run(['git','-C',str(project),'rev-parse','HEAD'],check=True,capture_output=True,text=True).stdout.strip()
        dirty=subprocess.run(['git','-C',str(project),'status','--porcelain'],check=True,capture_output=True,text=True).stdout
        if head!=after or dirty.strip():raise ValueError('Execution checkout must match clean head commit')
    actual=impact['source_details']
    return {'change_id':f'GIT-{before[:8]}-{after[:8]}','source':'GIT_DIFF','scenario':scenario,
            'changed_paths':[r['path'] for r in actual['changed_files']],
            'change_categories':[DEFAULT_CATEGORIES[scenario]],'category_source':'ENGINEERING_INFERENCE',
            'source_qualification':'COMMITTED_DIFF_VERIFIED','source_details':actual},impact
