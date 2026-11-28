"""Persist actual subprocess exit and evidence hashes before host checkpointing."""
import hashlib
import json
import os
from pathlib import Path
import re


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _validate_context(context):
    fields={'run_id','change_sha256','plan_sha256','oracle_sha256','model_sha256','probe_sha256','image_preflight_sha256','sdk_commit'}
    if set(context)!=fields or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',str(context.get('run_id',''))):
        raise ValueError('Invalid journal context')
    for field in fields-{'run_id','sdk_commit'}:
        if not re.fullmatch(r'[0-9a-f]{64}',str(context[field])):raise ValueError('Invalid journal digest')
    if not re.fullmatch(r'[0-9a-f]{40}',str(context['sdk_commit'])):raise ValueError('Invalid SDK commit')


def _artifact_hashes(folder,cases):
    rows=json.loads((folder/'results.json').read_text())
    if not isinstance(rows,list) or [r.get('case_id') for r in rows]!=list(cases):raise ValueError('Result case IDs mismatch')
    names={'runtime_loaded.json','runtime_trace.json'}
    for row in rows:
        evidence=row.get('evidence_path');arrays=(row.get('actual_result') or {}).get('array_evidence')
        if not isinstance(evidence,str) or not isinstance(arrays,str):raise ValueError('Raw case evidence missing')
        names.update((evidence,arrays))
    result={}
    for name in sorted(names):
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or not path.is_file():raise ValueError('Invalid evidence path')
        result[name]=_hash(path)
    return result


def write_exit_journal(folder,context,process_info,cases):
    folder=Path(folder).resolve();_validate_context(context)
    if (not isinstance(cases,dict) or not cases or process_info.get('returncode') not in {0,1,2} or
        not isinstance(process_info.get('argv'),list) or not all(isinstance(x,str) for x in process_info['argv'])):
        raise ValueError('Incomplete process evidence')
    log=folder/'container.log';results=folder/'results.json'
    if not log.is_file() or not results.is_file():raise ValueError('Missing process artifacts')
    record={'schema':'nrqa-exit-journal-v1','context':context,'returncode':process_info['returncode'],
            'argv_sha256':_canonical(process_info['argv']),'cases_sha256':_canonical(cases),
            'case_ids':list(cases),'log_sha256':_hash(log),'results_sha256':_hash(results),
            'artifact_sha256':_artifact_hashes(folder,cases)}
    target=folder/'process_exit.json'
    with target.open('x') as stream:
        json.dump(record,stream,sort_keys=True,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return target


def verify_exit_journal(folder,context,cases,expected_argv):
    folder=Path(folder).resolve()
    try:
        _validate_context(context);record=json.loads((folder/'process_exit.json').read_text())
        if (record.get('schema')!='nrqa-exit-journal-v1' or record.get('context')!=context or
            record.get('returncode') not in {0,1,2} or record.get('argv_sha256')!=_canonical(expected_argv) or
            record.get('cases_sha256')!=_canonical(cases) or record.get('case_ids')!=list(cases) or
            record.get('log_sha256')!=_hash(folder/'container.log') or
            record.get('results_sha256')!=_hash(folder/'results.json') or
            record.get('artifact_sha256')!=_artifact_hashes(folder,cases)):
            raise ValueError('Exit journal binding mismatch')
        return {'status':'EXIT_JOURNAL_VALID','returncode':record['returncode']}
    except (OSError,ValueError,TypeError,KeyError):
        return {'status':'NEEDS_MANUAL_REVIEW'}
