"""Automate a pinned official SDK API probe; no credentials enter the container."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from nr_ai_qa.ai.gpu_execution import GpuExecutor
from nr_ai_qa.coverage_v2.evidence import canonical_sha256
from nr_ai_qa.coverage_v2.reporting import write_json
from nr_ai_qa.qa.pusch_oracle import validate_case

COMMIT = '4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_probe(project, run_root, round_id, cases, model_sha, deadline):
    project, run_root = Path(project).resolve(), Path(run_root).resolve()
    if not any(run_root.is_relative_to(project/'reports'/name) for name in ('coverage_v2','investigation')):
        raise ValueError('Probe output outside approved project report directories')
    folder = run_root/'rounds'/round_id
    folder.mkdir(parents=True, exist_ok=True)
    canonical = [validate_case(c).model_dump(mode='json') for c in cases]
    if len({c['case_id'] for c in canonical}) != len(canonical):
        raise ValueError('Duplicate case ID')
    # Deduplicate only the SDK API's actual inputs; retain all case-hash bindings.
    unique, bindings = {}, []
    for c in canonical:
        key = (c['mcs'],c['num_prbs'],c['tb_size'],c['num_symbols'],c['dmrs_config']['symbol'])
        unique.setdefault(key,c)
        bindings.append({'case_id':c['case_id'], 'input_sha256':canonical_sha256(c),
                         'probe_case_id':unique[key]['case_id'], 'model_sha256':model_sha,
                         'sdk_commit':COMMIT})
    inputs, raw, log, cid = (folder/'probe_inputs.json',folder/'sdk_probe_raw.json',
                             folder/'sdk_probe_container.log',folder/'probe.cid')
    write_json(inputs,list(unique.values()))
    argv = ['scripts/run_qa_container.sh','-m','nr_ai_qa.coverage_v2.sdk_probe',
            '--input',inputs.relative_to(project).as_posix(), '--output',raw.relative_to(project).as_posix()]
    env = {k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ}
    env['NRQA_CONTAINER_CIDFILE'] = str(cid)
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('GPU budget exhausted before SDK probe')
    started=time.monotonic()
    with log.open('w') as stream:
        with subprocess.Popen(argv,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            try:
                rc=process.wait(timeout=remaining)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                GpuExecutor._cancel(process,cid,stream,env)
                raise
    if rc or not raw.is_file():
        raise RuntimeError('SDK probe container failed')
    outputs = json.loads(raw.read_text())
    by_id = {x['case_id']:x for x in outputs}
    if len(by_id)!=len(unique) or set(by_id)!={c['case_id'] for c in unique.values()}:
        raise ValueError('SDK probe output missing or duplicated')
    for c in unique.values():
        if by_id[c['case_id']].get('input_sha256') != canonical_sha256(c):
            raise ValueError('SDK probe input hash mismatch')
    results=[]
    for b in bindings:
        o=by_id[b['probe_case_id']]
        if not all(type(o.get(k)) is int for k in ('sdk_qm','sdk_rate_numerator','sdk_tbs')):
            raise ValueError('SDK probe output schema invalid')
        results.append(o | {'case_id':b['case_id'],'input_sha256':b['input_sha256'],
                            'probe_case_id':b['probe_case_id'],'model_sha256':model_sha,'sdk_commit':COMMIT})
    result_file=folder/'sdk_probe_results.json'
    write_json(result_file,results)
    manifest={'probe_request_id':round_id, 'model_sha256':model_sha, 'sdk_commit':COMMIT,
              'exit_code':rc,'input_sha256':sha(inputs),'raw_output_sha256':sha(raw),
              'duration_seconds':round(time.monotonic()-started,6),
              'result_sha256':sha(result_file),'container_log_sha256':sha(log),
              'container_log':log.relative_to(project).as_posix(), 'bindings':bindings,
              'source':'separate pinned SDK API invocation; not receiver internal output'}
    write_json(folder/'sdk_probe_manifest.json',manifest)
    return results,manifest


def verify_probe(folder, model_sha, cases):
    folder=Path(folder)
    manifest=json.loads((folder/'sdk_probe_manifest.json').read_text())
    if manifest.get('model_sha256')!=model_sha or manifest.get('sdk_commit')!=COMMIT or manifest.get('exit_code')!=0:
        raise ValueError('Probe provenance mismatch')
    for name,key in [('probe_inputs.json','input_sha256'),('sdk_probe_raw.json','raw_output_sha256'),
                     ('sdk_probe_results.json','result_sha256'),('sdk_probe_container.log','container_log_sha256')]:
        if sha(folder/name)!=manifest.get(key):
            raise ValueError('Probe artifact hash mismatch')
    result={x['case_id']:x for x in json.loads((folder/'sdk_probe_results.json').read_text())}
    raw_rows={x['case_id']:x for x in json.loads((folder/'sdk_probe_raw.json').read_text())}
    inputs={x['case_id']:x for x in json.loads((folder/'probe_inputs.json').read_text())}
    if len(result) != len(cases) or len(raw_rows) != len(inputs):
        raise ValueError('Probe result cardinality mismatch')
    for case in cases:
        row=result.get(case['case_id'])
        if not row or row.get('input_sha256')!=canonical_sha256(case) or row.get('model_sha256')!=model_sha or row.get('sdk_commit')!=COMMIT:
            raise ValueError('Probe case binding mismatch')
        source=inputs.get(row.get('probe_case_id')); raw=raw_rows.get(row.get('probe_case_id'))
        if not source or not raw or raw.get('input_sha256') != canonical_sha256(source):
            raise ValueError('Probe raw input binding mismatch')
        def api_parameters(c):
            return (c['mcs'],c['num_prbs'],c['tb_size'],c['num_symbols'],c['dmrs_config']['symbol'])
        if api_parameters(case)!=api_parameters(source) or any(row.get(k)!=raw.get(k) for k in ('sdk_qm','sdk_rate_numerator','sdk_tbs')):
            raise ValueError('Probe deduplication binding mismatch')
    return result
