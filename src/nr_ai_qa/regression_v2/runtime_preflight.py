"""Hash an explicit allowlisted image-file set before/after a container workload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from nr_ai_qa.regression_v2.runtime_inventory import inventory_loaded_paths


def validate_paths(paths):
    if not isinstance(paths,list) or not paths or len(paths)>4096:raise ValueError('Invalid image path list')
    if any(not isinstance(name,str) for name in paths):raise ValueError('Invalid image path')
    if len(paths)!=len(set(paths)):raise ValueError('Duplicate image paths')
    for name in paths:
        allowed=(name.startswith('/usr/') or name.startswith('/lib/') or name.startswith('/lib64/') or name=='/etc/python3.12/sitecustomize.py')
        if (not isinstance(name,str) or '\x00' in name or not allowed or
            '..' in Path(name).parts or str(Path(name))!=name):raise ValueError('Image path outside allowlist')
    return paths


def validate_report(paths,before,after):
    paths=validate_paths(paths)
    def index(report):
        if report.get('status')!='LOADED_FILES_HASHED' or report.get('unresolved') or report.get('devices'):
            raise ValueError('Incomplete image inventory')
        rows=report.get('entries') or [];by={row.get('path'):row.get('sha256') for row in rows}
        actual=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if report.get('entries_sha256')!=actual:raise ValueError('Image inventory digest mismatch')
        if len(by)!=len(rows) or set(by)!=set(paths) or any(not re.fullmatch(r'[0-9a-f]{64}',str(x)) for x in by.values()):
            raise ValueError('Image inventory mismatch')
        return by
    try:a=index(before);b=index(after)
    except ValueError as exc:return {'status':'PROVENANCE_INCOMPLETE','reason':str(exc)}
    changed=sorted(p for p in paths if a[p]!=b[p])
    return {'status':'PROVENANCE_INCOMPLETE' if changed else 'IMAGE_FILES_HASH_BOUND','changed_paths':changed,
            'file_hashes':a if not changed else {}}


def run_image_preflight(project,run_root,stage,paths,deadline):
    """Run only the fixed preflight module; preserve container output and timeout."""
    from nr_ai_qa.ai.gpu_execution import GpuExecutor
    project,run_root=Path(project).resolve(),Path(run_root).resolve()
    if stage not in {'before','after'} or not run_root.is_relative_to(project/'reports/investigation'):
        raise ValueError('Preflight output outside permitted directory')
    validate_paths(paths)
    run_root.mkdir(parents=True,exist_ok=True)
    source=run_root/'image_paths.json';target=run_root/f'image_{stage}.json'
    if source.exists():
        if json.loads(source.read_text())!={'paths':paths}:raise ValueError('Preflight path list changed')
    else:
        with source.open('x') as stream:json.dump({'paths':paths},stream,sort_keys=True)
    if target.exists():raise ValueError('Preflight output already exists')
    log=run_root/f'image_{stage}.log';cid=run_root/f'image_{stage}.cid'
    command=['scripts/run_qa_container.sh','-m','nr_ai_qa.regression_v2.runtime_preflight',
             '--input',source.relative_to(project).as_posix(),'--output',target.relative_to(project).as_posix()]
    env={k:os.environ[k] for k in ('PATH','HOME','LANG','LC_ALL') if k in os.environ}
    env['NRQA_CONTAINER_CIDFILE']=str(cid)
    remaining=deadline-time.monotonic()
    if remaining<=0:raise TimeoutError('GPU_BUDGET_EXHAUSTED')
    with log.open('x') as stream:
        with subprocess.Popen(command,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as process:
            try:code=process.wait(timeout=remaining)
            except (subprocess.TimeoutExpired,KeyboardInterrupt):
                GpuExecutor._cancel(process,cid,stream,env);raise
    if code or not target.is_file():raise ValueError('Image preflight failed')
    return json.loads(target.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    base=(Path.cwd()/'reports').resolve()
    source=Path(args.input).resolve();target=Path(args.output).resolve()
    if not source.is_relative_to(base) or not target.is_relative_to(base):raise ValueError('Reports path required')
    paths=validate_paths(json.loads(source.read_text())['paths'])
    # Lexical allowlisting is insufficient when an image path is a symlink.
    for name in paths:
        validate_paths([str(Path(name).resolve(strict=True))])
    result=inventory_loaded_paths(paths)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({'status':result['status'],'files':len(result['entries']),'unresolved':len(result['unresolved'])}))
    return 0 if result['status']=='LOADED_FILES_HASHED' else 1


if __name__=='__main__':raise SystemExit(main())
