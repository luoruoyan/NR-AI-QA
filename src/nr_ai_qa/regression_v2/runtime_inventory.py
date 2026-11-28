"""Content-bound runtime mounts; never follow symlinks outside the declared tree."""
import hashlib
import json
import os
import re
from pathlib import Path
import stat


def _file_hash(path):
    flags=os.O_RDONLY | getattr(os,'O_NOFOLLOW',0)
    fd=os.open(path,flags)
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):raise ValueError('Not a regular file')
        sha=hashlib.sha256()
        with os.fdopen(fd,'rb',closefd=False) as stream:
            while True:
                chunk=stream.read(1024*1024)
                if not chunk:break
                sha.update(chunk)
        after=os.fstat(fd)
        if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('Runtime file changed during hashing')
        return {'sha256':sha.hexdigest(),'size':before.st_size,'mode':stat.S_IMODE(before.st_mode)}
    finally:os.close(fd)


def tree_snapshot(root):
    root=Path(root).resolve()
    if not root.is_dir():raise ValueError('Runtime mount is absent')
    rows=[];external=[];total=0
    for current,dirs,files in os.walk(root,topdown=True,followlinks=False):
        current=Path(current);dirs.sort();files.sort()
        links=[name for name in dirs if (current/name).is_symlink()]
        dirs[:]=[name for name in dirs if name not in links]
        for name in sorted(files+links):
            path=current/name;rel=path.relative_to(root).as_posix()
            if path.is_symlink():
                target=os.readlink(path);resolved=path.resolve()
                if not resolved.is_relative_to(root) or not resolved.exists():external.append(rel)
                rows.append({'path':rel,'kind':'symlink','target':target})
            elif path.is_file():
                meta=_file_hash(path);total+=meta['size'];rows.append({'path':rel,'kind':'file',**meta})
            else:raise ValueError('Unsupported runtime filesystem entry: '+rel)
    if not rows:raise ValueError('Runtime mount is empty')
    encoded=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    return {'schema':'nrqa-runtime-tree-v1','status':'INCOMPLETE_EXTERNAL_SYMLINK' if external else 'TREE_HASHED',
            'file_count':sum(x['kind']=='file' for x in rows),'total_bytes':total,
            'external_symlinks':external,'entries_sha256':hashlib.sha256(encoded).hexdigest(),'entries':rows}


def verify_tree(root,snapshot):
    if snapshot.get('status')!='TREE_HASHED':return False
    try:return tree_snapshot(root)==snapshot
    except (ValueError,OSError):return False


def _verified_tree_summary(snapshot):
    if snapshot.get('schema')!='nrqa-runtime-tree-v1' or snapshot.get('status')!='TREE_HASHED' or snapshot.get('external_symlinks'):
        raise ValueError('Runtime tree is not complete')
    rows=snapshot.get('entries')
    if not isinstance(rows,list) or not rows:raise ValueError('Runtime inventory entries missing')
    paths=[x.get('path') for x in rows]
    if any(not isinstance(p,str) or not p or Path(p).is_absolute() or '..' in Path(p).parts for p in paths) or len(paths)!=len(set(paths)):
        raise ValueError('Invalid runtime inventory paths')
    actual=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if actual!=snapshot.get('entries_sha256'):raise ValueError('Runtime inventory digest mismatch')
    regular=[x for x in rows if x.get('kind')=='file']
    if (len(regular)!=snapshot.get('file_count') or sum(x.get('size',0) for x in regular)!=snapshot.get('total_bytes') or
        any(not isinstance(x.get('sha256'),str) or not re.fullmatch(r'[0-9a-f]{64}',x['sha256']) for x in regular)):
        raise ValueError('Runtime inventory summary mismatch')
    return {k:snapshot[k] for k in ('entries_sha256','file_count','total_bytes')}


def attach_mount_attestation(source,qa_snapshot,venv_snapshot):
    """Attach verified tree digests; loaded native libraries remain explicitly unverified."""
    qa=_verified_tree_summary(qa_snapshot);venv=_verified_tree_summary(venv_snapshot)
    return source | {'runtime_dependency_audit':{'qa_dependency_mount':'HASH_BOUND','venv_loaded_modules':'HASH_BOUND',
                      'loaded_native_libraries':'UNVERIFIED'},
                     'runtime_mounts':{'qa_dependency_mount':qa,'venv_loaded_modules':venv}}


def parse_proc_maps(text):
    paths=set()
    for line in text.splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)==6 and parts[5].startswith('/'):
            paths.add(parts[5])
    return sorted(paths)


def inventory_loaded_paths(paths):
    entries=[];unresolved=[];devices=[]
    for name in sorted(set(paths)):
        if isinstance(name,str) and re.fullmatch(r'/dev/(?:zero \(deleted\)|nvidia(?:[0-9]+|ctl|-uvm|-uvm-tools))',name):
            device_path='/dev/zero' if name=='/dev/zero (deleted)' else name
            try:
                info=os.stat(device_path)
                if not stat.S_ISCHR(info.st_mode):raise ValueError('Not a character device')
                major,minor=os.major(info.st_rdev),os.minor(info.st_rdev)
                if device_path=='/dev/zero' and (major,minor)!=(1,5):raise ValueError('Unexpected zero device')
                devices.append({'observed_path':name,'kind':'CHAR_DEVICE','major':major,'minor':minor})
            except (OSError,ValueError):unresolved.append(name)
            continue
        if not isinstance(name,str) or not name.startswith('/') or name.endswith(' (deleted)'):
            unresolved.append(str(name));continue
        try:
            resolved=Path(name).resolve(strict=True)
            if not resolved.is_file():raise ValueError('Not a file')
            meta=_file_hash(resolved)
            entries.append({'path':name,'resolved_path':str(resolved),**meta})
        except (OSError,ValueError):unresolved.append(name)
    encoded=json.dumps(entries,sort_keys=True,separators=(',',':')).encode()
    return {'schema':'nrqa-loaded-runtime-v1','status':'PROVENANCE_INCOMPLETE' if unresolved else 'LOADED_FILES_HASHED',
            'entries_sha256':hashlib.sha256(encoded).hexdigest(),'entries':entries,'devices':devices,'unresolved':unresolved}


def collect_loaded_runtime():
    """Capture actual mapped files and loaded Python modules in this process."""
    import sys
    mappings=parse_proc_maps(Path('/proc/self/maps').read_text())
    modules=[str(m.__file__) for m in list(sys.modules.values()) if getattr(m,'__file__',None)]
    report=inventory_loaded_paths(mappings+modules)
    report['python_version']=sys.version
    report['python_executable']=sys.executable
    report['process_id']=os.getpid()
    report['native_trace_requested']=os.environ.get('LD_DEBUG')=='libs,files'
    report['scope']='loaded files observed at collection time; does not prove execution-time pre-hash'
    return report


def parse_native_trace(text,pid):
    """Extract dynamic-loader paths for the actual Python process only."""
    if type(pid) is not int or pid<=0:raise ValueError('Invalid process ID')
    found=set();marker=False
    for line in text.splitlines():
        m=re.match(r'^\s*(\d+):\s*(.*)$',line)
        if not m or int(m.group(1))!=pid:continue
        content=m.group(2)
        if content.startswith('transferring control:') and 'python' in content.lower():marker=True
        if content.startswith('calling init:'):
            path=content[len('calling init:'):].strip()
            if path.startswith('/'):found.add(path)
        elif content.startswith('opening file='):
            path=content[len('opening file='):].split(' [',1)[0].strip()
            if path.startswith('/'):found.add(path)
    return {'status':'TRACE_OBSERVED' if marker and found else 'TRACE_INCOMPLETE',
            'process_id':pid,'paths':sorted(found),'control_marker_seen':marker,
            'scope':'glibc dynamic-loader libs/files trace for the workload Python PID'}


def bind_loaded(loaded,source,qa_snapshot,venv_snapshot,prehashed_image_files=None):
    """Bind observed bytes to pre-execution mount snapshots or explicit image-file hashes.

    This is a content check; provenance of the supplied pre-execution snapshots must
    be validated separately by the run's execution journal.
    """
    qa=_verified_tree_summary(qa_snapshot);venv=_verified_tree_summary(venv_snapshot)
    source_map={x['relative_path']:x['sha256'] for x in source.get('files',[])}
    qa_map={x['path']:x['sha256'] for x in qa_snapshot['entries'] if x['kind']=='file'}
    venv_map={x['path']:x['sha256'] for x in venv_snapshot['entries'] if x['kind']=='file'}
    image_map=prehashed_image_files or {}
    prefixes=[('/workspace/src/','source','src/'),('/qa-deps/','qa',''),
              ('/opt/nvidia/cuBB/pyaerial/.venv/lib/python3.12/site-packages/','venv',''),
              ('/opt/nvidia/cuBB/','source','sdk/aerial-cuda-accelerated-ran/')]
    by_kind={'source':source_map,'qa':qa_map,'venv':venv_map}
    bindings=[];unbound=[]
    for entry in loaded.get('entries',[]):
        path=entry.get('resolved_path','');expected=None;kind='IMAGE_FILE_NOT_PREHASHED'
        for prefix,key,relative in prefixes:
            if path.startswith(prefix):
                expected=by_kind[key].get(relative+path[len(prefix):]);kind='HASH_BOUND_MOUNT';break
        else:
            if path in image_map:expected=image_map[path];kind='HASH_BOUND_IMAGE_FILE'
        if expected is None or expected!=entry.get('sha256'):
            unbound.append({'path':path,'reason':'NO_PRE_EXECUTION_HASH' if expected is None else 'HASH_MISMATCH'})
        else:bindings.append({'path':path,'sha256':expected,'binding':kind})
    for path in loaded.get('unresolved',[]):unbound.append({'path':path,'reason':'UNRESOLVED_MAPPING'})
    if not loaded.get('entries'):unbound.append({'path':'','reason':'NO_LOADED_FILES'})
    counts={k:sum(1 for b in bindings if b['binding']==k) for k in ('HASH_BOUND_MOUNT','HASH_BOUND_IMAGE_FILE')}
    return {'status':'PROVENANCE_INCOMPLETE' if unbound else 'LOADED_FILES_BOUND','counts':counts,
            'bound':bindings,'unbound':unbound,'qa_tree_sha256':qa['entries_sha256'],'venv_tree_sha256':venv['entries_sha256']}
