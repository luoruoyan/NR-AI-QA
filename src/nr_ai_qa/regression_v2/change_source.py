"""Read actual committed Git differences without creating or modifying a repository."""
import ast
import hashlib
from pathlib import Path
import re
import subprocess


def git_diff(project,before,after):
    project=Path(project).resolve()
    if not all(re.fullmatch(r'[0-9a-f]{40}',x) for x in (before,after)):
        raise ValueError('Full commit hashes required')
    def git(*args,check=True):
        try:return subprocess.run(['git','-C',str(project),*args],capture_output=True,check=check)
        except (subprocess.CalledProcessError,OSError) as exc:raise ValueError('Git source unavailable or invalid') from exc
    root=git('rev-parse','--show-toplevel').stdout.decode().strip()
    if Path(root).resolve()!=project:raise ValueError('Not a project Git root')
    for commit in (before,after):
        resolved=git('rev-parse','--verify',commit+'^{commit}').stdout.decode().strip()
        if resolved!=commit:raise ValueError('Commit mismatch')
    raw=git('diff','--no-ext-diff','--no-renames','--name-only','-z',before,after,'--').stdout
    paths=raw.decode('utf-8').split('\0')
    rows=[];changed_symbols={}
    for path in filter(None,paths):
        if Path(path).is_absolute() or '..' in Path(path).parts:raise ValueError('Unsafe Git path')
        hashes=[];contents=[]
        for commit in (before,after):
            result=git('show',f'{commit}:{path}',check=False)
            hashes.append(hashlib.sha256(result.stdout).hexdigest() if result.returncode==0 else None)
            contents.append(result.stdout if result.returncode==0 else b'')
        if hashes==[None,None]:raise ValueError('Unable to read Git objects')
        rows.append({'path':path,'before_sha256':hashes[0],'after_sha256':hashes[1]})
        if path.endswith('.py'):
            symbols=[]
            for content in contents:
                try:
                    tree=ast.parse(content.decode('utf-8'))
                    symbols.append({n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))})
                except (UnicodeError,SyntaxError,ValueError):symbols.append({})
            names=set(symbols[0])|set(symbols[1])
            changed_symbols[path]=sorted(n for n in names if symbols[0].get(n)!=symbols[1].get(n))
    raw_diff=git('diff','--no-ext-diff','--no-renames','--binary',before,after,'--').stdout
    return {'source':'GIT_DIFF','before_commit':before,'after_commit':after,'changed_files':rows,
            'diff_sha256':hashlib.sha256(raw_diff).hexdigest(),'changed_symbols':changed_symbols}
