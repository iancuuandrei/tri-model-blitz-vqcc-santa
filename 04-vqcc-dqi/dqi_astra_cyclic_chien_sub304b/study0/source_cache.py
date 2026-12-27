# SPDX-License-Identifier: Apache-2.0
"""Load an immutable, hash-checked copy of the v12 compiler from its source archive.
This cache is scoped to the compiler's controller_work tree. Host tools, native
libraries, the verifier and the generated circuits are read normally.
"""
from pathlib import Path
import io, hashlib, importlib.util, importlib.abc, linecache, os, sys, zipfile, time
from functools import lru_cache

class Source(importlib.abc.Loader):
    def __init__(self,path,data):
        self.path=path
        self.data=data
    def exec_module(self,mod):
        filename=str(self.path)
        text=self.data.decode('utf-8')
        linecache.cache[filename]=(len(self.data),None,text.splitlines(True),filename)
        code=self.data
        if os.name=='nt' and 'relative_to(' in text:
            import ast
            from native_paths import PosixMembers
            code=ast.fix_missing_locations(PosixMembers().visit(ast.parse(text,filename)))
        exec(compile(code,filename,'exec'),mod.__dict__)

class Directory(importlib.abc.PathEntryFinder):
    def __init__(self,dir,files):
        self.dir=dir
        self.files=files
    def find_spec(self,fullname,target=None):
        p=self.dir/(fullname.rsplit('.',1)[-1]+'.py')
        if p in self.files:
            return importlib.util.spec_from_file_location(fullname,p,loader=Source(p,self.files[p]))
        return None

def activate(root):
    import numpy # import before adding the legacy subtrees to sys.path
    pack=Path(__file__).resolve().parent/'vendor/dqi_source.zip'
    source=pack.read_bytes()
    assert hashlib.sha256(source).hexdigest()=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
    prefix='dqi_source/src/controller_work/'
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        data={root/'controller_work'/k[len(prefix):]:z.read(k) for k in z.namelist() if k.startswith(prefix) and not k.endswith('/')}
    assert len(data)>250 and all('..' not in f.parts for f in data)
    dirs={p.parent for p in data}
    for path in dirs:
        if not (path/'__init__.py') in data:
            sys.path_importer_cache[str(path)]=Directory(path,data)
    old_resolve=Path.resolve
    real_resolve=lru_cache(None)(old_resolve)
    old_open=Path.open
    old_readtext=Path.read_text
    old_stat=Path.stat
    # Stat immutable in-memory ZIP members from the same bytes used for reads.
    import stat as perms
    def stats(p):return os.stat_result((perms.S_IFREG | 0o444,0,0,1,0,0,len(data[p]),0,0,0))
    def resolve(p,*args,**kw):
        if not args and not kw and (p in data or p in dirs):return p
        if not args and not kw and p.is_relative_to(root):return real_resolve(p)
        return old_resolve(p,*args,**kw)
    def openfile(p,mode='r',*args,**kw):
        if mode=='rb' and p in data:return io.BytesIO(data[p])
        return old_open(p,mode,*args,**kw)
    def readtext(p,*a,**kw):
        if not a and not kw and p in data:return data[p].decode()
        return old_readtext(p,*a,**kw)
    real_stats=lru_cache(None)(old_stat)
    def stat(p,*a,**kw):
        if p in data and not a and (not kw or kw=={'follow_symlinks':True}):return stats(p)
        if not a and not kw and p.is_relative_to(root):return real_stats(p)
        return old_stat(p,*a,**kw)
    def close():
        Path.resolve=old_resolve
        Path.open=old_open
        Path.read_text=old_readtext
        Path.stat=old_stat
    Path.resolve=resolve
    Path.read_text=readtext
    Path.open=openfile
    Path.stat=stat
    print('v12 immutable source cache',len(data),'members',flush=True)
    return close
