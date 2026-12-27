# SPDX-License-Identifier: Apache-2.0
"""Make a source-only archive and test it from a fresh isolated directory."""
from pathlib import Path
import hashlib,sys,os,json,subprocess,zipfile
R=Path(__file__).resolve().parents[1]
S=R/'src'; O=S/'output'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')
def pack(name,files):
    with zipfile.ZipFile(R/name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for key,p in sorted(files.items()):
            entry=zipfile.ZipInfo(key,(2026,12,26,0,0,0))
            entry.external_attr=(0o100755 if key.endswith('.sh') else 0o100644)<<16
            z.writestr(entry,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
def freeze(name,dest):
    archive=R/name
    folder=R/dest
    assert not folder.exists()
    products=['invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json']
    write(S/'expected.sha256',''.join(f'{sha(O/p)}  output/{p}\n' for p in products))
    selected={}
    for pattern in ['*.py','*.sh','*.cpp','*.ps1','LICENSE','NOTICE','LICENSES/*','vendor/*.py','README.md','METHOD.md','expected.sha256']:
        for p in S.glob(pattern):
            if p.suffix in ('.py','.cpp','.sh','.ps1'):
                assert b'SPDX-License-Identifier: Apache-2.0' in p.read_bytes()[:300],p
            selected[p.relative_to(S).as_posix()]=p
    write(S/'MANIFEST.sha256',''.join(f'{sha(p)}  {key}\n' for key,p in sorted(selected.items())))
    selected['MANIFEST.sha256']=S/'MANIFEST.sha256'
    pack(name,selected)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(n.endswith(('.kmb','.kmx','.json','.npy','.pkl','.so','.dll','.pyc')) for n in z.namelist())
        z.extractall(folder)
    env={k:v for k,v in os.environ.items() if not k.startswith('PYTHON') and not k.startswith('VQCC')}
    log=[]
    for args in (['rebuild.py','manifest'],['verify_logic.py'],['build.py','--folder','output'],['ledger.py','output'],['rebuild.py']):
        # Isolated mode hides user site, PYTHONPATH and the calling directory.
        cmd=[sys.executable,'-I','-B','-c',"import sys,runpy;sys.path.insert(0,'.');sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",*args]
        job=subprocess.run(cmd,cwd=folder,env=env,capture_output=True,text=True)
        log.append(dict(cmd=cmd,status=job.returncode,stdout=job.stdout,stderr=job.stderr))
        if job.returncode:print(job.stdout,job.stderr);job.check_returncode()
    eq={}
    for file in products:
        a,b=O/file,folder/'output'/file
        assert a.read_bytes()==b.read_bytes()
        eq[file]=dict(bytes=a.stat().st_size,sha256=sha(a),rebuild_sha256=sha(b))
    result=dict(source_sha256=sha(archive),files=len(selected),isolated=True,products=eq,runs=log)
    write(R/'logs'/(dest+'_rebuild.json'),json.dumps(result,indent=2)+'\n')
    print(name,result['source_sha256'],eq)
if __name__=='__main__':freeze(*sys.argv[1:])

