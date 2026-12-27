# SPDX-License-Identifier: Apache-2.0
"""Create a deterministic code-only archive, then rebuild from a fresh extraction."""
from pathlib import Path
import hashlib,sys,os,json,zipfile,subprocess,tempfile
root=Path(__file__).resolve().parent
profiles='cr8n dd8n cr8u dd8u cr9 dd9 cr9p cr10n dd10n cr10u dd10u cr6q34 cr6q35 test23'.split()
extra='cr9n dd9n'.split()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(p,files):
    with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in sorted(set(files)):
            assert f.is_relative_to(root) and f.is_file()
            n=f.relative_to(root).as_posix()
            t=zipfile.ZipInfo(n,(2026,12,26,0,0,0));t.compress_type=zipfile.ZIP_DEFLATED
            t.external_attr=0o100644<<16
            z.writestr(t,f.read_bytes())
def source():
    fs=[f for f in root.glob('*.py') if f.name not in ['certificate.py','results.py','report.py','finalize.py']]
    fs+=[root/x for x in ['BUILD.md','NOTICE','LICENSE','check.sh','sieve.cpp','care.cpp']]
    fs+=[f for f in (root/'vendor').iterdir() if f.suffix in ('.py','.json') and f.name not in ('imodel.py','invsqrt_fk_minand_sb.py')]
    fs.extend(f for f in (root/'LICENSES').rglob('*') if f.is_file())
    fs+=[root/'analysis'/(x+'.json') for x in profiles+extra+['decisions','w23_nested','wrap']]
    pack(root/'source.zip',fs)
def rebuild(tags):
    dst=Path(tempfile.mkdtemp(dir=root/'tmp',prefix='clean_'))
    sourcepath=root/'source.zip'
    with zipfile.ZipFile(sourcepath) as z:
        assert all(not x.endswith(('.dll','.kmb','.kmx','.npz','.npy','.exe')) for x in z.namelist())
        assert all((dst/x).resolve().is_relative_to(dst) for x in z.namelist())
        z.extractall(dst)
    (dst/'tmp').mkdir()
    receipt={'archive':sha(sourcepath),'checks':{}}
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TEMP=str(dst/'tmp'),TMP=str(dst/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    for name in tags:
        subprocess.run([sys.executable,'-B','-u','build.py',name],cwd=dst,env=env,check=True)
        proof={}
        for fn in ['parent.kmx','invsqrt.kmx','invsqrt.kmb','build.json']:
            assert (dst/name/fn).read_bytes()==(root/name/fn).read_bytes(),(name,fn)
            proof[fn]=sha(dst/name/fn)
        receipt['checks'][name]=proof
        (root/'rebuild.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('identical',name,proof,flush=True)
if __name__=='__main__':
    (root/'tmp').mkdir(exist_ok=True)
    source()
    rebuild(sys.argv[1:] or ['cr8n'])
