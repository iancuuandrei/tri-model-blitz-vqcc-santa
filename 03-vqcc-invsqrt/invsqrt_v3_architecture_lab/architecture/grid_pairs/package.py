"""Create and replay the self-contained experiment in a fresh directory."""
from pathlib import Path
import tempfile,hashlib,zipfile,subprocess,sys,os
from rebuild import sha
here=Path(__file__).resolve().parent
arch=here.parent
fusion=arch/'chair/fusion36'
grid=arch/'grid'
def files():
    src=[p for p in here.iterdir() if p.suffix in ('.md','.py','.cpp','.json','.kmb') and p.is_file()]
    src+=[here/name for name in ('audit.csv','initial.csv')]
    src+=list(grid.glob('*.py'))+[grid/name for name in ('controllers.bin','mid.json','peel.json','extension3.json','check_mid.json','tables.json')]
    src+=[arch/'direct'/n for n in ('chosen.json','rank.py','design.py','recurrence.py','support.py','close.py')]
    src+=[arch/'paircost'/n for n in ('primitives.py','pairroute.py')]
    src+=[arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py')]
    src+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
    src+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
    src+=[fusion/n for n in ('LICENSE','NOTICE','output/stages.json','output/invsqrt.kmb','official_default.json')]
    assert all(p.is_file() for p in src) and len(set(src))==len(src)
    return sorted(src)
def build(quick=True):
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    dest=arch/'invsqrt-grid-pairs.zip'
    with tempfile.TemporaryDirectory(prefix='verify-invsqrt-pairs-') as name:
        work=Path(name)
        src=files()
        checks={p.relative_to(arch).as_posix():sha(p) for p in src}
        assert 'grid_pairs/REPORT.md' in checks
        path=work/dest.name
        with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for n in checks:z.write(arch/n,n)
            z.writestr('manifest.sha256',''.join(f'{v}  {n}\n'for n,v in checks.items()))
        print('packed',len(src),path.stat().st_size,flush=True)
        with zipfile.ZipFile(path) as z:z.extractall(work)
        for n,v in checks.items():assert sha(work/n)==v
        print('verified manifest',flush=True)
        subprocess.run([sys.executable,'-B','rebuild.py']+(['--quick']if quick else []),
            cwd=work/'grid_pairs',check=True,env=env)
        if dest.exists():
            with zipfile.ZipFile(dest) as z:assert z.read('manifest.sha256')==(work/'manifest.sha256').read_bytes()
        else:
            with dest.open('xb') as f, path.open('rb') as s:
                for chunk in iter(lambda:s.read(1<<20),b''):f.write(chunk)
    print('packaged',dest.stat().st_size,sha(dest))
if __name__=='__main__':build('--full' not in sys.argv)
