"""Package the new coordinate and check it in an isolated directory."""
from pathlib import Path
import tempfile,hashlib,zipfile,subprocess,sys,os
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.md','.py','.bin','.json')]
files+=[arch/'direct'/n for n in ('chosen.json','rank.py','design.py','recurrence.py','support.py','close.py')]
files+=[arch/'paircost'/n for n in ('primitives.py','pairroute.py')]
files+=[arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py')]
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/n for n in ('LICENSE','NOTICE','output/stages.json','output/invsqrt.kmb','official_default.json')]
for name in ('grid_digits','grid_pade','grid_terminal','grid_center'):
    files+=[arch/name/'REPORT.md']+list((arch/name).glob('*.json'))
files+=[arch/'grid_pade'/n for n in ('fit_pade_models.py','reversible_bench.py')]
assert all(p.is_file() for p in files) and len(set(files))==len(files)
assert (root/'REPORT.md') in files and (root/'tables.json') in files
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest={p.relative_to(arch).as_posix():digest(p) for p in sorted(files)}
dest=arch/'invsqrt-grid.zip'
with tempfile.TemporaryDirectory(prefix='invsqrt-grid-check-') as name:
    scratch=Path(name)
    pending=scratch/dest.name
    with zipfile.ZipFile(pending,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in manifest:z.write(arch/path,path)
        z.writestr('manifest.sha256',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
    with zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
        z.extractall(scratch)
    for path,h in manifest.items():assert digest(scratch/path)==h
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):env[k]='1'
    for tool in ('verify.py','recheck.py'):
        subprocess.run([sys.executable,'-B',tool],cwd=scratch/'grid',env=env,check=True)
    assert (scratch/'grid/pade.json').read_bytes()==(root/'pade.json').read_bytes()
    if dest.exists():
        with zipfile.ZipFile(dest) as z:assert z.read('manifest.sha256')==(scratch/'manifest.sha256').read_bytes()
    else:
        with dest.open('xb') as f:f.write(pending.read_bytes())
print(len(files),'files,',dest.stat().st_size,'bytes, SHA-256',digest(dest))
