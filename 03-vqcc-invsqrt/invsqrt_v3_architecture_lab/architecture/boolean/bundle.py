"""Build the portable source and KMB package and verify it after extraction."""
from pathlib import Path
import tempfile,hashlib,zipfile,subprocess,sys,os
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
direct=arch/'direct'
files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.md','.py','.cpp','.html','.json','.npz')]
for key in ['q36','q43','best','direct287','reuse']:
    files+=[root/key/n for n in ('cost.json','invsqrt.kmb','invsqrt.kmx','google1.json','vqk.log')]
files+=[arch/'implicit'/n for n in ('gates9.py','packed.py','model.py','blocks.py','tree.py','inverse.py','overlap.py',
                                  'overlap.cpp','certificate.json','onebit.json','domain9.json','tree.json')]
files+=[arch/'joint/gates.py']
files+=[direct/n for n in ('chosen.json','digits.cpp','rank.py','design.py','recurrence.py','support.py','close.py','results.json')]
files+=[arch/'paircost'/n for n in ('primitives.py','pairroute.py')]
files+=[arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py')]
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/'LICENSE',fusion/'NOTICE',fusion/'output/stages.json',fusion/'output/invsqrt.kmb']
assert all(p.is_file() for p in files) and len(set(files))==len(files)
assert not any(p.name in ('candidate.json','refit.json') for p in files)
manifest={p.relative_to(arch).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
dest=arch/'invsqrt-boolean.zip'
with tempfile.TemporaryDirectory(prefix='boolean-check-') as name:
    scratch=Path(name)
    pending=scratch/dest.name
    with zipfile.ZipFile(pending,'x',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for path in manifest:z.write(arch/path,path)
        z.writestr('manifest.sha256',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
    with zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
        z.extractall(scratch)
    for path,h in manifest.items():assert hashlib.sha256((scratch/path).read_bytes()).hexdigest()==h
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):env[k]='1'
    subprocess.run([sys.executable,'-B','verify.py'],cwd=scratch/'boolean',env=env,check=True)
    data=pending.read_bytes()
    if dest.exists():
        with zipfile.ZipFile(dest) as z:assert z.read('manifest.sha256')==(scratch/'manifest.sha256').read_bytes()
    else:
        with dest.open('xb') as f:f.write(data)
print(len(files),'files,',dest.stat().st_size,'bytes, SHA-256',hashlib.sha256(dest.read_bytes()).hexdigest())

