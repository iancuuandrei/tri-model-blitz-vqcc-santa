"""Produce a portable archive, check every entry, then rebuild the best
integrated KMB from source in an isolated temporary directory."""
import os,hashlib,sys,subprocess,tempfile,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
dest=arch/'invsqrt-div2-bridge.zip'
files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.md','.py','.sh','.cpp','.json')]
for q in ('integrated','after_div2','packed7','packed8','packed_late'):
    files.extend([p for p in (root/q).iterdir()if p.suffix in ('.kmx','.kmb','.json')])
files.extend([arch/'rethink_rate'/n for n in ('rate.py','seams.py','trits.py','outside.py','kernel.py','center.py','short_head.py',
    'handover.py','bridge12.py','witness.py','window.py','W12.npy','W.npy','bridge12.json','trits.json','envelope.npz')])
files.extend([arch/'direct'/n for n in ('rank.py','design.py')])
files.extend([arch/'paircost'/n for n in ('primitives.py','pairroute.py','correction.py','whole.py')])
files.extend([arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py','fold.py','fold.json')])
files.extend([arch/'next'/n for n in ('virtual.py','candidate.json','rounding.py','refit.json','atlas.npz','atlas.py','slack.cpp')])
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/n for n in ('LICENSE','NOTICE','output/stages.json','output/invsqrt.kmb','official_default.json')]
assert all(p.is_file()for p in files) and len(files)==len(set(files))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest={p.relative_to(arch).as_posix():sha(p) for p in sorted(files)}
assert 'div2_bridge/REPORT.md' in manifest and 'div2_bridge/results.json' in manifest
with tempfile.TemporaryDirectory(prefix='div2-check-') as name:
    scratch=Path(name)
    pending=scratch/dest.name
    with zipfile.ZipFile(pending,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in manifest:z.write(arch/path,path)
        z.writestr('manifest.sha256',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
    with zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
        z.extractall(scratch)
    for path,h in manifest.items():assert sha(scratch/path)==h
    work=scratch/'div2_bridge'
    env=dict(os.environ)
    env.pop('PYTHONPATH',None)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):env[k]='1'
    for args in [['receipts.py'],['packed.py','--point','-8','--sample','4096','--folder','recreated']]:
        subprocess.run([sys.executable,'-B']+args,cwd=work,env=env,check=True)
    for k in ['invsqrt.kmb','invsqrt.kmx','cost.json']:
        assert sha(work/'recreated'/k)==sha(work/'packed8'/k)
    assert sha(work/'results.json')==sha(root/'results.json')
    if dest.exists():
        with zipfile.ZipFile(dest)as z:assert z.read('manifest.sha256')==(scratch/'manifest.sha256').read_bytes()
    else:
        with dest.open('xb')as f:f.write(pending.read_bytes())
    print('files',len(files),'bytes',dest.stat().st_size,'SHA-256',sha(dest))

