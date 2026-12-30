"""Create a checked offline archive, preserving the verified control binary."""
from pathlib import Path
import tempfile,hashlib,zipfile,subprocess,sys,os
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
dry='--check' in sys.argv
files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.md','.py','.npz','.json','.npy')
       and p.name not in ('test_inputs.npy','quick.json','screen.json')]
files+=[arch/'direct'/n for n in ('rank.py','design.py')]
files+=[arch/'paircost'/n for n in ('primitives.py','pairroute.py','correction.py','whole.py')]
files+=[arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py','fold.py','fold.json')]
files+=[arch/'next'/n for n in ('virtual.py','candidate.json','rounding.py','refit.json','atlas.npz','atlas.py','slack.cpp')]
files+=[arch/'neon_width/proto_stages1to9_q35_postpass.json']
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/n for n in ('LICENSE','NOTICE','output/stages.json','output/invsqrt.kmb','official_default.json','official_A.json','official_B.json')]
for name in ('rethink_width','rethink_readout'):
    files+=[arch/name/'REPORT.md']+list((arch/name).glob('*.json'))
assert all(p.is_file()for p in files) and len(set(files))==len(files)
assert dry or (root/'REPORT.md') in files
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest={p.relative_to(arch).as_posix():digest(p) for p in sorted(files)}
dest=arch/'invsqrt-rethink.zip'
with tempfile.TemporaryDirectory(prefix='invsqrt-rethink-check-') as name:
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
    def test(args):
        job=subprocess.run([sys.executable,'-B']+args,cwd=scratch/'rethink_rate',env=env,capture_output=True)
        if job.returncode:
            print(job.stderr.decode('utf-8','replace')[-1600:])
            job.check_returncode()
        print('ok',args[0],flush=True)
    test(['summary.py'])
    for k in ['results.json']:
        assert (scratch/'rethink_rate'/k).read_bytes()==(root/k).read_bytes()
    test(['-c','import bridge12, stream, replay35, mixed, rank12, remainder, sweep; assert bridge12.price(36)["total"]==14.5; assert bridge12.price(35)["total"]==15'])
    test(['fuse.py','--quick'])
    test(['replay35.py','--quick'])
    test(['mixed.py','--quick'])
    test(['stream.py'])
    assert (scratch/'rethink_rate/stream.json').read_bytes()==(root/'stream.json').read_bytes()
    if not dry:
        if dest.exists():
            with zipfile.ZipFile(dest) as z:assert z.read('manifest.sha256')==(scratch/'manifest.sha256').read_bytes()
        else:
            with dest.open('xb') as f:f.write(pending.read_bytes())
        print(len(files),'files,',dest.stat().st_size,'bytes, SHA-256',digest(dest))

