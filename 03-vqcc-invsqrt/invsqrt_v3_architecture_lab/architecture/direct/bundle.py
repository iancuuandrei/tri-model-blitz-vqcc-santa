"""Create the portable checkpoint once, without the old correction table."""
from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
files=list(root.glob('*.py'))+[root/n for n in ('digits.cpp','prag.html','REPORT.md',
        'chosen.json','certificate.json','numeric.json','column_bound.json','column_domain.json',
        'codes.json','codes_with_slope.json','adaptive.json','adaptive_domain.json',
        'return_domain.json','recovery.json','operand_bound.json','roundtrip.json','results.json')]
for name in ['lean','combined43']:
    files.extend([root/name/n for n in ('cost.json','invsqrt.kmb','invsqrt.kmx','google1.json','vqk.log')])
files.extend([arch/'paircost'/n for n in ('primitives.py','pairroute.py')])
files.extend([arch/'new_linear'/n for n in ('screen.py','fit.py','pair.py','divider.py')])
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/'LICENSE',fusion/'NOTICE']
dest=arch/'invsqrt-direct.zip'
def key(p):return p.relative_to(arch).as_posix()
assert all(p.is_file() for p in files) and len(set(files))==len(files)
assert not any(p.name in ('candidate.json','refit.json') for p in files)
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    manifest={}
    for path in sorted(files):
        raw=path.read_bytes()
        manifest[key(path)]=hashlib.sha256(raw).hexdigest()
        z.writestr(key(path),raw)
    z.writestr('manifest.sha256',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for name,value in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==value
print(len(files),'files,',dest.stat().st_size,'bytes, SHA-256',hashlib.sha256(dest.read_bytes()).hexdigest())
