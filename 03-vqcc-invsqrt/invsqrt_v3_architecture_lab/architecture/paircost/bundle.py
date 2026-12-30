"""Portable checkpoint. Run from the working tree or an extracted checkpoint."""
from pathlib import Path
import hashlib,zipfile,sys,json
root=Path(__file__).resolve().parent
arch=root.parent
fusion=arch/'chair/fusion36'
names=('q36','q54','q71','q76')
files=list(root.glob('*.py'))+[root/n for n in ('costuri.html','REPORT.md','bounds.json','roundtrip.json','results.json')]
for name in names:
    files.extend([root/name/n for n in ('cost.json','invsqrt.kmb','invsqrt.kmx','block.json','google1.json','vqk.log')])
files.extend([arch/'next'/n for n in ('virtual.py','rounding.py','candidate.json','refit.json')])
files.extend([arch/'new_linear'/n for n in ('screen.py','fit.py','fold.py','pair.py','divider.py')])
files+=list(fusion.glob('*.py'))+list((fusion/'vendor').glob('*.py'))
files+=[p for p in (fusion/'LICENSES').rglob('*') if p.is_file()]
files+=[fusion/'LICENSE',fusion/'NOTICE']
zipname=arch/'invsqrt-paircost.zip'
def key(p):return p.relative_to(arch).as_posix()
with zipfile.ZipFile(zipname,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    manifest={}
    for path in sorted(files):
        raw=path.read_bytes()
        manifest[key(path)]=hashlib.sha256(raw).hexdigest()
        z.writestr(key(path),raw)
    z.writestr('manifest.sha256',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
with zipfile.ZipFile(zipname) as z:
    assert z.testzip() is None
    for name,value in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==value
print('Packaged',len(manifest),'files,',zipname.stat().st_size,'bytes, SHA-256',hashlib.sha256(zipname.read_bytes()).hexdigest())

