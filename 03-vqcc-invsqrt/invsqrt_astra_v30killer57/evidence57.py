# SPDX-License-Identifier: Apache-2.0
"""Package receipts, check for broken report links and verify the distribution."""
from package57 import root,sha,write,manifest
import re, json, zipfile
paths=[root/name for name in ('REPORT.md','EXPERIMENTS.md','verify57.py','verification.json')]
for d in ['src/output','direct/lean','dd/balanced','direct/output','dd/output','receipts']:
    paths.extend(p for p in (root/d).iterdir() if p.is_file() and p.stat().st_size and p.suffix in ('.kmx','.kmb','.json','.log','.txt'))
paths+=[root/'dd/tmp/calibrationB6.json']
paths=sorted(set(paths))
assert [p.relative_to(root).as_posix() for p in paths if p.suffix=='.kmb']==['src/output/invsqrt.kmb']
assert len(list(root.rglob('*.kmb')))==1
for d in ('direct/lean','dd/balanced'):
    receipt=json.loads((root/d/'vqk.json').read_bytes())
    name='dd' if d.startswith('dd') else 'direct'
    assert receipt['circuit_sha256'] in (root/'receipts'/(name+'_rebuild.log')).read_text()
assert (root/'src/output/invsqrt.kmb').stat().st_size==197752
for p in paths:
    if p.suffix=='.json':json.loads(p.read_bytes())
write(root/'evidence.zip',{p.relative_to(root).as_posix():p for p in paths})
for f in re.findall(r'\]\(([^)]+)\)',(root/'REPORT.md').read_text(encoding='utf-8')):
    assert (root/f).is_file(),f
for name in ['experiments.zip','source.zip','evidence.zip']:
    with zipfile.ZipFile(root/name) as z:
        assert z.testzip() is None
        members=z.namelist()
        assert len(set(members))==len(members)
        if name!='evidence.zip':assert not any(f.endswith(('.kmb','.kmx','.npy','.npz','.dll','.pyc')) for f in members)
        for f in members:
            src=(root/'src'/f if name=='source.zip' else root/f)
            assert src.read_bytes()==z.read(f),src
files=[root/name for name in ('source.zip','evidence.zip','experiments.zip','REPORT.md','verification.json','verify57.py','EXPERIMENTS.md','src/output/invsqrt.kmb','src/output/invsqrt.kmx','src/output/parent.kmx','src/output/stages.json')]
(root/'SHA256SUMS.txt').write_text(manifest(files,root),newline='\n')
print((root/'SHA256SUMS.txt').read_text())
