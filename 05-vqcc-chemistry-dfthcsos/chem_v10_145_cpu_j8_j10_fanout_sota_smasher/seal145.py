# SPDX-License-Identifier: Apache-2.0
"""Final file closure and parity checks. Run after all writer processes finish."""
from core145 import *
z=json.loads((W/'results.json').read_text())
assert len(z['smoke'])==2
primary={f['J'] for f in z['families'] if f['gauge']['base']==main}
assert primary==set(range(5,11))
assert set(f['gauge']['base'] for f in z['families'])==set(sources)
assert len(z['prices'])==72 and len({(p['J'],p['L'],p['shape']) for p in z['prices']})==72
assert sum('followers/' in name for name in z['receipts'])==72
assert sum('leaders/' in name for name in z['receipts'])==12
assert all(sha(k)==v for k,v in z['inputs'].items())
files=sorted(p for p in W.rglob('*') if p.is_file() and '_tmp' not in p.parts and p.name!='SHA256SUMS.txt')
assert {p.with_suffix('.json').relative_to(W).as_posix() for p in files if p.suffix=='.kmb'}==set(z['receipts'])
manifest=W/'SHA256SUMS.txt'
manifest.write_bytes(''.join(f'{sha(p)}  {p.relative_to(W).as_posix()}\n' for p in files).encode('utf-8'))
for line in manifest.read_text(encoding='utf8').splitlines():
    digest,name=line.split('  ',1)
    assert sha(W/name)==digest
print('Files',len(files),'manifest SHA-256',sha(manifest),'peak',peak())

