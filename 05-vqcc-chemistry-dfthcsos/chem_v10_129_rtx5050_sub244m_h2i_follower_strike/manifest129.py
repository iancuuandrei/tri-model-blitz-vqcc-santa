# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,sys
D=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=D/'SHA256SUMS.txt'
files=sorted((p for p in D.rglob('*') if p.is_file() and p!=dest),key=lambda p:p.as_posix())
if '--write' in sys.argv:
    dest.write_text(''.join(f'{digest(p)}  {p.relative_to(D).as_posix()}\n' for p in files),encoding='utf8')
expected={name:v for v,name in [s.split('  ',1) for s in dest.read_text(encoding='utf8').splitlines()]}
assert len(files)==len(expected)
for p in files:assert digest(p)==expected[p.relative_to(D).as_posix()],p
print(len(files),'hashes verified. Manifest SHA-256',digest(dest))
