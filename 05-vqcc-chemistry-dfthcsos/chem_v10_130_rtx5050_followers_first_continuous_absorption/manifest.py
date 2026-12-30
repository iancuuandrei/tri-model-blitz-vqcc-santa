# SPDX-License-Identifier: Apache-2.0
"""Deterministic SHA-256 inventory, excluding the list itself."""
from pathlib import Path
import sys,hashlib
root=Path(__file__).resolve().parent
dest=root/'SHA256SUMS.txt'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=sorted((p for p in root.rglob('*') if p.is_file() and p!=dest),key=lambda p:p.relative_to(root).as_posix())
assert all(p.resolve().is_relative_to(root) for p in files)
text=''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in files)
if '--verify' in sys.argv:
    assert text==dest.read_text(encoding='utf8')
    print('Verified',len(files),'artifacts',sha(dest))
else:
    dest.write_text(text,encoding='utf8',newline='\n')
    print('Wrote',len(files),'artifacts',sha(dest))

