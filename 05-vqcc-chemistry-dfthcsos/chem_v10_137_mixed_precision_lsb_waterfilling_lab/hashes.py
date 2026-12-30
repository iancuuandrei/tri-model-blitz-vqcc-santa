# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
def sha(f):
    with open(f,'rb') as i:return hashlib.file_digest(i,'sha256').hexdigest()
dest=root/'SHA256SUMS.txt'
files=sorted(p for p in root.rglob('*') if p.is_file() and p!=dest)
dest.write_text(''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in files),encoding='utf-8')
for line in dest.read_text().splitlines():
    d,p=line.split('  ',1)
    assert sha(root/p)==d
print(len(files),'checked',sha(dest))
