# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
assert Path.cwd()==root
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
dest=root/'SHA256SUMS.txt'
files=[p for p in root.rglob('*') if p.is_file() and p!=dest and '_tmp' not in p.parts and '__pycache__' not in p.parts]
assert all(p.resolve().is_relative_to(root) for p in files)
rows=[(sha(p),p.relative_to(root).as_posix()) for p in sorted(files)]
dest.write_text(''.join(f'{h}  {name}\n' for h,name in rows),encoding='utf8')
for line in dest.read_text().splitlines():
    h,name=line.split('  ',1)
    assert h==sha(root/name),name
print('VERIFIED',len(rows),'files, best.zip',sha('best.zip'))

