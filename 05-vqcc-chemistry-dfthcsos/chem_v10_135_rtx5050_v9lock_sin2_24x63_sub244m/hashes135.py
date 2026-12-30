# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
dest=Path('SHA256SUMS.txt')
files=sorted(p for p in Path('.').rglob('*') if p.is_file() and p!=dest and '__pycache__' not in p.parts)
dest.write_text(''.join(f'{sha(f)}  {f.as_posix()}\n' for f in files),encoding='utf-8')
for line in dest.read_text().splitlines():
    value,p=line.split('  ',1)
    assert sha(p)==value,p
print('SHA256 matches',len(files),'files')

