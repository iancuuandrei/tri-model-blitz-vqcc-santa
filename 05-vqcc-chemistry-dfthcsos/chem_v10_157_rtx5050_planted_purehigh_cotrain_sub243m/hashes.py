# SPDX-License-Identifier: Apache-2.0
"""Build a stable manifest and re-read all files immediately."""
import hashlib
from pathlib import Path
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=Path('SHA256SUMS.txt')
files=sorted(p for p in Path('.').rglob('*') if p.is_file() and p!=dest and '_tmp' not in p.parts)
dest.write_text(''.join(f'{digest(p)}  {p.as_posix()}\n' for p in files),encoding='utf8')
for line in dest.read_text(encoding='utf8').splitlines():
    d,p=line.split('  ',1)
    assert digest(Path(p))==d
print(len(files),digest(dest))
