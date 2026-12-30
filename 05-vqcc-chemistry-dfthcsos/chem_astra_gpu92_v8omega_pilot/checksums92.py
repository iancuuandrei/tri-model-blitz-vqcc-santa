# SPDX-License-Identifier: Apache-2.0
"""Build a SHA-256 inventory, or check every recorded file."""
import hashlib,sys
from pathlib import Path
from working_set import limit_rss
limit_rss(1040)
W=Path(__file__).parent.resolve()
manifest=W/'SHA256SUMS.txt'
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
if '--build' in sys.argv:
    files=sorted(p for p in W.rglob('*') if p.is_file() and p!=manifest and not any(
        name in ('__pycache__','.cudacache','.triton','.inductor') for name in p.parts))
    manifest.write_text(''.join(f'{sha(f)}  {f.relative_to(W).as_posix()}\n' for f in files),encoding='utf-8')
n=0
for row in manifest.read_text(encoding='utf8').splitlines():
    h,f=row.split('  ',1)
    p=(W/f).resolve()
    assert p.is_relative_to(W) and p.is_file() and sha(p)==h,f
    n+=1
print('SHA256 OK',n,sha(manifest))
