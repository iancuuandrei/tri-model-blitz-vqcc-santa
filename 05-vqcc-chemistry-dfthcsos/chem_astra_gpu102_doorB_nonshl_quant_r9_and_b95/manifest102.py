# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(884)
from pathlib import Path
import hashlib,sys
D=Path(__file__).resolve().parent
out=D/'SHA256SUMS.txt'
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
files=sorted((f for f in D.rglob('*') if f.is_file() and f!=out),key=lambda p:p.relative_to(D).as_posix())
assert not any(f.suffix.lower()=='.kmb' for f in files)
rows=[sha(f)+'  '+f.relative_to(D).as_posix() for f in files]
if '--check' in sys.argv:
    expected=out.read_text(encoding='utf-8').splitlines()
    assert rows==expected,(set(rows)-set(expected),set(expected)-set(rows))
    print('Exact file set and SHA-256 verified',len(rows))
else:
    out.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    print(len(rows),sha(out))
