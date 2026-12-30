# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,sys
D=Path(__file__).parent.resolve()
manifest=D/'SHA256SUMS.txt'
def sha(f):
    with open(f,'rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
def inventory():
    return {f.relative_to(D).as_posix():sha(f) for f in sorted(D.rglob('*')) if f.is_file() and f!=manifest}
if __name__=='__main__':
    items=inventory()
    if sys.argv[1:] == ['--build']:
        manifest.write_text(''.join(f'{v}  {k}\n' for k,v in items.items()),encoding='utf8')
    prev={k:v for v,k in (s.split('  ',1) for s in manifest.read_text(encoding='utf8').splitlines())}
    assert items==prev,[k for k in set(items)|set(prev) if items.get(k)!=prev.get(k)]
    print('SHA256 OK',len(prev),sha(manifest))

