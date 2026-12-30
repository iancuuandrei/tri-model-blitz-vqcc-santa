# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,sys
ROOT=Path(__file__).resolve().parent
file=ROOT/'SHA256SUMS.txt'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p!=file}
s=''.join(v+'  '+k+'\n' for k,v in pins.items())
if '--verify' in sys.argv:
    assert file.read_text(encoding='utf8')==s
    print('Verified',len(pins),'files')
else:
    file.write_text(s,encoding='utf8')
    print('Pinned',len(pins),'files')

