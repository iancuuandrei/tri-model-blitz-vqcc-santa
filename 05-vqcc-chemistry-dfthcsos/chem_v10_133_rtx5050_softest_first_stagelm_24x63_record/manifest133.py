# SPDX-License-Identifier: Apache-2.0
"""SHA-256 of every #133 file except the manifest itself, relative to this directory."""
from common import *
target=ROOT/'SHA256SUMS.txt'
files=sorted((p for p in ROOT.rglob('*') if p.is_file() and p!=target),key=lambda p:p.as_posix())
assert not any(p.is_symlink() or not p.resolve().is_relative_to(ROOT) for p in files)
digest=''.join(sha(f)+'  '+f.relative_to(ROOT).as_posix()+'\n' for f in files)
if '--verify' in sys.argv:
    assert digest==target.read_text(encoding='utf-8')
else:
    target.write_text(digest,encoding='utf-8',newline='\n')
print('files',len(files),'SHA256SUMS.txt',sha(target),'peak',peak())
