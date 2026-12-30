# SPDX-License-Identifier: Apache-2.0
"""Index every regular evidence file, verify contents as well as file-set equality."""
from working_set import limit_rss
limit_rss(1038)
import sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
idx=root/'SHA256SUMS.txt'
files=[]
for p in sorted(root.rglob('*')):
    assert p.resolve().is_relative_to(root) and not p.is_symlink()
    if not p.is_file() or p==idx:continue
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    files.append(h+'  '+p.relative_to(root).as_posix())
body='\n'.join(files)+'\n'
if '--verify' in sys.argv:
    assert idx.read_text(encoding='utf-8')==body
else:idx.write_text(body,encoding='utf-8',newline='\n')
print('verified' if '--verify' in sys.argv else 'written',len(files),'files',hashlib.sha256(idx.read_bytes()).hexdigest())
