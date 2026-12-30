# SPDX-License-Identifier: Apache-2.0
import hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parent
dest=root/'SHA256SUMS.txt'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
files=[p for p in root.rglob('*') if p.is_file() and p!=dest and not any(x in ('.cudacache','.inductor','.triton','__pycache__') for x in p.parts)]
lines=''.join(sha(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in sorted(files))
if '--check' in sys.argv:assert dest.read_text()==lines
else:dest.write_text(lines,newline='\n')
print('SHA256SUMS OK',len(files),'files',sha(dest))
