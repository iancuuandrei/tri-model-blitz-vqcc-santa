# SPDX-License-Identifier: Apache-2.0
"""Run last, using -I -S, so sitecustomize cannot append a late receipt."""
from pathlib import Path
import os,hashlib,sys
os.chdir(Path(__file__).resolve().parent)
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=Path('SHA256SUMS.txt')
def selected(p):
    return p.is_file() and p!=dest and not any(x in ('.cudacache','.triton','.inductor','__pycache__') for x in p.parts)
def paths():
    return sorted(p.as_posix() for p in Path('.').rglob('*') if selected(p))
if '--check' not in sys.argv:
    assert all(Path(k).is_file() for k in ['RESULTS.md','RESULTS.json','discovery.json','trials.csv','gpu_final.csv'])
    files=paths()
    dest.write_text(''.join(f'{digest(f)}  {f}\n' for f in files),encoding='utf-8')
else:
    files=[]
    for line in dest.read_text(encoding='utf-8').splitlines():
        h,f=line.split('  ',1)
        assert digest(f)==h,f
        files.append(f)
    assert files==paths(),'inventory drift'
print(len(files),digest(dest))

