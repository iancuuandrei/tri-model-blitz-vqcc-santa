# SPDX-License-Identifier: Apache-2.0
"""Deterministic archive of the synthesis inputs. Reject non-source files."""
from pathlib import Path
import zipfile,hashlib,sys
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[root/s for s in ('LICENSE','NOTICE','requirements.txt','SOURCE.md','verify.sh','screen.ps1','package_source.py')]
for f in sorted((root/'src').rglob('*')):
    if f.is_file() and '__pycache__' not in f.parts:
        assert f.suffix in ('.md','.py','.cpp','.json','.txt','') and f.suffix not in ('.kmb','.kmx')
        assert f.suffix!='.json' or f.name=='angles.json'
        files.append(f)
p=root/'source.zip'
with zipfile.ZipFile(p,'w') as z:
    for f in files:
        assert not f.is_symlink() and f.resolve().is_relative_to(root)
        e=zipfile.ZipInfo(f.relative_to(root).as_posix(),(2026,12,26,0,0,0))
        e.external_attr=0o100644<<16
        z.writestr(e,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
    if '--extract' in sys.argv or '--second' in sys.argv:
        out=root/('cold-final' if '--second' in sys.argv else 'cold')
        out.mkdir(exist_ok=False)
        z.extractall(out)
print(p,sha(p),len(files),flush=True)
(root/'source.zip.sha256').write_text(sha(p)+'  source.zip\n')

