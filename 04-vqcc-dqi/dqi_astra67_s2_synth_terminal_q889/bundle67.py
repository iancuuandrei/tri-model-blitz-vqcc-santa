# SPDX-License-Identifier: Apache-2.0
"""Package only source, notices, verification scripts and receipts."""
import hashlib,zipfile,json,re
from pathlib import Path
w=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
files=set("""LICENSE NOTICE s2_terminal_patch.diff standalone_accounting.diff RESULTS.md RESULTS.json METHOD67.md
profile67.py full67.py lower67.py fixtures67.py pair67_trial.py pair_trial.json joint67.py joint67.json
replay67.sh results67.py report67.py audit67.py package67.py bundle67.py
full67.log shot67.log extra67.log control/full.log control/sim2.log patched/receipts/terminal67.json""".split())
for sub in ['overlay','accounting','notices']:
    for path in (w/sub).rglob('*'):
        if path.is_file():
            files.add(path.relative_to(w).as_posix())
for sub in ['control','final67']:
    for f in ['paths.csv','slots.csv','lines.csv','allocations.csv','segments.csv','full-stream.json','simulation.json','post.json']:
        files.add(f'{sub}/{f}')
for f in re.findall(r'\]\(([^)]+)\)',(w/'RESULTS.md').read_text(encoding='utf-8')):
    assert f in files,f
for path in files:
    assert not path.endswith(('.kmb','.kmx','.so','.exe','.dll','.pyd','.pyc'))
    if path.endswith('.py'):compile((w/path).read_bytes(),path,'exec')
for f in sorted((w/'overlay').rglob('*.py')):
    name=f.relative_to(w/'overlay')
    assert (w/'patched'/name).read_bytes()==f.read_bytes()
    if (w/'apply-check').is_dir():
        assert (w/'apply-check'/name).read_bytes()==f.read_bytes()
manifest=''.join(f'{sha((w/f).read_bytes())}  {f}\n' for f in sorted(files))
(w/'SHA256SUMS.txt').write_text(manifest,newline='\n')
files.add('SHA256SUMS.txt')
name=w/'astra67_evidence.zip'
with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for f in sorted(files):
        info=zipfile.ZipInfo(f,(2026,12,27,0,0,0))
        info.external_attr=(0o100755 if f.endswith('.sh')else 0o100644)<<16
        z.writestr(info,(w/f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
with zipfile.ZipFile(name) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS.txt').decode().splitlines():
        h,f=line.split('  ',1)
        assert sha(z.read(f))==h
    assert len(files)==len(z.namelist())
print('checked',len(files),'files in',name.name,name.stat().st_size,sha(name.read_bytes()))
