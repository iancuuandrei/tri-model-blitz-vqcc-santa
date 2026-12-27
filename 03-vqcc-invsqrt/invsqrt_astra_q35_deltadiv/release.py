# SPDX-License-Identifier: Apache-2.0
"""Make a source-only portable deterministic ZIP. Generated circuits, test receipts and caches stay outside."""
from pathlib import Path
import hashlib,zipfile,sys
ROOT=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
def pack():
    files=[*ROOT.glob('*.py'),*ROOT.glob('*.sh'),ROOT/'LICENSE',ROOT/'NOTICE',ROOT/'README.md',ROOT/'METHOD.md']
    for a in ('angles','vendor','LICENSES'):
        files.extend(p for p in (ROOT/a).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    members={p.relative_to(ROOT).as_posix():p.read_bytes() for p in sorted(files)}
    assert not any(n.endswith(('.kmb','.kmx','.so','.exe','.pyc','.npz')) for n in members)
    members['SHA256SUMS']=''.join(f'{sha(data)}  {k}\n' for k,data in members.items()).encode()
    dst=ROOT/'delta-source.zip'
    with zipfile.ZipFile(dst,'w') as z:
        for n,b in members.items():
            i=zipfile.ZipInfo(n,date_time=(2026,1,1,0,0,0))
            i.create_system=3
            i.external_attr=(0o100755 if n.endswith('.sh') else 0o100644)<<16
            z.writestr(i,b,zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None and set(z.namelist())==set(members)
        assert all(z.read(n)==data for n,data in members.items())
        if '--extract' in sys.argv:
            target=ROOT/'archive-rebuild'
            target.mkdir(exist_ok=False)
            z.extractall(target)
    result=f'{sha(dst.read_bytes())}  {dst.name}\n'
    (ROOT/'delta-source.sha256').write_text(result)
    print(result)
if __name__=='__main__':pack()
