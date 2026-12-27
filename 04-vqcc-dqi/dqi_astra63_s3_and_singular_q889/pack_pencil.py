# SPDX-License-Identifier: Apache-2.0
"""Make a circuit-free, hashed source and an independent clean build input."""
from pathlib import Path
import zipfile,json,hashlib,sys
root=Path(__file__).resolve().parent
src=root/'pencil'
if __name__=="__main__":
    r=json.loads((src/'receipts/resources55.json').read_text())
    assert r['Q']==889 and r['variant']=='Full'
    (src/'expected.json').write_text(json.dumps(dict(selected='Full',variants=dict(Full=r)),indent=2)+'\n',newline='\n')
    add='transitions63.py chart63.py cases63.json sample63.py diagnose63.py panels63.py isolation63.py virtual63.py test63.py CHANGES63.md'.split()
    parent={name:h for h,name in (r.split('  ',1)for r in (root/'control/SOURCES.sha256').read_text().splitlines())}
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    files=sorted(set(list(parent)+add))
    changed=[n for n in files if n not in parent or sha(src/n)!=parent[n]]
    files.append('MODIFIED63.txt')
    (src/'MODIFIED63.txt').write_text('Build 63 changes compared to #55, 2026-12-27\n'+'\n'.join(changed)+'\n',newline='\n')
    assert all((src/n).is_file() and (src/n).resolve().is_relative_to(src) and Path(n).suffix.lower() not in ('.kmx','.kmb','.exe','.dll','.so','.pyc') for n in files)
    (src/'SOURCES.sha256').write_text(''.join(f'{sha(src/n)}  {n}\n' for n in sorted(files)),newline='\n')
    files.append('SOURCES.sha256')
    dest=root/'pencil_source.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for n in sorted(files):
            i=zipfile.ZipInfo(n,(2026,12,27,0,0,0))
            i.external_attr=(0o100755 if n.endswith('.sh') else 0o100644)<<16
            z.writestr(i,(src/n).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(dest) as z:
        assert not z.testzip()
        target=root/'pencil_iso'
        assert not target.exists()
        z.extractall(target)
    print("Archive",sha(dest),"files",len(files),"changed",changed,"input circuits",len(list(target.rglob("*.kmb"))))
