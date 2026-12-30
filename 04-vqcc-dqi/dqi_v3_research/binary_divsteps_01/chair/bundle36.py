# SPDX-License-Identifier: Apache-2.0
"""Bounded local delivery of research and validation evidence. No circuits."""
from pathlib import Path
import hashlib,sys,zipfile,os
root=Path(__file__).resolve().parents[1]
def sha_stream(fp):
    return hashlib.file_digest(fp,'sha256').hexdigest()
def expected():
    manifest=root/'RESEARCH.sha256'
    entries={}
    for line in manifest.read_text('ascii').splitlines():
        h,f=line.split('  ',1)
        p=(root/f).resolve(strict=True)
        assert p.is_relative_to(root) and p.is_file() and p.suffix.lower() not in ('.kmb','.kmx','.so','.exe','.dll')
        assert p.relative_to(root).as_posix()==f and f not in entries
        with p.open('rb') as fp:assert sha_stream(fp)==h
        entries[f]=h
    entries[manifest.name]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert all(f in entries for f in ('QUALIFICATION.json','QUALIFICATION_C.json','RECONCILE.json','source36b.zip','source36c.zip','LICENSE','NOTICE','RESULTS.md','RESULTS.json','chair/final36.py','chair/bundle36.py'))
    return entries
def main():
    records=expected()
    out=root/'DQI_R36_EVIDENCE.zip'
    if '--create'in sys.argv:
        assert not out.exists()
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED)as z:
            for name in sorted(records):
                info=zipfile.ZipInfo(name,(2026,12,29,0,0,0))
                info.create_system=3;info.external_attr=0o100644<<16
                method=zipfile.ZIP_STORED if name.endswith('.zip')else zipfile.ZIP_DEFLATED
                z.writestr(info,(root/name).read_bytes(),compress_type=method,compresslevel=6)
    with zipfile.ZipFile(out)as z:
        assert z.namelist()==sorted(records)
        for k,h in records.items():
            with z.open(k)as fp:assert sha_stream(fp)==h
    with out.open('rb')as fp:d=sha_stream(fp)
    line=d+'  '+out.name+'\n'
    sums=root/'DQI_R36_EVIDENCE.sha256'
    if '--create'in sys.argv:
        with sums.open('x',encoding='ascii',newline='\n')as fp:fp.write(line)
    assert sums.read_text(encoding='ascii')==line
    print('VERIFIED',len(records),out.stat().st_size,d)
if __name__=='__main__':main()
