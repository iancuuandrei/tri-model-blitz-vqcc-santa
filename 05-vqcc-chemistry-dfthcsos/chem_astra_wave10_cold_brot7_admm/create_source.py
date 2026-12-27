# SPDX-License-Identifier: Apache-2.0
"""Deterministic source-only and evidence archive helpers."""
from pathlib import Path
import hashlib,sys,json,zipfile
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_archive(out,pairs):
    with zipfile.ZipFile(out,'w') as z:
        for path,name in sorted(pairs,key=lambda v:v[1]):
            record=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            record.create_system=3
            record.external_attr=0o100644<<16
            z.writestr(record,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(out,digest(out),flush=True)
def source(extra):
    files='reference.npz density.npy wide.npz mid.npz bridge.npz thin.npz base.npz loc0.npz loc1.npz loc2.npz long1raw.npz long1.npz pickfit.npz pickpol.npz'.split()
    for c in range(45,49):
        files.extend([f'pick{c}.npz',f'pick{c}-joint.npz'])
    files+=extra
    expected={f:digest(Path('work')/f) for f in files}
    Path('src/expected.json').write_text(json.dumps(expected,indent=2))
    names=[p for p in Path("src").iterdir() if p.is_file()]
    assert all(p.suffix in ('.py','.cc','.md','.sh') or p.name.startswith('NOTICE') or p.name in ('LICENSE','expected.json','official.sha256') for p in names)
    write_archive(Path('release/source.zip'),[(p,p.as_posix())for p in names])
if __name__=='__main__':source(sys.argv[1:])

