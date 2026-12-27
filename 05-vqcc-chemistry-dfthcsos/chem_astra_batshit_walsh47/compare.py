# SPDX-License-Identifier: Apache-2.0
"""Byte equality check, separate from synthesis."""
from pathlib import Path
import hashlib,json,sys,zipfile
def sha(data):return hashlib.sha256(data).hexdigest()
original=Path(sys.argv[1]).resolve()
assert original!=Path.cwd().resolve()
files=['angle_k_%d.kmb'%k for k in range(15)]+['submission.npz']
record={}
for name in files:
    data=(Path('family')/name).read_bytes()
    assert data==(original/'family'/name).read_bytes()
    record[name]=sha(data)
archive=Path('family.zip')
if not archive.exists():
    with zipfile.ZipFile(archive,'w') as z:
        for name in files:
            meta=zipfile.ZipInfo('dfthcsos/'+name,(2026,12,25,0,0,0))
            meta.compress_type=zipfile.ZIP_DEFLATED
            meta.external_attr=0o100644<<16
            z.writestr(meta,(Path('family')/name).read_bytes())
assert archive.read_bytes()==(original/'family.zip').read_bytes()
with zipfile.ZipFile(archive) as z:
    assert len(z.infolist())==16 and z.testzip() is None
    for name in files:assert sha(z.read('dfthcsos/'+name))==record[name]
rep=dict(status='PASS',identical_files=16,member_sha256=record,identical_archive=True,archive_sha256=sha(archive.read_bytes()))
Path('rebuild.json').write_text(json.dumps(rep,indent=2)+'\n')
print(rep)
