# SPDX-License-Identifier: Apache-2.0
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
info=json.loads((root/"pencil/dqi.resources.json").read_text())
a,b=[root/t/"dqi.kmb" for t in ("pencil","pencil_iso")]
assert b.stat().st_size==a.stat().st_size==info["bytes"]
dig=hashlib.sha256();n=0
with a.open("rb")as f,b.open("rb")as g:
    while z:=f.read(4<<20):
        assert z==g.read(len(z))
        dig.update(z);n+=len(z)
    assert not g.read()
assert dig.hexdigest()==info['sha256']
data=dict(compared_bytes=n,byte_identical=True,sha256=dig.hexdigest(),source_sha256=hashlib.sha256((root/"pencil_source.zip").read_bytes()).hexdigest())
print(data)
(root/"pencil_iso.json").write_text(json.dumps(data,indent=2))
