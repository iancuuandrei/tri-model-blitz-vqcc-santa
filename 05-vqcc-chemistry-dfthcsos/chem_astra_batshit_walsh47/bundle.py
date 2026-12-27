# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,zipfile,sys,json
root='''LICENSE NOTICE README.md bundle.py compare.py native.py rebuild.py verify.sh env.sh fast_verify.sh
emit.py verify_all.py qualify.py chem.py prove512.cc
solve143.py relation.cc relation.py pad.cc pad.py narrow.cc narrow.py finish.cc finish.py
structured.py generate38.py subalgebra.cc schedule38.py
relation_47.cc walsh.py build47.py solve47.py splits.py'''.split()
support='''group.py synth.py banks.py retime.py steer.py window.py tower.cc cuts.cc exacttail.cc guarded.npz provenance.json'''.split()
files=root+['inherited/'+name for name in support]
def sha(b):return hashlib.sha256(b).hexdigest()
with zipfile.ZipFile('source.zip','w') as z:
    for name in sorted(files):
        info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o100644<<16
        z.writestr(info,Path(name).read_bytes())
dest=Path(sys.argv[1])
dest.mkdir()
with zipfile.ZipFile('source.zip') as z:
    assert z.testzip() is None
    assert not any(n.endswith(('.kmb','.plan','.kmx','.dll','.exe','spaces.json')) for n in z.namelist())
    z.extractall(dest)
    manifest={n:sha((dest/n).read_bytes()) for n in z.namelist()}
    assert all(sha(Path(n).read_bytes())==v for n,v in manifest.items())
meta=dict(sha256=sha(Path('source.zip').read_bytes()),files=manifest)
Path('source_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta['sha256'],len(files),'source files extracted')
