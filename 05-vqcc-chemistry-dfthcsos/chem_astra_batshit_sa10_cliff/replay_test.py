# SPDX-License-Identifier: Apache-2.0
"""Fresh standalone build from the selected numeric checkpoint and compiler files, compared only afterwards."""
import os,pathlib,subprocess,hashlib,shutil,json
from pathlib import Path
assert __debug__
P=Path.cwd()
dest=P/'independent-replay';dest.mkdir(exist_ok=True)
for path in ('algebra.py','planes.py','compile10.py','fast_meet.cc','make_emitter.py','strict/emit_ref.py','ws.sh','clean10.npz','clean10.screen.json'):
    q=dest/path;q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,q)
for x in ('tenrun','best','tenrun-plans'):assert not (dest/x).exists()
subprocess.run(['bash','ws.sh','compile','clean10.npz','10','5','again'],cwd=dest,check=True)
def digests(d):return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.iterdir()) if f.is_file()}
a,b=digests(P/'tenrun'),digests(dest/'again')
assert len(a)==16 and a==b
out=dict(type='new compilation from our own numerical checkpoint',matching_members=len(a),sha256=a,from_raw_retraining=False)
Path('replay_evidence.json').write_text(json.dumps(out,indent=2)+'\n')
print('recompiled and matched',len(a),flush=True)

