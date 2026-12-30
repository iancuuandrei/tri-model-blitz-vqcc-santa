# SPDX-License-Identifier: Apache-2.0
"""Record the unchanged high prefix with canonical affine controls."""
import guard143,sys,zipfile,json,hashlib
from pathlib import Path
sys.path.insert(0,'src')
from kmb77 import decode_kmb
def controls(raw):
    q=[1<<i for i in range(129)]
    prefix=[]
    for op,*v in decode_kmb(raw)[2]:
        if op=='HMR':break
        if op=='CX':q[v[1]]^=q[v[0]]
        elif op=='X':q[v[0]]^=q[128]
        elif op=='CCX' and v[2]>=50:
            assert v[2]==50+len(prefix)
            prefix.append([hex(x) for x in sorted([q[v[0]],q[v[1]]])])
    return prefix
with zipfile.ZipFile(sys.argv[1]) as z:
    a=controls(z.read('angle_k_0.kmb'))
b=controls(Path('release/angle_k_0.kmb').read_bytes())
assert a==b and len(a)==78
p=Path('verify_logs/prefix.json')
p.write_text(json.dumps(dict(high_control_masks_unordered=a,identical=len(a),peak_rss=guard143.peak_rss_bytes()),indent=2)+'\n')
print('B0 prefix controls matched',len(a))
