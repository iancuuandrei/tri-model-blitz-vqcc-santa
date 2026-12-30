# SPDX-License-Identifier: Apache-2.0
"""A fully feasible sequence of unrestricted nearest locks is common to all arms.
Reuse only a prefix on which no constraint forced a non-nearest choice, and verify
that all those locks are jointly feasible under the new constraints as well.
"""
import numpy as np,json,hashlib
from locks94 import Lock,STEP
from pathlib import Path
def reuse(e,m,source='A1_12'):
    folder=Path(__file__).parent/'runs'/source
    meta=json.loads((folder/'report.json').read_text())
    assert meta['source']==m['source'] and meta['perm']==m['perm'] and meta['scale']==m['scale']==1
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    for j in (240,160,80):
        rec=next(t for t in events if t.get('wave')==j)
        if rec['forced']!=0:continue
        f=folder/f'wave{j}.npz'
        a=np.load(f);mask,th,w=a['mask'],a['theta'],a['w']
        assert np.array_equal(e,a['e']) and mask.sum()==rec['locked']
        lock=Lock(m['widths'],m['plant'],m['seed'])
        try:
            for i,k in zip(*np.where(mask)):
                z=th[i,k]/STEP;assert lock.add(int(i)+76,int(k),z,True)==round(z)
        except ValueError:continue
        lock.clips=rec['clips']
        return j,lock,th,w,mask,dict(source_run=source,wave=j,steps=rec['steps'],frozen=int(mask.sum()),exact=True,forced=0,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    return None

