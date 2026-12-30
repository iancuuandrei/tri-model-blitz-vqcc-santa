# SPDX-License-Identifier: Apache-2.0
"""Add the PSD rank-576 tail of the disjoint core principal block."""
from campaign import *
res=[]
for rec in json.loads(Path('bounds.json').read_text())['records']:
    idx=np.flatnonzero(~(np.isin(I,rec['periph'])|np.isin(J,rec['periph'])))
    m=np.load(MP,mmap_mode='r')
    principal=m[np.ix_(idx,idx)]
    del m
    vals=np.linalg.eigvalsh(principal)
    vals[-576:]=np.minimum(vals[-576:],0.)
    tail=1000*np.linalg.norm(vals)
    res.append(dict(**rec,core_tail=float(tail),combined=np.hypot(rec['weighted'],tail).tolist()))
    del principal
emit('core_bound',dict(rows=res))
