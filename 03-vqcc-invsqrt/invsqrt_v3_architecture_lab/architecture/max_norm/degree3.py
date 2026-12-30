# SPDX-License-Identifier: Apache-2.0
"""Row parity obstructions to low-degree predicate reconstruction."""
from experiment import HERE, QHDL, sha, D
import sys,json,time,itertools
sys.path.insert(0,str(QHDL))
import numpy as np
import qhdl_bitsim as B
doc=json.loads((HERE/'cuts.json').read_text())
kmx=D/'output/invsqrt.kmx'
assert sha(kmx)==doc['kmx_sha256']
ops,_,xq=B.parse_kmx(kmx)
# Include classes across the whole range. Every individual witness is independently checkable.
xs=np.unique(np.r_[np.arange(1,1025),np.linspace(1025,3133452,6000,dtype=np.int64),
    [i*(4**j) for i in range(64,192) for j in range(8)]])
names=['DIV2_in','RECOVER_in','BM_in','unscale_in','REV_FOLD_in']
cuts={doc['cuts'][n]:n for n in names}
s=B.BitSim(ops,rows=xs,num_qubits=36,x_qubits=xq,outcome='zero')
results={}
def xyz(num,signals):
    yield (1<<num)-1
    yield from signals
    for j,a in enumerate(signals):
        for k,b in enumerate(signals[:j]):
            z=a&b;yield z
            for c in signals[:k]:yield z&c
def check(i,s):
    begin=time.monotonic()
    name=cuts[i]
    columns=[int.from_bytes(w.tobytes(),'little') for w in s.q if w.any()]
    basis={}
    for word in xyz(len(xs),columns):
        while word:
            p=word.bit_length()-1
            prev=basis.get(p)
            if prev is None:
                basis[p]=word;break
            word^=prev
    out=dict(used=len(columns),rank=len(basis))
    for label,target in (('R',(1<<15)-1),('J',(1<<15)-8)):
        word=target
        while word:
            p=word.bit_length()-1
            if p not in basis:break
            word^=basis[p]
        if word:
            mask=1<<p
            for k in sorted(basis):
                if (mask&basis[k]).bit_count()%2:mask|=1<<k
            assert (mask&target).bit_count()%2 and all(not (mask&v).bit_count()%2 for v in xyz(len(xs),columns))
            out[label]=[int(xs[j]) for j in range(len(xs)) if mask>>j&1]
    print(name,len(columns),len(basis),len(out.get('R',[])),len(out.get('J',[])),round(time.monotonic()-begin,3),flush=True)
    results[name]=out
    (HERE/'degree3.json').write_text(json.dumps(dict(kmx_sha256=sha(kmx),indexing=doc['indexing'],cuts=cuts,rows=len(xs),no_cubic=results),indent=2)+'\n')
s.run(snaps=sorted(cuts),on_snap=check)
assert s.x_restored() and s.scratch_clean()
