import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
import depend as D
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
cut=int(sys.argv[2]); target=int(sys.argv[3])
excl=[int(s) for s in sys.argv[4].split(',')] if len(sys.argv)>4 and sys.argv[4] else []
st,_=states(ops,nq,xq,[cut])
V=np.array([B.unpack_bits(st[cut][w],len(ROWS)) for w in range(nq)])
keep=~K3R   # non-k3 care rows (k3 rows have the same original states as twins)
V=V[:,keep]
live=[w for w in range(nq) if V[w].any() and not V[w].all() and w!=target and w not in excl]
ok,nb=D.determined(V,target,live)
print('cut',cut,'target q%d'%target,'live',len(live),'determined',ok,nb)
if ok:
    best=None
    for o in range(6):
        s=D.shrink(V,target,live,orders=1,seed=o) if o==0 else None
        # randomized orders
        rng=np.random.default_rng(o); seq=list(live); rng.shuffle(seq)
        cur=list(live)
        for w in seq:
            t=[v for v in cur if v!=w]
            if D.determined(V,target,t)[0]: cur=t
        if best is None or len(cur)<len(best): best=cur
    print('support',len(best),['q%d'%w for w in best])
