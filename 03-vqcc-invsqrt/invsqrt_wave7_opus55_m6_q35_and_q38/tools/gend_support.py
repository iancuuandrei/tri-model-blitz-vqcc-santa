# support of k3 at a probe cut on the care set x<4096, after injecting k3 into wire W at cut C (and clearing q35)
import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
import depend as D
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
C=int(sys.argv[2]); W=int(sys.argv[3]); P=int(sys.argv[4])
st,_=states(ops,nq,xq,[P],inject=(C,W))
V=np.array([B.unpack_bits(st[P][w],len(ROWS)) for w in range(nq)])
V[35]=False   # k3 wire cleared by the fold
# re-encoded flags: k_i ^= k3 (patterns 5,6,7 for k=10,9,8)
for f in (23,24,34): V[f]=V[f]^K3R
T=np.vstack([V, K3R[None,:]]); t=nq
live=[w for w in range(nq) if V[w].any() and not V[w].all()]
ok,nb=D.determined(T,t,live); print('probe',P,'inject',C,'q%d'%W,'k3 determined by',len(live),'live:',ok,nb)
best=None
for o in range(8):
    rng=np.random.default_rng(o); seq=list(live); rng.shuffle(seq); cur=list(live)
    for w in seq:
        tt=[v for v in cur if v!=w]
        if D.determined(T,t,tt)[0]: cur=tt
    if best is None or len(cur)<len(best): best=cur
print('support',len(best),['q%d'%w for w in best])
k=D.key_of(T,best); print('patterns',len(np.unique(k)),'k3=1 patterns',len(np.unique(k[K3R])))
