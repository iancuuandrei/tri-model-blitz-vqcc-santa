import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
import depend as D
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
C=int(sys.argv[2]); W=int(sys.argv[3]); P=int(sys.argv[4]); lim=int(sys.argv[5])
st,_=states(ops,nq,xq,[P],inject=(C,W))
V=np.array([B.unpack_bits(st[P][w],len(ROWS)) for w in range(nq)])
sel=ROWS<lim
V=V[:,sel]; k3=K3R[sel]
V[35]=False
for f in (23,24,34): V[f]=V[f]^k3   # (flags not needed within the care set; kept for completeness)
T=np.vstack([V, k3[None,:]]); t=nq
live=[w for w in range(nq) if V[w].any() and not V[w].all()]
ok,nb=D.determined(T,t,live); print('care x<%d'%lim,'probe',P,'k3 determined',ok,nb,'live',len(live))
best=None
for o in range(12):
    rng=np.random.default_rng(o); seq=list(live); rng.shuffle(seq); cur=list(live)
    for w in seq:
        tt=[v for v in cur if v!=w]
        if D.determined(T,t,tt)[0]: cur=tt
    if best is None or len(cur)<len(best): best=cur
print('support',len(best),['q%d'%w for w in best])
