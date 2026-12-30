"""Two-output phase-correct lookup with three low inputs.
When all five high inputs are live the degree-eight coefficient vanishes.
Recycle the absent low triple at the only full-depth node.
"""
from shell_gate import C
import numpy as np
W=C.W
def vector(c,x,y,tail,release):
    # Reclaim the k=9 marker locally, accounting for both regeneration
    # gates. Its input factors are preserved throughout this step.
    c.and_erase(22,25,26)
    lo=[1,3,6]
    order=lo+[i for i in range(8) if i not in lo]
    v=np.arange(256,dtype=np.int64)
    perm=sum(((v>>i)&1)<<j for i,j in enumerate(order))
    z=W.anf(tail[perm])
    assert z[-1]==0
    xx=[x[j] for j in order]
    ms=[c.hmr(w) for w in y] if release else None
    if release:c.free_(y)
    ls={1<<i:w for i,w in enumerate(xx[:3])}
    for k in (3,5,6,7):ls[k]=c.and_compute(ls[k&-k],ls[k&(k-1)])
    def direct(w,pat):
        for i,r in enumerate(y):
            if (pat>>i)&1:
                if not release:c.xor(r,C.ONE if w is None else w)
                elif w is None:c.neg(ms[i])
                else:c.z(w,ms[i])
    direct(None,z[0])
    for i,w in ls.items():direct(w,z[i])
    def walk(k,s,t):
        base=k<<3
        direct(s,z[base])
        for mask,ids in W.groups(z[base+1:base+8]):
            w=ls[ids[0]+1]
            for i in ids[1:]:c.cx(ls[i+1],w)
            if release:
                for i,m in enumerate(ms):
                    if (mask>>i)&1:c.cz(s,w,m)
            else:W.fan(c,[r for i,r in enumerate(y) if mask>>i&1],[s,w],[])
            for i in reversed(ids[1:]):c.cx(ls[i+1],w)
        for i in range(t,5):
            k1=k|(1<<i)
            if not any(z[b+u] for b in range(k1<<3,256,1<<(i+4)) for u in range(8)):continue
            recycle=(k1==31 and not release)
            if recycle:c.and_erase(ls[1],ls[6],ls.pop(7))
            w=c.and_compute(s,xx[3+i])
            walk(k1,w,i+1)
            c.and_erase(s,xx[3+i],w)
            if recycle:ls[7]=c.and_compute(ls[1],ls[6])
    for i,w in enumerate(xx[3:]):walk(1<<i,w,i+1)
    for k in (7,6,5,3):c.and_erase(ls[k&-k],ls[k&(k-1)],ls[k])
    if release:c.reclaim(y)
    c.reclaim([26]);c.and_compute(22,25,26)
