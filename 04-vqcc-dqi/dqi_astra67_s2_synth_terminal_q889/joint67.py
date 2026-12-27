# SPDX-License-Identifier: Apache-2.0
"""Complete rank-11 search for the shared-scalar pair used in both Pass directions.
Also a test of the two adjoint-output scales at the quadratic return."""
from itertools import product
from pathlib import Path
from collections import Counter
import json
def mul(x,y):
    v=0
    while y:
        if y&1:v^=x
        x<<=1;y>>=1
        if x&8:x^=11
    return v
def times(x,v):
    return mul(x,v&7)^(mul(x,v>>3)<<3)
def pack(cols):
    return sum(c<<(j*6)for j,c in enumerate(cols))
def apply(M,v):
    a=0
    while v:
        j=(v&-v).bit_length()-1
        v^=1<<j
        a^=(M>>(j*6))&63
    return a
def cols(M):
    return [(M>>(j*6))&63 for j in range(6)]
def image(M):
    return {apply(M,v) for v in range(64)}
def rank(M):
    p={}
    for _ in range(6):
        x=M&63;M>>=6
        while x:
            t=x.bit_length()-1
            if t not in p:
                p[t]=x;break
            x^=p[t]
    return len(p)
def outer(v,l):
    return pack(v if l>>j&1 else 0 for j in range(6))
def fieldmat(k):
    return pack(times(k,1<<j)for j in range(6))
def choices(M):
    assert rank(M)==3
    L=image(pack(sum(((c>>j)&1)<<i for i,c in enumerate(cols(M)))for j in range(6)))-{0}
    out=[(outer(v,l),v,l) for v in sorted(image(M)-{0})for l in sorted(L)
         if rank(M^outer(v,l))==2]
    assert len(out)==28
    return out
def span(B):
    s={0}
    for v in B:s|={x^v for x in s}
    return s
def sweep():
    I,T,Z=map(fieldmat,(1,2,4))
    t_inv=next(x for x in range(1,8)if mul(2,x)==1)
    seen=set()
    cnt=Counter()
    for v in range(1,64):
        V=frozenset(span([1,8,v]))
        if len(V)!=8 or V in seen:continue
        seen.add(V)
        U={x^times(t_inv,x)for x in V}
        if len(U&V)>1:continue
        lut={u^v:v for u in U for v in V}
        R=pack(lut[1<<i] for i in range(6))
        X,Y=I^R,T^R
        assert rank(X)==rank(Y)==rank(R)==3
        for (c,i,a),(d,j,b),(e,k,h) in product(choices(X),choices(Y),choices(R)):
            rest=Z^X^Y^R^c^d^e
            r=rank(rest)
            cnt[r]+=1
            if r<=2:
                return dict(found=True,counts=cnt,pencil=[X,Y,R],parts=[c,d,e],residual=rest)
    return dict(found=False,normalized_spaces=len(seen),counts=cnt)
if __name__=='__main__':
    data=sweep();print(data)
    Path('joint67.json').write_text(json.dumps(data,indent=2)+'\n')
