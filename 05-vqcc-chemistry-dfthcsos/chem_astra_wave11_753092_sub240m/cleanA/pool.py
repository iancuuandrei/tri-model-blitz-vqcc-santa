# SPDX-License-Identifier: Apache-2.0
"""A three-factor cache with two 3+4 label algebras and a mixed middle layer."""
from planes import *
def factored(V,seed):
    rng=Random(seed+19661)
    q={128:ALL,**dict(enumerate(ADDR))}
    gates=[]
    def create(a,b):
        x=mul(a,[q.get(i,0)for i in range(129)])
        y=mul(b,[q.get(i,0)for i in range(129)])
        i=46+len(gates);q[i]=x&y
        gates.append((a,b,x,y))
    ids={1<<j:j for j in range(4)}
    for m in sorted(range(1,16),key=int.bit_count):
        if m in ids:continue
        ids[m]=46+len(gates)
        create(1<<ids[m&-m],1<<ids[m&(m-1)])
    hs=HB.copy();hq=list(range(4,11));B=span(hs)
    initial=[]
    def choose(mask,limit):
        for it in range(limit):
            a,b=(rng.getrandbits(len(hs))&mask for _ in range(2))
            if not a or not b or a==b:continue
            x,y=mul(a,hs),mul(b,hs)
            if odd(x&y&V) or add(B,x&y,0)!=None:continue
            u,v=[sum(1<<hq[j] for j in bits(m)) for m in [a,b]]
            hq.append(len(gates)+46)
            create(u,v);hs.append(x&y)
            return True
        return False
    for start,n in ((0,3),(3,4)):
        mask=((1<<n)-1)<<start
        first=len(hs)
        while choose(mask,360):mask|=1<<(len(hs)-1)
        initial.append(len(hs)-first)
    first=len(hs);fixed=(1<<first)-1
    while len(hs)<76-int(V!=0) and choose(fixed,420):pass
    count=len(hs)-first
    # The parity constraint can suppress a pure factor direction. Generate
    # any missing high directions from the enlarged algebra in a second round.
    while len(hs)<76-int(V!=0):
        if not choose((1<<len(hs))-1,1500):raise RuntimeError('cache incomplete')
    assert all(not odd(x&V) for x in hs)
    assert len(gates)==79 and len(B)==75
    stats=dict(label_products=initial,low=11,pool=count,extensions=len(hs)-first-count)
    return q,gates,stats
def cache(V,seed):
    q,g,s=factored(V,seed)
    return q,g
