# SPDX-License-Identifier: Apache-2.0
"""Fixed absolute Frobenius chart and its dual mask operation. No input-
dependent chart choice. No seed, circuit digest or profile used here."""
from functools import lru_cache
def square(x):
    v=0;a=x
    for _ in range(12):
        if x&1:v^=a
        x>>=1;a=(a<<1)^(0x1053 if a>>11 else 0)
    return v
def phi(x,k):
    for _ in range(k):x=square(x)
    return x
def synth(k):
    z=[phi(1<<j,k) for j in range(12)]
    rows=[sum(((x>>j)&1)<<i for i,x in enumerate(z))for j in range(12)]
    moves=[]
    for i in range(12):
        if not (rows[i]>>i&1):
            j=next(j for j in range(i+1,12) if rows[j]>>i&1)
            rows[i]^=rows[j];moves.append((j,i))
        for j in range(12):
            if j!=i and rows[j]>>i&1:
                rows[j]^=rows[i];moves.append((i,j))
    assert rows==[1<<i for i in range(12)]
    return tuple(reversed(moves))
def choices():
    # Keep entire interpolation families and their disjointness. Select
    # a coordinate system disjoint from the original place set where
    # possible. Among ties, minimize actual CX count on masks and data.
    from chart63 import places,kap
    domains=[[kap(i) for i in range(17)],list(places())]
    old=set(sum(domains,[]))
    result=[]
    for k in range(1,12):
        chart=[phi(v,12-k) for p in domains for v in p]
        assert len(set(chart))==25
        result.append((len(old.intersection(chart)),len(synth(k)),k))
    return sorted(result)
@lru_cache(None)
def select():return choices()[0][2]
def push(b,S,E,k):
    assert len(S)==70 and len(E)==4095
    order=synth(k)
    for x in S:
        for i,j in order:b.cx(x[i],x[j])
    # Inverse transpose has the same order, CX directions exchanged.
    for x in E:
        for i,j in order:b.cx(x[j],x[i])
    return [E[(i*(1<<(12-k)))%4095] for i in range(4095)]
def pop(b,S,E,k):
    order=synth(k)[::-1]
    for x in E:
        for i,j in order:b.cx(x[j],x[i])
    for x in S:
        for i,j in order:b.cx(x[i],x[j])
