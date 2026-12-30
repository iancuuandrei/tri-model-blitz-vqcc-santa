# SPDX-License-Identifier: Apache-2.0
"""A reversible, ancilla-free, controlled Toeplitz product. L chronological, N and D ascending."""
from numerator import Fused, interpolation, ad
from functools import lru_cache

@lru_cache(None)
def checked(n):
    rows,_=interpolation(n-1)
    # Lagrange on every monomial of A(z) Z(z). Degree <= n-2.
    for i in range(n-1):
        col=[0]*(n-1)
        for x,v,w in rows:
            for j,c in enumerate(w):col[j]^=ad['mul'](v[i],c)
        assert col==[int(i==j) for j in range(n-1)]
    return rows

def middle(w,lo,hi,d):
    # A(z) = sum_j lo[j] z^(s-1-j). Lambda(z^i) = d[i+1] (one-based d).
    # Simultaneously add Lambda(A(z) z^h) into hi[h] for 0 <= h < t.
    s,t=len(lo),len(hi)
    assert len(d)>=s+t-1
    for _,v,weights in checked(s+t):
        w.outer_sum(lo[::-1],v[:s],d[:s+t-1],weights,hi,v[:t])

def apply(w,a,d,back):
    n=len(a)
    if n==1:return
    lo,hi=a[:n//2],a[n//2:]
    apply(w,lo if back else hi,d,back)
    middle(w,lo,hi,d)
    apply(w,hi if back else lo,d,back)

def adapter(data,n,back):
    assert len(data)==70
    w=Fused(data,n,35);w.boundary=840
    a,d=w.words[:35],w.words[35:]
    if back:a=a[::-1]
    apply(w,a,d[::-1],back)
    if not back:a=a[::-1]
    out,bill=w.finish(a+d)
    assert bill['Q']==840 and bill["T"]==147*42 and set(bill["ops"])=={"CX","CCX"}
    return out,bill
