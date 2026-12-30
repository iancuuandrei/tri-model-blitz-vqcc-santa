# SPDX-License-Identifier: Apache-2.0
from residual import *
def profile(t,z):
    a=tuple(zip(*t));x,y=a[(z+1)%3],a[(z+2)%3]
    rows=row(x);r=[0]
    for w in span(row(a[z]))[1:]:
        rr=[reduce(xor,(m for j,m in enumerate(y) if w&v&(1<<j)),0) for v in rows]
        r.append(el(rr)[0])
    return r
def W(x):
    w=x.copy();a=1
    while a<len(w):
        for i in range(len(x)):
            if not (i&a):w[i],w[i+a]=w[i]+w[i+a],w[i]-w[i+a]
        a*=2
    return w
def parity(rank,k):
    n=len(rank);u=n//2;slack=(k-1)*u-sum(rank)
    if n>1024:return [None]
    allowed=[]
    for p in range(n):
        low=[w+((w^(p&i).bit_count())&1)for i,w in enumerate(rank)]
        s=(k-1)*u-sum(low)
        if s<0 or s%2:continue
        ww=W(low);lo=[max(0,(-w-s+u-1)//u)for w in ww[1:]];hi=[(-w+s)//u for w in ww[1:]]
        if sum(lo)>k-1 or sum(hi)<k-1 or any(x>y for x,y in zip(lo,hi)):continue
        allowed.append((p,s,sum(lo),sum(hi)))
    return allowed
if __name__=='__main__':
    c=collections.Counter()
    for name in ('sameB_38100','sameB_38601'):
        for typ,x,t in windows(name):
            p=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*p)))
            cand=[parity(profile(p,z),len(p)) for z in range(3)]
            c[len(p),dims,tuple(sorted(len(w)for w in cand))]+=1
    print(c,'solved',sum(n for (k,d,f),n in c.items() if not f[0]))
