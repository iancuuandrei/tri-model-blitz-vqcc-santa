# SPDX-License-Identifier: Apache-2.0
"""Project symmetric four-power orbits on the six-dimensional fixed field."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import sys,json
def mul(x,y):
    t=0
    while y:
        if y&1:t^=x
        x=(x<<1)^(0x43 if x&32 else 0)
        y>>=1
    return t
def tr(x):
    v=x
    for _ in range(5):v=mul(v,v)^x
    assert v<=1
    return v
def fp(x):return mul(mul(x,x),mul(x,x))
def orbit(x):
    c=[]
    while x not in c:c.append(x);x=fp(x)
    return c
def linear(x):return sum(tr(mul(x,1<<i))<<i for i in range(6))
def product(a,b):return sum(((a>>j&1)*(b&((1<<(j+1))-1)))<<(j*(j+1)//2)for j in range(6))
def lift(x):return product(linear(x),linear(x))
def xyz():
    return [sum((mul(1<<j,1<<i)>>k&1)<<(j*(j+1)//2+i) for j in range(6)for i in range(j+1))for k in range(6)]
def red(d,x):
    while x and d[x.bit_length()-1]:x^=d[x.bit_length()-1]
    return x
def add(d,x):
    u=red(d,x)
    if u:d[u.bit_length()-1]=u
def check():
    f=[orbit(x)for x in range(1,64)if x==min(orbit(x))]
    singles=[x[0]for x in f if len(x)==1];triples=[x for x in f if len(x)==3]
    assert len(triples)==20 and len(singles)==3
    target=xyz();m=[lift(i)for i in range(64)]
    rows=[];hist=Counter()
    for k in range(4,7):
        for u in combinations(triples,k):
            base=[0]*21
            for a in u:
                for i in a:add(base,m[i])
            dmax=base.copy()
            for a in singles:add(dmax,m[a])
            if any(red(dmax,x)for x in target):continue
            for s in range(max(14-3*k,0),min(20-3*k,3)+1):
                for w in combinations(singles,s):
                    b=base.copy()
                    for i in w:add(b,m[i])
                    if any(red(b,x)for x in target):continue
                    rows.append(([a[0]for a in u],list(w),sum(bool(y)for y in b)))
                    hist[k,s,rows[-1][-1]]+=1
    return rows,hist,singles
if __name__=='__main__':
    rows,counts,ss=check()
    print('VERIFIED',len(rows),ss,counts,rows[:2])
