# SPDX-License-Identifier: Apache-2.0
"""Six-word high-bank interpolation. Each pair has a common XOR fan."""
from linear import *
from rank import cols,reduce_basis
from itertools import combinations
import subprocess
from functools import lru_cache

def scatter(x,n):
    return sum(1<<(n*j) for j in bits(x))
def data(d,b,low):
    w=1<<low
    H=(len(d)+w-1)//w
    vals=cols(d,b)
    # Zero extend the partial bank. With a linear gauge the dependent
    # targets then obey all the same relations on the full rectangle.
    mask=(1<<(w-1))-1
    mix=[]
    for v in vals:
        banks=[]
        for i in range(H):
            x=(v^(v>>(w*i)))&((1<<w)-1)
            banks.append((x>>1)^(-(x&1)&mask))
        mix.append(sum(x<<(i*(w-1))for i,x in enumerate(banks)))
    ids,fan=reduce_basis(mix)
    rows=[sum(((mix[k]>>(i*(w-1)))&mask)<<(j*(w-1)) for j,k in enumerate(ids)) for i in range(H)]
    return rows,[sum(1<<j for j in f) for f in fan],vals
def check(rows,pairs,n):
    back=[0]*len(rows)
    for y,z,X,Y,s in pairs:
        m=scatter(s,n)
        for i in bits(X):back[i]^=y*m
        for i in bits(Y):back[i]^=z*m
    assert back==rows
def low3(rows,r,seed):
    """Sample cross-output dual spaces, optimize the final checks with Walsh scores."""
    n=r*7
    K=perp(rows,n);rng=Random(seed)
    if r<24 or len(K)<35:
        return fallback(rows,7,r)
    size=min(56,len(K))
    sub=[];P={}
    while len(sub)<size:
        x=mul(rng.getrandbits(len(K)),K)
        if add(P,x,0) is None:sub.append(x)
    inp=[len(sub),r]+[sum(((x>>(j*7+i))&1)<<j for j in range(r)) for i in range(7) for x in sub]
    payload=(' '.join(map(str,inp))+'\n').encode()
    for cut in range((r//2+2)-((n-r//2-2)&1),max(0,r//2-4),-2):
        start=min(cut-1,r//2-1)
        out=subprocess.check_output([str(Path('planes.exe').resolve()),'2','17',str(start),str(seed),str(cut)],input=payload)
        for line in out.decode().splitlines():
            values=list(map(int,line.split()))
            raw=values[2+cut-start:]
            assert len(raw)==3*values[1+cut-start]
            need=n-cut
            options=[(a,b,s,scatter(s,7))for a,b,s in zip(raw[::3],raw[1::3],raw[2::3])]
            if len(options)*2<need:continue
            if len(span([v*m for a,b,s,m in options for v in (a,b)]))<need:continue
            for _ in range(96):
                rng.shuffle(options)
                P={};keep=[]
                for a,b,s,m in options:
                    D=P.copy()
                    if add(D,a*m,1<<len(P)) is not None or add(D,b*m,2<<len(P)) is not None:continue
                    P=D;keep.append((a,b,s))
                    if len(P)==need:break
                if len(P)!=need:continue
                h=[0]*need
                for i,x in enumerate(rows):
                    for j in bits(solve(P,x)):h[j]|=1<<i
                pairs=[(a,b,h[2*i],h[2*i+1],s)for i,(a,b,s) in enumerate(keep)]
                check(rows,pairs,7)
                return pairs
    return fallback(rows,7,r)

def fallback(rows,n,r):
    fe=[]
    for k in range(r):
        X=[sum(((x>>(k*n+i))&1)<<j for j,x in enumerate(rows)) for i in range(n)]
        for i in range(0,n-1,2):fe.append((1<<i,1<<(i+1),X[i],X[i+1],1<<k))
        fe.append((1<<(n-1),0,X[-1],0,1<<k))
    check(rows,fe,n)
    return fe

