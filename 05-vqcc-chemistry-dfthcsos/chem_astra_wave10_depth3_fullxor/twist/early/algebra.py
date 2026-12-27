# SPDX-License-Identifier: Apache-2.0
"""Restricted five-bit algebra followed by adaptively steered products."""
from bank import *
from ctypes import c_uint32
def value(a,i):
    return sum(int(a[3*i+j])<<(64*j)for j in range(3))
def initial(free,H,pre,skip,rng,early=6,shear=0):
    lib=CDLL(str(Path('narrow.dll').resolve()))
    def lift(x):
        return x*sum(1<<j for j in range(0,H,32))&free[0]
    L=[lift(1<<i)for i in range(32)]
    F=free.copy();B=span(F)
    for x in L:
        if add(B,x,1<<len(F)) is None:F.append(x)
    assert len(F)==35
    out=(c_uint64*180)()
    m=lib.initial(packed(F),packed(pre),len(pre),early,out,c_uint64(rng.getrandbits(63)))
    if m!=early:raise ValueError(('failed first cut',m))
    need=[f&0xffffffff for f in free[:6]]
    if shear:need.append(shear&0xffffffff)
    S=span(F+pre);outer=free[6:];ev=[]
    for j in range(early):
        a,b=value(out,2*j),value(out,2*j+1)
        for v in [a,b,a&b]:
            expr=solve(S if v==a&b else B,v)
            need.append(mul(expr&((1<<35)-1),F)&0xffffffff)
        ev.append((a,b));outer.append(a&b);add(B,a&b,1<<(31+len(outer)))
    K=perp(need,32)
    if len(K)<skip:raise ValueError(('scaffold',len(K)))
    polys=[];C={}
    while len(polys)<skip:
        z=mul(rng.getrandbits(len(K)),K)
        if add(C,z,0) is None:polys.append(z)
    W=free.copy();init=[];U=span(W)
    while len(W)<35-skip:
        for i in range(3000):
            x=mul(2*rng.getrandbits(len(W)-1)&~448,W)
            y=mul(2*rng.getrandbits(len(W)-1)&~448,W)
            if any((x&y&z).bit_count()%2 for z in polys):continue
            if add(U,x&y,0) is None:break
        else:raise ValueError('bad scaffold')
        init.append((x,y)); W.append(x&y)
    for a,b in ev:
        assert solve(U,a)!=None and solve(U,b)!=None
        W.append(a&b);assert add(U,a&b,0) is None
    cols=[]
    for x in pre:
        if add(U,x,0) is None:cols.append(x)
    assert len(cols)==len(pre)-early
    counts=(c_int*90)()
    n=lib.extendNarrow(packed(W),packed(cols),len(cols),packed(outer+[0]*64),len(outer),len(W),(c_uint32*10)(*polys),out,c_uint64(rng.getrandbits(63)),220000,counts)
    if n<12:raise ValueError(('thin cut failed',n,sum(counts)))
    ev.extend((value(out,i*2),value(out,i*2+1))for i in range(n))
    return init,ev,sum(counts)
