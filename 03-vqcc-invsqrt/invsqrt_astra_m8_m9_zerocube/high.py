# SPDX-License-Identifier: Apache-2.0
"""Derive a small carry cofactor from both sides of the parity accumulator."""
import numpy as np
from prefix import anf
from logic import plain
from core import *
def predictor(P,sp):
    from lift import evaluate
    L=sp['L'];b=len(P)
    old=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    U=evaluate(old,sp)
    good=(U>=-(1<<b))&(U<(1<<b))
    old=old[good];U=U[good]
    T=old>>(L-1);new=U>>L;C=new-T
    assert C.min()>=-1 and C.max()<=3
    if C.min()>=0 and C.max()<2:return None
    from prefix import solve,compact
    from itertools import combinations
    for nt in range(1,6):
        for nl in range(1,5):
            for signed in [0,1]:
                def columns(s):
                    x=s^(s>>30) if not signed else s
                    return [C&1]+[U>>(L-1-i)&1 for i in range(nl)]+[x>>(b-L+signed-i-1)&1 for i in range(nt)]
                Z=np.r_[C,C]
                X=[np.r_[a,b] for a,b in zip(columns(T),columns(new))]
                r=compact(X,Z>>1&1)
                if r is None:continue
                xx,y,one=r
                keys=[()]+[(i,) for i in range(len(X))]+list(combinations(range(len(X)),2))
                a=solve([one]+xx+[v&w for v,w in combinations(xx,2)],y)
                if a is None:continue
                terms=[t for j,t in enumerate(keys) if a>>j&1]
                def rebuild(c,flag,hi):
                    bits=[flag]+P[L-1-nl:L-1][::-1]+P[::-1][1-signed:1-signed+nt]
                    if not signed:
                        for w in bits[1+nl:]:c.cx(P[-1],w)
                    plain(c,hi,bits,terms)
                    if not signed:
                        for w in bits[1+nl:]:c.cx(P[-1],w)
                return rebuild
    raise ValueError(('no quadratic carry',sp['H'],L))

def adjust(c,P,sp,bit):
    L=sp['L']
    T=P[L-1:]
    if sp['H']==[0,767] and L==8:
        # The folded three-bit magnitude A,B,C and output half D disambiguate
        # C1 in both coordinate systems, conditional on the retained low carry E.
        def rule(c,E,z):
            A,B,C=P[-2],P[-3],P[-4]
            D=P[L-2]
            for w in [A,B,C]:c.cx(P[-1],w)
            c.x(C);t=c.and_compute(C,D)
            c.x(B);c.cx(E,t);u=c.and_compute(B,t);c.cx(E,t)
            c.cx(A,z);c.ccx(E,t,z);c.ccx(A,u,z)
            c.cx(E,t);c.and_erase(B,t,u);c.cx(E,t);c.x(B)
            c.and_erase(C,D,t);c.x(C)
            for w in [A,B,C]:c.cx(P[-1],w)
    elif sp['H'][0]>=0 and sp['H'][1]<(1<<L):rule=None
    else:rule=predictor(P,sp)
    if rule is None:
        plus(c,[],T,bit)
    else:
        z=c.alloc()[0];rule(c,bit,z)
        if sp['H'][0]<0:
            # Codes 00,01,10,11 represent 0,1,2,-1. For the last, invert the increment.
            assert sp['H'][1]<(2<<L)
            flag=c.and_compute(bit,z)
            c.cx(flag,z)
            for w in T:c.cx(flag,w)
            plus(c,[bit,z],T)
            for w in T:c.cx(flag,w)
            c.cx(flag,z)
            c.and_erase(bit,z,flag)
        else:plus(c,[bit,z],T)
        c.erase_later(z,lambda:rule(c,bit,z))
    c.cx(T[0],bit)
    return [bit]+P
