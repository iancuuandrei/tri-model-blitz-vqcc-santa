# SPDX-License-Identifier: Apache-2.0
"""Fourteen-diagonal signed square, midpoint cubic and five-word packing."""
from core import *
from h1 import fold
from logic import plain
from functools import lru_cache
from stream import splice

@lru_cache(None)
def correction():
    t=np.arange(-2048,2048,dtype=np.int64)
    bit=lambda i: (t<0).astype(np.int64) if i==1 else (~t>>(12-i))&1
    square=sum((1^(bit(i)^bit(j)))<<(14-i-j)
               for i in range(1,7) for j in range(i+1,13) if i+j<=14)
    midpoint=((t>>7)<<14)+8192
    cube=(midpoint**3+(1<<50))>>51
    return 2*((square+2*cube-1360)//4)+(t&1)

def cubic_low(c,T,w):
    # Low digit of round(midpoint**3/2**51) in folded magnitude order.
    z=fold(c,T,4)
    c.flip(z)
    plain(c,w,z,[(),(0,),(0,3),(1,2),(1,3),(2,3)])
    c.flip(z)
    fold(c,T,4)

def last_word(c,T,L):
    # Combine the fifth triangle with the signed cubic and a bias of 24.
    # x and y are the two complemented upper magnitude digits. The sign
    # itself is added into the parity slot when the cube is negative.
    slot=L[0]
    s=T[-1]
    cubic_low(c,T,slot)
    c.cx(s,slot)
    a,b=T[-7],T[-6]
    for q in (a,b):c.xor(q,T[-5],ONE)
    D,E,B,A=fold(c,T,4)
    y=c.and_compute(A,B)
    c.x(E); g0=c.and_compute(A,E); c.x(E)
    c.x(B); g1=c.and_compute(B,D); c.x(B)
    c.x(g1); x=c.and_compute(g0,g1); c.x(g1)
    c.cx(A,x)
    c.x(B); c.and_erase(B,D,g1); c.x(B)
    c.x(E); c.and_erase(A,E,g0); c.x(E)
    c.cx(s,x); c.cx(s,y)
    g=c.and_compute(a,x)
    c.cx(x,a)
    c.cx(g,b); c.cx(g,y)
    v=c.and_compute(b,y)
    c.cx(g,v)
    c.cx(g,y); c.cx(y,b)
    # b now holds b XOR y XOR g and a now holds a XOR x.
    c.x(a);c.and_erase(a,x,g);c.x(a)
    c.cx(s,y);c.and_erase(A,B,y)
    c.x(s)
    r=c.and_compute(v,s);c.cx(s,v)
    c.x(s)
    def clear_x():
        c.cx(s,x);c.cx(A,x)
        i,j=c.alloc(2)
        c.x(E);c.and_compute(A,E,i);c.x(E)
        c.x(B);c.and_compute(B,D,j);c.x(B)
        c.x(j);c.and_erase(i,j,x);c.x(j)
        c.x(B);c.and_erase(B,D,j);c.x(B)
        c.x(E);c.and_erase(A,E,i);c.x(E)
    start=len(c.ops)
    clear_x()
    revive=c.mirror(c.ops[start:])
    start=len(c.ops);blk=len(c.blocks)
    plus(c,[None,a,b,v,-1,-2],L,s)
    def orient(q,t):
        if q==-1:c.x(t)
    c.ops[start+1:-1]=splice(c,c.ops[start+1:-1],{-1,-2},r,orient)
    c.blocks[blk]=splice(c,c.blocks[blk],{-1,-2},r,orient)
    c.reclaim([x]); c.ops.extend(revive)
    c.x(s);c.cx(s,v);c.and_erase(v,s,r);c.x(s)
    c.reclaim([y]); c.and_compute(A,B,y); c.cx(s,y)
    c.reclaim([g]); c.x(a);c.and_compute(a,x,g);c.x(a)
    c.cx(y,b); c.cx(g,y); c.cx(g,v)
    c.and_erase(b,y,v)
    c.cx(g,y); c.cx(g,b)
    c.cx(x,a);c.and_erase(a,x,g)
    c.cx(s,y);c.and_erase(A,B,y)
    c.cx(s,x);c.cx(A,x)
    c.reclaim([g0,g1])
    c.x(E); c.and_compute(A,E,g0);c.x(E)
    c.x(B); c.and_compute(B,D,g1);c.x(B)
    c.x(g1);c.and_erase(g0,g1,x);c.x(g1)
    c.x(B); c.and_erase(B,D,g1); c.x(B)
    c.x(E); c.and_erase(A,E,g0); c.x(E)
    fold(c,T,4)
    for q in (a,b):c.xor(q,T[-5],ONE)

def majority(c,T,i):
    # p_2..p_6 at total degree 14 have disjoint endpoints.
    # floor(sum(p)/2) = MAJ(p2,p3,p4) + MAJ(p2^p3^p4,p5,p6).
    z=[None]+T[::-1]
    seq=[]
    def pair(j):
        a,b=z[j],z[14-j]
        c.cx(a,b);c.x(b);return b
    off=len(c.ops)
    a,b,d=[pair(j) for j in (2,3,4)]
    if i==1:
        c.xor(a,b,d)
        b,d=pair(5),pair(6)
    c.cx(d,a);c.cx(d,b)
    seq=c.mirror(c.ops[off:])
    t=c.and_compute(a,b)
    c.cx(d,t)
    c.ops.extend(seq)
    return t

def low_words(c,P):
    T=P[7:]; Z=[None]+T[::-1]
    slot,c0=c.alloc(2)
    L=[slot]+P[:7]
    carry=[c0]
    last_word(c,T,L+carry)
    for i in [4,3,2,1]:
        if i==2:carry+=c.alloc()
        pos=len(c.ops)
        if i>=3:
            j=9-i
            k=c.alloc()[0];c.xor(k,ONE,Z[j],Z[13-j])
        else:k=majority(c,T,i)
        inv=c.mirror(c.ops[pos:])
        terms=[Z[j] for j in range(13-i,i,-1)][:len(L)+len(carry)]
        for t in terms:
            c.cx(Z[i],t)
            if i!=1:c.x(t)
        src=terms[:]
        if i==4:src.extend([None,ONE])
        plus(c,src,L+carry,k)
        for t in terms:
            if i!=1:c.x(t)
            c.cx(Z[i],t)
        c.ops.extend(inv);c.free_([k])
    c.cx(carry[0],carry[1]);c.x(carry[0])
    cubic_low(c,T,slot)
    for j in range(1,7):c.xor(slot,Z[j],Z[13-j])
    c.xor(slot,ONE)
    for i in [1,2]:
        pos=len(c.ops)
        k=majority(c,T,i)
        inv=c.mirror(c.ops[pos:]);c.cx(k,slot);c.ops.extend(inv);c.free_([k])
    c.free_([slot])
    return T,L,carry

if __name__=='__main__':
    from survey import exact
    assert np.array_equal(correction(),exact(5,-2,14))
    c=Tape(36);c.alloc(7);c.tag('FIVE')
    T,L,C=low_words(c,list(range(19)))
    print(c.summary(),c.rows,flush=True)
    for a in range(-262144,262144,32768):
        p=np.arange(a,a+32768,dtype=np.int64)
        s=K.Sim(len(p),36)
        s.set_word(range(19),p)
        s.run(c.ops)
        u=2*(p&127)+correction()[(p>>7)+2048]
        bad=np.flatnonzero((((u>>1)&511)!=s.get_word(L[1:]+C))|s.q[L[0]])
        if len(bad):print('mismatch',a,len(bad),list(zip(p[bad[:6]],(u[bad[:6]]>>1)&511,s.get_word(L[1:]+C)[bad[:6]])),flush=True)
        assert not s.q[L[0]].any()

