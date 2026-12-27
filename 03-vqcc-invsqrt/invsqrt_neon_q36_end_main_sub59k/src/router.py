# SPDX-License-Identifier: Apache-2.0
"""Four residues of k, streamed in pairs with the original parity lines retained."""
from core import *
from lanes import pair,step
from contextlib import contextmanager

def observable(y,k):
    w=y<<k
    for j in range(10):
        w|=(((y>>((j&~3)+((j-k)&3)))&1)&(k>j)).astype(np.int64)<<j
    for r in (0,1):
        p=(k+3-r)>>2
        for g in (1,2):
            j=4*g+r
            alt=((y>>((r-k)&3))&1) if g==1 else 0
            w=np.where(p==3,(w&~(1<<j))|(alt<<j),w)
    # Complement the lowest cyclic copy when the next low scale bit
    # is one. This changes a phase feature and requires a fresh LP.
    return w^((k>>1)&1)

def route(c,F,word,coeff,profile=None):
    assert len(c.free)==2 and len(word)==25
    phase_slots=set(c.free+word[:2])
    a,b,l,h=F
    def mark(n):
        if profile is not None:profile.append((n,c.toffolis_exp()))
    def phase(t,j):
        if j==35:c.z(t);return
        if j==34:c.zp(t,1<<62);return
        if j==33:
            if coeff['add_t']:c.x(t)
            c.zp(t,-(1<<61) if coeff['add_t'] else 1<<61)
            if coeff['add_t']:c.x(t)
            return
        ang=coeff['angles'][j]
        if ang==0:return
        # Two first-group data lines and two temporaries carry all of the
        # fine phases. A singleton on another line needs only a CNOT pair.
        if t not in phase_slots:
            w=c.alloc()[0];assert w in phase_slots
            c.cx(t,w);phase(w,j);c.cx(t,w);c.free_([w])
            return
        inv=coeff['mask'][j]
        if inv:c.x(t)
        c.zp(t,-ang if inv else ang)
        if inv:c.x(t)
    if coeff['add_t']:
        t=c.alloc()[0];c.x(t);c.zp(t,1<<62);c.x(t);c.free_([t])
    def first(hi):
        if hi:c.x(b)
        for i in range(0,24,4):
            u,v,x,y=word[i:i+4]
            c.cx(u,x);c.cx(v,y)
            c.ccx(b,x,u)
            c.cx(a,b);c.ccx(b,y,v);c.cx(a,b)
            c.cswap(a,u,v)
        if hi:c.x(b)
    def switch():
        # Both selected lines need a*(x XOR y), so use just one product.
        for i in range(0,24,4):
            u,v,x,y=word[i:i+4]
            c.cx(u,v);c.cx(x,y)
            c.ccx(a,y,u)
            c.cx(x,y);c.cx(u,v)
            c.cx(x,u);c.cx(y,v)
    # Dispatch never exceeds nine. Only residue zero can need a fourth shift.
    # Stream residues in order 3 -> 2 -> 0 -> 1 so eq(r) chains through linear
    # differences (eq(3)+eq(2)=b, eq(2)+eq(0)=1+a, eq(0)+eq(1)=1+b), high shifts
    # p(2)->p(0) and p(1)->p(3) use linear triggers (a+b and b), and the final
    # terminal measurement m1 is repaid conditionally (0.5 expected Toffolis).
    q=word[24]
    def linear(r,z,bit=None):
        ss=[b]+([a] if r%2==0 else [])
        inv=int(r in (0,1))
        if bit is None:
            for w in ss:c.cx(w,z)
            if inv:c.x(z)
        else:
            for w in ss:c.z(w,bit)
            if inv:c.neg(bit)
    def make_J(r,t):
        z=c.alloc()[0]
        c.x(q);c.ccx(t,q,z);c.x(q)
        with pair(c,[a,b],r) as ab:c.and_erase(*ab,t)
        linear(r,z)
        return z
    def drop_J(r,z):
        m=c.hmr(z)
        linear(r,z,m)
        c.free_([z])
        return m
    def parts(g,D,cond):
        def xor(L):
            v=set()
            for u in L:
                if u is not None:v.symmetric_difference_update([u])
            return sorted(v)
        ans=[]
        for ctrl,v in [(None,xor([D[0]])),(l,xor([D[0],D[1]])),(h,xor([D[0],D[2]])),(cond,xor(D))]:
            if v:ans.append((ctrl,v))
        if cond is None:ans=[(j,v) for j,v in ans if j is not None] + ([(None,[D[0]])] if D[0] is not None else [])
        return ans
    def apply(t,ops,m=None):
        for ctl,v in ops:
            if ctl is None:
                for u in v:
                    if m is None:c.cx(u,t)
                    else:c.z(u,m)
            else:
                for u in v[1:]:c.cx(u,v[0])
                if m is None:c.ccx(ctl,v[0],t)
                else:c.cz(ctl,v[0],m)
                for u in v[1:]:c.cx(u,v[0])
    def mux(j,ops):
        if len(ops)==1 and ops[0][0] is None and len(ops[0][1])==1:
            phase(ops[0][1][0],j);return
        if j==35:
            for ctl,vs in ops:
                for v in vs:
                    if ctl is None:c.z(v)
                    else:c.cz(ctl,v)
            return
        if j==34 and len(ops)==1 and not coeff.get('one_direct_t',False):
            ctl,(v,)=ops[0]
            c.zp(ctl,1<<61);c.zp(v,1<<61)
            c.cx(ctl,v);c.zp(v,-(1<<61));c.cx(ctl,v)
            return
        t=c.alloc()[0];apply(t,ops)
        phase(t,j);m=c.hmr(t);apply(t,ops,m)
        c.free_([t])
    def lane_low(r):
        def select(g,p):
            idx=g-p
            if idx<0:idx=g
            return word[4*idx+(r&1)]
        for g in range(2):
            D=[select(g,p) for p in range(4)]
            mux(4*g+r,parts(g,D,None))
        # With p <= 2 the correction is a length-two convolution
        # of adjacent differences.
        for g in (2,4):
            a0,b0,c0,d0=[select(k,0) for k in range(g-2,g+2)]
            c.cx(b0,c0)
            share=c.and_compute(l,c0)
            c.cx(b0,c0)
            mux(4*g+r,[(None,[c0,share]),(h,[a0,c0])])
            c.cx(h,l)
            mux(4*(g+1)+r,[(None,[d0,share]),(l,[b0,d0])])
            c.cx(h,l)
            c.cx(b0,c0)
            c.and_erase(l,c0,share)
            c.cx(b0,c0)
    def lane_high(r,J):
        def select(g,p):
            idx=g-p
            if idx<0:idx=g
            if idx<6:return word[4*idx+(r&1)]
            if idx==6:return J
            return None
        for g in range(6,8):
            D=[select(g,p) for p in range(4)]
            mux(4*g+r,parts(g,D,None))
    start=len(c.ops);first(False)
    undo=c.mirror(c.ops[start:])
    del c.ops[start:]
    first(True)
    mark('initial')

    # --- Residue r = 3 ---
    lane_low(3)
    mark('lane3')
    with pair(c,[a,b],3) as ab:t=c.and_compute(*ab)
    J=make_J(3,t)
    lane_high(3,J)
    m3=drop_J(3,J)
    with pair(c,[a,b],3) as ab:
        t=c.and_compute(*ab)
        c.z(t,m3);c.cz(t,q,m3)
        c.ccx(t,l,h);c.cx(t,l)
    if hasattr(c,'sat_phase'):c.z(h,c.sat_phase)
    mark('terminal3')

    # --- Residue r = 2 (t currently holds eq(3); eq(3)^b = eq(2)) ---
    c.cx(b,t)
    J=make_J(2,t)
    lane_high(2,J)
    m2=drop_J(2,J)
    lane_low(2)
    mark('lane2')
    # Advance p(2) -> p(0) via linear trigger a^b = eq(2)^eq(1).
    c.cx(a,b);c.ccx(b,l,h);c.cx(b,l);c.cx(a,b)
    with pair(c,[a,b],2) as ab:
        t=c.and_compute(*ab)
        c.z(t,m2);c.cz(t,q,m2)
    mark('terminal2')

    # Switch cyclic stream from (r=2,3) to (r=0,1); t=eq(2) stays live.
    switch()

    # --- Residue r = 0 (t currently holds eq(2); eq(2)^~a = eq(0)) ---
    lane0=[word[4*g] for g in range(6)]
    c.cx(b,lane0[0])
    phase(lane0[0],0)
    c.cx(b,lane0[0])
    c.x(t);c.cx(a,t)
    J=make_J(0,t)
    d=lane0+[J]
    for i in range(6,0,-1):c.cswap(l,d[i],d[i-1])
    phase(d[1],4)
    for g in range(2,7):
        mux(4*g,[(None,[d[g]]),(h,[d[g],d[g-2]])])
    # l and h can coincide only in the two classes where J=0.
    mux(28,[(l,[d[0]]),(h,[d[5]])])
    mux(32,[(h,[d[6]])])
    for i in range(1,7):c.cswap(l,d[i],d[i-1])
    m0=drop_J(0,J)
    with pair(c,[a,b],0) as ab:
        t=c.and_compute(*ab)
        c.z(t,m0);c.cz(t,q,m0)
    # Convert eq(0) -> eq(1) via ~b and decrement p(0) -> p(1).
    c.x(t);c.cx(b,t)
    c.cx(t,l);c.ccx(t,l,h)
    mark('terminal0')

    # --- Residue r = 1 (t currently holds eq(1)) ---
    J=make_J(1,t)
    lane_high(1,J)
    m1=drop_J(1,J)
    # Repay m1 conditionally (0.5 expected Toffolis) before lane_low(1) rotations.
    with pair(c,[a,b],1) as ab:
        t=c.alloc()[0]
        c.cand_compute(*ab,t,m1)
        c.z(t,m1);c.cz(t,q,m1)
        c.cand_erase(*ab,t,m1)
        c.free_([t])
    lane_low(1)
    mark('lane1')
    # Restore p(1) -> p(3) via b.
    c.cx(b,l);c.ccx(b,l,h)
    mark('terminal1')

    c.ops.extend(undo)
    mark('restore')
