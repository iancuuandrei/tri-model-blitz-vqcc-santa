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
    carry=None
    def _linear(r,z,bit=None):
        ss=[b]+([a] if r%2==0 else [])
        inv=int(r in (0,1))
        if bit is None:
            for w in ss:c.cx(w,z)
            if inv:c.x(z)
        else:
            for w in ss:c.z(w,bit)
            if inv:c.neg(bit)
    def term_enter(r):
        # Build J = eq(r-1) XOR (eq(r) AND y24) reusing carry = eq(r+1) whenever available:
        # eq(3)+eq(2)=b, eq(2)+eq(1)=a+b, eq(1)+eq(0)=1+b over GF(2).
        nonlocal carry
        z=c.alloc()[0];q=word[24]
        if carry is not None:
            t=carry;carry=None
            if r==2:c.cx(b,t)
            elif r==1:c.xor(t,b,a)
            else:c.xor(t,b,ONE)
            c.x(q);c.ccx(t,q,z);c.x(q)
            with pair(c,[a,b],r) as ab:c.and_erase(*ab,t)
        else:
            with pair(c,[a,b],r) as ab:
                t=c.and_compute(*ab)
                c.x(q);c.ccx(t,q,z);c.x(q)
                c.and_erase(*ab,t)
        _linear(r,z)
        return z
    def term_measure(r,z):
        m=c.hmr(z)
        _linear(r,z,m)
        c.free_([z])
        return m
    def term_exit(r,m,keep,m2=None):
        # Advance (l,h) at the residue boundary and repay the outgoing terminal digit(s).
        nonlocal carry
        q=word[24]
        with pair(c,[a,b],r) as ab:
            t=c.and_compute(*ab)
            c.z(t,m);c.cz(t,q,m)
            if m2 is not None:
                tl=c.and_compute(t,l)
                c.cx(tl,h)
                c.z(tl,m);c.cz(tl,q,m)
                c.z(tl,m2);c.cz(tl,q,m2)
                c.and_erase(t,l,tl)
            else:
                c.ccx(t,l,h)
            c.cx(t,l)
            if keep:carry=t
            else:c.and_erase(*ab,t)
        if r==3 and hasattr(c,'sat_phase'):c.z(h,c.sat_phase)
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
    start=len(c.ops);first(False)
    undo=c.mirror(c.ops[start:])
    del c.ops[start:]
    first(True)
    mark('initial')
    for r in (3,2,1,0):
        if r==1:switch()

        def select(g,p,J=None):
            idx=g-p
            if idx<0:idx=g
            if idx<6:return word[4*idx+(r&1)]
            if idx==6:return J
            return None
        def run_lane():
            for g in range(2):
                D=[select(g,p) for p in range(4)]
                mux(4*g+r,parts(g,D,None))
            # With p <= 2 the correction is a length-two convolution
            # of adjacent differences. For two neighbouring terms use
            # S = l e_g, A = S + h(e_g+e_{g-1}),
            # B = S + (l+h)(e_g+e_{g+1}).
            # Here e_g = d_g + d_{g-1} and addition means XOR.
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
        def emit_term_pair(J):
            # At r in (3, 2), l&h==0 and J==lin_h when h==1 (0 for r=3, a^b for r=2).
            # Fuse g=6,7 onto (J,s) in 3 T (vs 4 T) using shared l*(J^d5) + exact Clifford repairs.
            d4,d5=select(4,0),select(5,0)
            lin_h=[a,b] if r==2 else []
            lin_j=[b,a] if r==2 else [b]
            s=c.alloc()[0]
            c.cx(d5,J);c.ccx(l,J,s);c.cx(d5,J)
            c.cx(s,J)
            for w in lin_h:c.cx(w,d4)
            c.ccx(h,d4,J)
            for w in lin_h:c.cx(w,d4)
            phase(J,24+r)
            c.cx(h,l);c.ccx(l,d5,s);c.cx(h,l)
            phase(s,28+r)
            m1=c.hmr(J);m2=c.hmr(s)
            c.free_([J,s])
            _linear(r,J,m1)
            c.cz(l,d5,m1);c.cz(h,d4,m1)
            for w in lin_h:c.cz(h,w,m1)
            c.cz(h,d5,m2)
            for w in lin_j:
                c.cz(l,w,m1);c.cz(l,w,m2)
            return m1,m2
        if r==3:
            run_lane()
            mark('lane'+str(r))
            J=term_enter(r)
            m1,m2=emit_term_pair(J)
            term_exit(r,m1,keep=True,m2=m2)
        elif r==2:
            # Enter terminal immediately while carry=eq(3) is live (-1 T), fuse g=6,7 (-1 T),
            # free (J,s) so run_lane has both free wires, then repay (m1,m2) and advance (l,h).
            J=term_enter(r)
            m1,m2=emit_term_pair(J)
            mark('terminal'+str(r)+'_hi')
            run_lane()
            mark('lane'+str(r))
            term_exit(r,m1,keep=True,m2=m2)
        elif r==1:
            # Enter terminal immediately while carry=eq(2) is live (-1 T),
            # emit g=6,7, free J so run_lane has both free wires, then repay m and advance (l,h).
            J=term_enter(r)
            for g in range(6,8):
                D=[select(g,p,J) for p in range(4)]
                mux(4*g+r,parts(g,D,None))
            m=term_measure(r,J)
            mark('terminal'+str(r)+'_hi')
            run_lane()
            mark('lane'+str(r))
            term_exit(r,m,keep=True)
        else:
            lane=[select(g,0) for g in range(6)]
            if r==0:c.cx(b,lane[0])
            phase(lane[0],r)
            if r==0:c.cx(b,lane[0])
            J=term_enter(r)
            d=lane+[J]
            for i in range(6,0,-1):c.cswap(l,d[i],d[i-1])
            phase(d[1],4+r)
            for g in range(2,7):
                mux(4*g+r,[(None,[d[g]]),(h,[d[g],d[g-2]])])
            # l and h can coincide only in the two classes where J=0.
            mux(28+r,[(l,[d[0]]),(h,[d[5]])])
            mux(32+r,[(h,[d[6]])])
            for i in range(1,7):c.cswap(l,d[i],d[i-1])
            m=term_measure(r,J)
            term_exit(r,m,keep=False)
        mark('terminal'+str(r))

    c.x(l);c.cx(l,h)
    c.ops.extend(undo)
    mark('restore')
