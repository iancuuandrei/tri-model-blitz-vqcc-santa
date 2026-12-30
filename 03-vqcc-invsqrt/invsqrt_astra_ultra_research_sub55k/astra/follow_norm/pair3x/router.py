# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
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
            alt=((y>>((r-k)&3))&1) if g==1 else ((y>>23)&1)
            w=np.where(p==3,(w&~(1<<j))|(alt<<j),w)
    # Complement the lowest cyclic copy when the next low scale bit
    # is one. This changes a phase feature and requires a fresh LP.
    # Position zero is tapped directly at the final MAIN decision.
    kc=np.minimum(k,7)
    a=(y&1)^((kc>>0)&1)^((kc>>1)&1)
    return (w&~1)|a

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
        if j==0:return  # already emitted in mainstage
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
                if r==3 and hasattr(c,'seven_debt'):
                    settle_seven(c,tl)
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
            # fuse g=6,7 in 3 T (vs 4 T) using s = l&(J^d5) -> J' = J^s, emit g=7 on s,
            # free s, emit g=6 via 1-T mux on J', then repay (m1,m2) via tl in term_exit(1).
            J=term_enter(r)
            d4,d5=select(4,0),select(5,0)
            s=c.alloc()[0]
            c.cx(d5,J);c.ccx(l,J,s);c.cx(d5,J)
            c.cx(s,J)
            c.cx(h,l);c.ccx(l,d5,s);c.cx(h,l)
            phase(s,28+r)
            m2=c.hmr(s);c.free_([s])
            mux(24+r,[(None,[J]),(h,[J,d4])])
            m1=c.hmr(J);c.free_([J])
            _linear(r,J,m1)
            c.cz(l,d5,m1);c.cz(h,d5,m2)
            for bit in (m1,m2):
                c.z(l,bit);c.cz(l,b,bit)
            mark('terminal'+str(r)+'_hi')
            run_lane()
            mark('lane'+str(r))
            term_exit(r,m1,keep=True,m2=m2)
        else:
            lane=[select(g,0) for g in range(6)]
            if r==0:c.cx(b,lane[0])
            phase(lane[0],r)
            if r==0:c.cx(b,lane[0])
            d=lane
            for i in range(5,0,-1):c.cswap(l,d[i],d[i-1])
            phase(d[1],4+r)
            for g in range(2,6):
                mux(4*g+r,[(None,[d[g]]),(h,[d[g],d[g-2]])])
            J=term_enter(r)
            # l and h can coincide only where J=0 (k=9).
            mux(28+r,[(l,[J]),(h,[d[5]])])
            # Fuse (g=6, g=8) via s = l&(J^d[0]) -> J' = J^s = (J if l=0 else d[0]);
            # repay both l*(t&~y24) cubic terms for 0 extra T via tl in term_exit(0).
            s=c.alloc()[0]
            c.cx(d[0],J);c.ccx(l,J,s);c.cx(d[0],J)
            c.cx(s,J)
            m2=c.hmr(s);c.free_([s])
            mux(32+r,[(h,[J])])
            mux(24+r,[(None,[J]),(h,[J,d[4]])])
            m=c.hmr(J);c.free_([J])
            _linear(r,J,m)
            for bit in (m2,m):
                c.cz(l,d[0],bit)
                c.z(l,bit);c.cz(l,a,bit);c.cz(l,b,bit)
            for i in range(1,6):c.cswap(l,d[i],d[i-1])
            term_exit(r,m,keep=False,m2=m2)
        mark('terminal'+str(r))

    c.x(l);c.cx(l,h)
    c.ops.extend(undo)
    mark('restore')


def settle_seven(c,t):
    """Repay the first cofactor on the k=7 branch only.
    At k=7 the first permutation is (u,v,x,y) -> (y,u,x+u,y+v).
    Pull both factors back through that permutation and use a guarded CCZ.
    """
    from logic import factors,evaluate
    wires,q1,m=c.seven_debt
    lin,pairs=factors(q1[1])
    assert len(pairs)==1
    def pull(form):
        v=set()
        for i in form:
            if i>=24 or i<0:v.symmetric_difference_update([i]);continue
            base=i&~3
            col=((1,),(0,3),(1,2),(0,))[i&3]
            v.symmetric_difference_update(base+j for j in col)
        return sorted(v)
    for i in pull(lin):
        if i<0:c.z(t,m)
        else:c.cz(t,wires[i],m)
    A,B=pairs[0]
    evaluate(c,wires,pull(A),pull(B),lambda a,b:c.ccz(t,a,b,cond=m))
