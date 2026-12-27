# SPDX-License-Identifier: Apache-2.0
"""Five triangular addends. The first three require a single overflow bit."""
from core import *
from h1 import fold
from hsearch import spec
from residue import rebuild
from functools import lru_cache

@lru_cache(None)
def correction():
    return spec(8,13,4,-3,0)

def overflow(c,src,tgt,cin):
    """Top input is zero, so its returned value is the last carry.
    Repay the top outcome with a CZ while using the wire as a checkpoint.
    """
    assert src[len(tgt)-1:]==[] or src[len(tgt)-1:]==[None]
    src=src+[None]*(len(tgt)-len(src))
    i=len(c.ops)
    debts=NW.fwd(c,src,tgt,cin)
    def undo():
        top=tgt[-1]
        m=c.hmr(top)
        c.free_([top])
        c.flip(tgt[:-1])
        NW.game_add(c,src,tgt,cin,debts,len(c.free),top_phase=m)
        c.flip(tgt[:-1])
        c.reclaim([top])
    c.install(i,undo)
    ops=c.ops[i:]
    c.rows.append([c.tags[-1][1],list(tgt),src,cin,len(c.free),len(c.free)+1,
                   c.toffolis_exp(ops),c.toffolis_exp(c.rev(ops))])

def last_word(c,T,low):
    # The unsigned cubic in units of U is 0,0,0,1,1,3,4,7.
    # Its two upper bits are A*B, A*D. Signed extension negates
    # by complementing each bit and supplying the sign as a carry-in.
    s=T[-1]
    D,B,A=fold(c,T,3)
    a,b=T[-7],T[-6]
    for q in (a,b):
        c.cx(T[-5],q);c.x(q)
    x=c.and_compute(A,D); c.cx(s,x)
    y=c.and_compute(A,B); c.cx(s,y)
    v=c.and_compute(b,y)
    c.x(s)
    r=c.and_compute(v,s)
    c.cx(y,b)
    c.cx(s,v)
    # 2*(b_old+y)+4*~s+8 = 2*b + 4*v + 8*~r + 16*r.
    # The bias and parity terms are assigned separately.
    # The forward pass only needs two clean wires. Keep y rather than
    # recomputing it. On reversal the top overflow supplies the third wire.
    # A virtual complemented occurrence of r avoids an extra copy.
    from stream import splice
    start=len(c.ops);blk=len(c.blocks)
    overflow(c,[a,b,v,-1,-2],low,x)
    def orient(q,t):
        if q==-1:c.x(t)
    c.ops[start+1:-1]=splice(c,c.ops[start+1:-1],{-1,-2},r,orient)
    c.blocks[blk]=splice(c,c.blocks[blk],{-1,-2},r,orient)
    c.cx(s,v);c.cx(y,b)
    c.and_erase(v,s,r)
    c.x(s)
    c.and_erase(b,y,v)
    c.cx(s,y);c.and_erase(A,B,y)
    c.cx(s,x);c.and_erase(A,D,x)
    for q in (a,b):
        c.x(q);c.cx(T[-5],q)
    fold(c,T,3)

def cube_low(c,T,slot,erase=False):
    D,B,A=fold(c,T,3)
    c.xor(A,D,ONE)
    c.cx(A,B)
    if erase:
        # The low slot is already equal to this product plus the affine
        # part of the midpoint cube. Measure it, pay the product phase
        # while the controls are available, and pay the linear part below.
        m=c.hmr(slot)
        c.cz(A,B,m)
    else:c.ccx(A,B,slot)
    c.cx(A,B)
    c.xor(A,D,ONE)
    if erase:
        c.neg(m)
        for t in (D,B,T[-1]):c.z(t,m)
    else:c.xor(slot,ONE,D,B,T[-1])
    fold(c,T,3)

def low_words(c,P):
    T=P[7:]
    Z=[None]+T[::-1]
    c0=c.alloc()[0]
    last_word(c,T,P[:7]+[c0])
    slot=c.alloc()[0]
    start=len(c.ops)
    cube_low(c,T,slot)
    c.install(start,lambda:cube_low(c,T,slot,True))
    L=[slot]+P[:7]
    carry=[c0]
    for i in [4,3,2,1]:
        if i==2:carry+=c.alloc()
        early=i in (4,3)
        if early:
            a,b=(5,8) if i==4 else (6,7)
            # Both source digits are flipped by the same frame and
            # their parity survives. Delay the complemented XOR to
            # each use of the input carry, freeing one checkpoint.
            k=-3
        else:k=Z[1] if i==1 else ONE
        terms=[Z[j] for j in range(13-i,i,-1)][:len(L)+len(carry)]
        for t in terms:
            c.cx(Z[i],t)
            if i!=1:c.x(t)
        src=terms[:]
        if i==4:src.extend([None,ONE])
        start=len(c.ops);blk=len(c.blocks)
        (overflow if i==2 else plus)(c,src,L+carry,k)
        if early:
            def compact(ops):
                p,q=Z[a],Z[b]
                seq=[]
                for op in ops:
                    if -3 not in op:seq.append(op);continue
                    assert op[0] in ('CX','CZ') and p not in op[1:3] and q not in op[1:3]
                    seq.extend([('CX',q,p,None),('X',p,None)])
                    seq.append(tuple(p if u==-3 else u for u in op))
                    seq.extend([('X',p,None),('CX',q,p,None)])
                return seq
            c.ops[start:]=compact(c.ops[start:])
            c.blocks[blk]=compact(c.blocks[blk])
        for t in terms:
            if i!=1:c.x(t)
            c.cx(Z[i],t)

    # Add 256 and remove the temporary low parity. The total fixed
    # contribution modulo 1024 is 256 + 64 + 16 + 8 = 344 = -680.
    c.cx(carry[0],carry[1]);c.x(carry[0])
    for j in range(1,7):c.xor(slot,Z[j],Z[13-j])
    # Five complemented pair parities, one recentering unit and the sign.
    c.xor(slot,Z[1])
    start=len(c.ops)
    cube_low(c,T,slot,True)
    c.install(start,lambda:cube_low(c,T,slot))
    c.free_([slot])
    return T,L,carry



def h1(c,P):
    c.tag('FIVE')
    T,L,carry=low_words(c,P)
    slot=L[0]
    c.tag('LIFT')
    high=c.alloc(2)
    def populate():
        # Encode -C instead of C. For -1 <= C <= 8 this fits four
        # signed bits without a separate overflow-direction control.
        from program import CP
        from formulae import lift_neg
        CP.emit_acc(c,lift_neg,carry+fold(c,T,3),high,len(c.free))
        fold(c,T,3)
    init=len(c.ops)
    populate()
    # Only the second temporary in the lift has hidden dependencies.
    # Measure high[0] at inverse exit and pay its nonlinear sign lazily.
    # The affine frame and the high[1] product are still live there.
    # This gives the signed extension a different adjoint from its forward circuit.
    def release():
        from logic import evaluate
        from formulae import lift_neg as p
        xs=carry+fold(c,T,3)
        for t in high:
            c.xor(t,xs[0],xs[1],xs[4])
        # a=(c0^c1)&z2 stored directly in high[1].
        xs.append(high[1])
        m=c.hmr(high[0])
        b=high[0]
        def term(j,fn):
            g=p["gates"][j]
            evaluate(c,xs,g['left'],g['right'],fn)
        term(1,lambda x,y:c.cand_compute(x,y,b,m))
        xs.append(b)
        term(2,lambda x,y:c.cz(x,y,m))
        term(1,lambda x,y:c.cand_erase(x,y,b,m))
        term(0,lambda x,y:c.and_erase(x,y,high[1],free=False))
        fold(c,T,3)
    c.install(init,release)
    # The exact reachable correction preserves the sign. The full-domain
    # word and mask validator checks that invariant before accepting a build.
    target=T[:-1]
    c.cx(carry[0],carry[1])
    c.flip(target)
    plus(c,carry+high+[high[1]]*(len(target)-4),target)
    c.flip(target)
    c.cx(carry[0],carry[1])
    start=len(c.ops)
    p,q=c.hmr(high[0]),c.hmr(high[1])
    def undo():
        populate();c.z(high[0],p);c.z(high[1],q)
    c.install(start,undo)
    c.free_(high)
    # The same zero wire can be allocated to high[0] and the parity.
    c.reclaim([slot])
    c.xor(slot,T[0],carry[0])
    c.xor(carry[0],slot,T[0]);c.free_([carry[0]])
    c.tag('RECOVER')
    def repair():
        z=fold(c,T,5)
        c.cx(slot,T[0])
        rebuild(c,z+[L[7],T[0]],carry[1])
        c.cx(slot,T[0])
        fold(c,T,5)
    c.erase_later(carry[1],repair)
    return L+T
