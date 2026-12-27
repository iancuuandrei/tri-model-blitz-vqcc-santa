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
    """Bit-exact carry-compressed FIVE without the explicit low parity slot.

    The 9 bit-0 inputs {q4,q5,q3,q6,q2,p1,Z1,g^Z1,1} compress into 4 carry-ins
    {c4, maj_a, maj_b, maj_abz} fed directly to rows i=4,3,2,1 (each 1 bit narrower).
    Putting c4 (needs g_w + c4_w) on row 4 gives row 3 five free wires (-1.50 T net).
    """
    T=P[7:]
    Z=[None]+T[::-1]
    c0=c.alloc()[0]
    last_word(c,T,P[:7]+[c0])
    L=P[:7]
    carry=[c0]

    def compute_g(erase=False,g_wire=None):
        D,B,A=fold(c,T,3)
        c.xor(A,D,ONE)
        c.cx(A,B)
        if erase:
            c.cx(A,B);c.xor(A,D,ONE)
            c.xor(g_wire,ONE,D,B)
            c.xor(A,D,ONE);c.cx(A,B)
            c.and_erase(A,B,g_wire)
        else:
            g_wire=c.and_compute(A,B)
        c.cx(A,B)
        c.xor(A,D,ONE)
        if not erase:
            c.xor(g_wire,ONE,D,B)
        fold(c,T,3)
        return g_wire

    def fold_maj_a(out=None,erase=False):
        c.cx(Z[4],Z[9]);c.x(Z[9])
        c.cx(Z[5],Z[8]);c.x(Z[8])
        c.cx(Z[3],Z[10]);c.x(Z[10])
        c.cx(Z[10],Z[9]);c.cx(Z[10],Z[8])
        if erase:
            c.cx(Z[10],out);c.and_erase(Z[9],Z[8],out)
        else:
            out=c.and_compute(Z[9],Z[8]);c.cx(Z[10],out)
        c.cx(Z[10],Z[8]);c.cx(Z[10],Z[9])
        c.x(Z[10]);c.cx(Z[3],Z[10])
        c.x(Z[8]);c.cx(Z[5],Z[8])
        c.x(Z[9]);c.cx(Z[4],Z[9])
        return out

    def fold_maj_b(out=None,erase=False):
        c.cx(Z[6],Z[7]);c.x(Z[7])
        c.cx(Z[2],Z[11]);c.x(Z[11])
        c.cx(Z[1],Z[12])
        c.cx(Z[12],Z[7]);c.cx(Z[12],Z[11])
        if erase:
            c.cx(Z[12],out);c.and_erase(Z[7],Z[11],out)
        else:
            out=c.and_compute(Z[7],Z[11]);c.cx(Z[12],out)
        c.cx(Z[12],Z[11]);c.cx(Z[12],Z[7])
        c.cx(Z[1],Z[12])
        c.x(Z[11]);c.cx(Z[2],Z[11])
        c.x(Z[7]);c.cx(Z[6],Z[7])
        return out

    def fold_maj_abz(out=None,erase=False):
        c.xor(Z[9],ONE,Z[4],Z[5],Z[8],Z[3],Z[10])
        c.xor(Z[12],Z[6],Z[7],Z[2],Z[11],Z[1])
        c.cx(Z[1],Z[9]);c.cx(Z[1],Z[12])
        if erase:
            c.cx(Z[1],out);c.and_erase(Z[9],Z[12],out)
        else:
            out=c.and_compute(Z[9],Z[12]);c.cx(Z[1],out)
        c.cx(Z[1],Z[12]);c.cx(Z[1],Z[9])
        c.xor(Z[12],Z[6],Z[7],Z[2],Z[11],Z[1])
        c.xor(Z[9],ONE,Z[4],Z[5],Z[8],Z[3],Z[10])
        return out

    def compute_c4(g_w,out=None,erase=False):
        c.xor(Z[12],Z[4],Z[9],Z[5],Z[8],Z[3],Z[10],Z[6],Z[7],Z[2],Z[11])
        c.cx(Z[1],g_w);c.x(g_w)
        if erase:
            c.x(out);c.and_erase(Z[12],g_w,out)
        else:
            out=c.and_compute(Z[12],g_w);c.x(out)
        c.x(g_w);c.cx(Z[1],g_w)
        c.xor(Z[12],Z[4],Z[9],Z[5],Z[8],Z[3],Z[10],Z[6],Z[7],Z[2],Z[11])
        return out

    def run_row(i,cin_wire):
        terms=[Z[j] for j in range(12-i,i,-1)][:len(L)+len(carry)]
        for t in terms:
            c.cx(Z[i],t)
            if i!=1:c.x(t)
        src=terms[:]
        if i==4:src.extend([None,ONE])
        (overflow if i==2 else plus)(c,src,L+carry,cin_wire)
        for t in terms:
            if i!=1:c.x(t)
            c.cx(Z[i],t)

    g_w=compute_g()
    c4_w=compute_c4(g_w)
    run_row(4,c4_w)
    compute_c4(g_w,c4_w,erase=True)
    compute_g(erase=True,g_wire=g_w)

    ma_w=fold_maj_a()
    run_row(3,ma_w)
    fold_maj_a(ma_w,erase=True)

    carry+=c.alloc()
    mb_w=fold_maj_b()
    run_row(2,mb_w)
    fold_maj_b(mb_w,erase=True)

    mabz_w=fold_maj_abz()
    run_row(1,mabz_w)
    fold_maj_abz(mabz_w,erase=True)

    # Add 256 (total fixed contribution modulo 1024 is 256 + 64 + 16 + 8 = 344 = -680).
    c.cx(carry[0],carry[1]);c.x(carry[0])
    return T,L,carry



def h1(c,P):
    c.tag('FIVE')
    T,L,carry=low_words(c,P)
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
    # The exact reachable correction preserves the sign. The full-domain
    # word and mask validator checks that invariant before accepting a build.
    target=T[:-1]
    c.cx(carry[0],carry[1])
    c.flip(target)
    src=carry+high+[high[1]]*(len(target)-4)
    debts=NW.fwd(c,src,target,None)
    c.flip(target)
    c.cx(carry[0],carry[1])

    # Early release of high[0] right after carry c_3 in the reverse addition:
    # high[0] is dead after bit 2, and T[8..11] still hold T_new, so measuring
    # high[0] early frees a 3rd clean wire for the upper 6 carries (L=6, C=3: 8.50 T).
    # Ghosting c_3 at the end repairs c_1, c_2, b, d under g3 (2.00 T) -> 14.00 vs 14.75 T (-0.75 T).
    def reverse_lift_and_release():
        from logic import evaluate
        from formulae import lift_neg as p
        c.cx(carry[0],carry[1])
        c.cx(carry[0],target[0])
        c1=c.alloc()[0]
        c.cx(carry[0],target[0]);c.and_compute(carry[0],target[0],c1);c.cx(carry[0],target[0])
        c.cx(carry[1],target[1]);c.cx(c1,target[1])
        if 1 in debts:c.z(c1,debts[1])
        c2=c.alloc()[0]
        c.cx(carry[1],target[1]);c.cx(c1,carry[1])
        c.and_compute(carry[1],target[1],c2)
        c.cx(c1,carry[1]);c.cx(carry[1],target[1]);c.cx(c1,c2)
        c.cx(high[0],target[2]);c.cx(c2,target[2])
        if 2 in debts:c.z(c2,debts[2])
        c3=c.alloc()[0]
        c.cx(high[0],target[2]);c.cx(c2,high[0])
        c.and_compute(high[0],target[2],c3)
        c.cx(c2,high[0]);c.cx(high[0],target[2]);c.cx(c2,c3)
        if 3 in debts:c.z(c3,debts[3])
        c.cx(c1,c2)
        c.cx(carry[1],target[1]);c.cx(c1,carry[1])
        c.and_erase(carry[1],target[1],c2)
        c.cx(c1,carry[1]);c.cx(carry[1],target[1])
        c.cx(carry[0],target[0]);c.and_erase(carry[0],target[0],c1);c.cx(carry[0],target[0])
        c.cx(carry[0],carry[1])

        xs=carry+fold(c,T,3)
        for t in high:c.xor(t,xs[0],xs[1],xs[4])
        xs.append(high[1])
        m_h0=c.hmr(high[0])
        b=high[0]
        def term(j,fn):
            g=p["gates"][j]
            evaluate(c,xs,g['left'],g['right'],fn)
        term(1,lambda x,y:c.cand_compute(x,y,b,m_h0))
        xs.append(b)
        term(2,lambda x,y:c.cz(x,y,m_h0))
        term(1,lambda x,y:c.cand_erase(x,y,b,m_h0))
        c.xor(high[1],xs[0],xs[1],xs[4])
        fold(c,T,3)
        c.free_([high[0]])

        sub_debts={k-3:m for k,m in debts.items() if k>3}
        NW.game_add(c,[high[1]]*8,target[3:],c3,sub_debts,3)

        g3=c.hmr(c3)
        c.free_([c3])
        c.reclaim([high[0]])
        w_c1,w_c2,w_b=c.alloc(3)
        c.cx(carry[0],carry[1])
        c.cx(carry[0],target[0]);c.cand_compute(carry[0],target[0],w_c1,g3);c.cx(carry[0],target[0])
        c.cx(carry[1],target[1]);c.cx(w_c1,carry[1])
        c.cand_compute(carry[1],target[1],w_c2,g3)
        c.cx(w_c1,carry[1]);c.cx(carry[1],target[1]);c.cx(w_c1,w_c2,g3)
        c.cx(carry[0],carry[1])
        xs2=carry+fold(c,T,3)
        c.xor(high[1],xs2[0],xs2[1],xs2[4])
        xs2.append(high[1])
        def term2(j,fn):
            g=p["gates"][j]
            evaluate(c,xs2,g['left'],g['right'],fn)
        term2(1,lambda x,y:c.cand_compute(x,y,w_b,g3))
        xs2.append(w_b)
        term2(2,lambda x,y:c.cand_compute(x,y,high[0],g3))
        c.cx(xs2[0],high[0],g3);c.cx(xs2[1],high[0],g3);c.cx(xs2[4],high[0],g3)
        c.z(w_c2,g3)
        c.cx(high[0],target[2]);c.cx(w_c2,high[0])
        c.cz(high[0],target[2],g3)
        c.cx(w_c2,high[0]);c.cx(high[0],target[2])
        c.cx(xs2[4],high[0],g3);c.cx(xs2[1],high[0],g3);c.cx(xs2[0],high[0],g3)
        term2(2,lambda x,y:c.cand_erase(x,y,high[0],g3))
        term2(1,lambda x,y:c.cand_erase(x,y,w_b,g3))
        term2(0,lambda x,y:c.and_erase(x,y,high[1],free=False))
        fold(c,T,3)
        c.cx(carry[0],carry[1])
        c.cx(w_c1,w_c2,g3)
        c.cx(carry[1],target[1]);c.cx(w_c1,carry[1])
        c.cand_erase(carry[1],target[1],w_c2,g3)
        c.cx(w_c1,carry[1]);c.cx(carry[1],target[1])
        c.cx(carry[0],target[0]);c.cand_erase(carry[0],target[0],w_c1,g3);c.cx(carry[0],target[0])
        c.cx(carry[0],carry[1])
        c.free_([w_c1,w_c2,w_b])

    c.install(init,reverse_lift_and_release)
    start=len(c.ops)
    p,q=c.hmr(high[0]),c.hmr(high[1])
    def undo():
        populate();c.z(high[0],p);c.z(high[1],q)
    c.install(start,undo)
    c.free_(high)
    slot=carry[0]
    c.cx(T[0],slot)
    c.tag('RECOVER')
    def repair():
        z=fold(c,T,5)
        c.cx(slot,T[0])
        rebuild(c,z+[L[6],T[0]],carry[1])
        c.cx(slot,T[0])
        fold(c,T,5)
    c.erase_later(carry[1],repair)
    return [slot]+L+T
