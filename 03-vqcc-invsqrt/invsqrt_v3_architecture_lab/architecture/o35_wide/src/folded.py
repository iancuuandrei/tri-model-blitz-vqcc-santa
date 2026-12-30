# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Five triangular addends. The first three require a single overflow bit."""
from core import *
from h1 import fold
from hsearch import spec
from residue import rebuild
from functools import lru_cache

@lru_cache(None)
def correction():
    return spec(8,13,4,-3,0,linear_low=True)

@lru_cache(None)
def original_scale_profile():
    # Keep the pre-DIV2 exceptional address map derived by the parent.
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


def _game_add_m7(c, src, tgt, cin, debts, C, m8, m7a, m7b):
    src = list(src) + [None] * (len(tgt) - len(src))
    bank = list(c.free)
    c.push_cond(m8); c.push_cond(m7b)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m7b, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m7b))
    c.push_cond(m8); c.push_cond(m7b)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt)-2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m7b))
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m8))
    c.push_cond(m8); c.push_cond(m7a)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m7a, branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m8))
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m8)); c.ops.append(('INV', m7a))
    c.push_cond(m8); c.push_cond(m7a)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt)-2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m7a)); c.ops.append(('INV', m8))
    assert set(c.free) == set(bank); c.free = bank[:]

def last_word(c,T,low,m5,m6,m7a,m7b,m8):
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
    # Astra #69. Only the low five positions are needed before row 4.
    # Stash the outgoing carry in the future overflow slot. The two
    # reverse additions still use the ordinary eight-position words.
    src=[a,b,v,-1,-2,None,None,None]
    debts=NW.fwd(c,src,low[:5]+[low[-1]],x)
    debts.update({5:m5,6:m6})
    def undo():
        top=low[-1]
        # The top wire was already measured at the end of row 3.
        c.free_([top])
        c.flip(low[:-1])
        _game_add_m7(c,src,low,x,debts,len(c.free),m8,m7a,m7b)
        c.flip(low[:-1])
        c.reclaim([top])
    c.install(start,undo)
    def orient(q,t):
        if q==-1:c.x(t)
    c.ops[start+1:-1]=splice(c,c.ops[start+1:-1],{-1,-2},r,orient)
    c.blocks[blk]=splice(c,c.blocks[blk],{-1,-2},r,orient)
    f=c.ops[start:]
    c.rows.append(['FIVE',low[:5]+[low[-1]],src[:6],x,len(c.free),
                   len(c.free)+1,c.toffolis_exp(f),c.toffolis_exp(c.rev(f))])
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
    Using the affine cubic bit on row 4 releases one more inverse carry position.
    """
    T=P[7:]
    Z=[None]+T[::-1]
    c0=c.alloc()[0]
    m5,m6,m7a,m7b,m8=(c.bit() for _ in range(5))
    last_word(c,T,P[:7]+[c0],m5,m6,m7a,m7b,m8)
    L=P[:7]
    carry=[c0]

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

    def compute_c4(out=None,erase=False):
        # The folded sign in A and B cancels. Build the first operand
        # before temporarily changing Z[2] for the second operand.
        g_w=Z[2]
        c.xor(Z[12],Z[4],Z[9],Z[5],Z[8],Z[3],Z[10],Z[6],Z[7],Z[2],Z[11])
        c.xor(g_w,Z[3],Z[1],ONE)
        if erase:
            c.x(out);c.and_erase(Z[12],g_w,out)
        else:
            out=c.and_compute(Z[12],g_w);c.x(out)
        c.xor(g_w,ONE,Z[1],Z[3])
        c.xor(Z[12],Z[4],Z[9],Z[5],Z[8],Z[3],Z[10],Z[6],Z[7],Z[2],Z[11])
        return out

    def run_row(i,cin_wire):
        terms=[Z[j] for j in range(12-i,i,-1)][:len(L)+len(carry)]
        for t in terms:
            c.cx(Z[i],t)
            if i!=1:c.x(t)
        src=terms[:]
        if i==4:
            # The old constant 32 and incoming h at position 5 sum
            # to 32*(1-h) + 64*h. Carry 6 in this merged word equals
            # c6(first) XOR c6(second) XOR h by matching sum bit 6.
            # Pay h here, then pay the two c6 terms on their own replays.
            bank=c.free[:]
            i0=len(c.ops)
            h=c.alloc()[0]
            c.swap(h,c0)
            from stream import splice
            j=len(c.ops)
            debts=NW.fwd(c,src+[None,-1,-2],L+carry,cin_wire,reserved={6:m6})
            c.ops[j:]=splice(c,c.ops[j:],{-1,-2},h,
                             lambda q,t:c.x(t) if q==-1 else None)
            c.z(h,m6)
            c.ops.append(('HMR',h,m5))
            c.free_([h])
            def undo():
                c.free_([c0])
                c.flip(L)
                _game_add_m7(c,src+[None,ONE],L+carry,cin_wire,debts,
                            len(c.free),m8,m7a,m7b)
                c.flip(L)
                c.reclaim([c0])
            c.install(i0,undo,bank)
            f=c.ops[i0:]
            c.rows.append(['FIVE',L+carry,src+[None,-1,-2,None],cin_wire,len(bank)-1,
                           len(bank)+1,c.toffolis_exp(f),c.toffolis_exp(c.rev(f))])
        else:
            # Astra #69. Once an overflow wire ceases to be an operand
            # of later rows, its value is only an XOR of top carries
            # and source digits since its zero initialization. Measure
            # it once and settle that same outcome on EVERY contributing
            # row. Each reverse pass gains the line and omits its top CCX.
            target=L+carry
            top=target[-1]
            src=(src+[None]*len(target))[:len(target)]
            j=len(c.ops)
            debts=NW.fwd(c,src,target,cin_wire)
            def undo():
                if i in (1, 2):
                    c0_w = target[-2]
                    if i == 1:
                        c.ops.append(('HMR', top, m8))
                    c.free_([top])
                    if i == 1:
                        c.ops.append(('INV', m8))
                        c.push_cond(m8)
                        c.cx(c0_w, top)
                        c.cx(top, c0_w)
                        c.pop_cond()
                        c.ops.append(('INV', m8))
                        c.ops.append(('HMR', top, m7a))
                    if src[-1] is not None:
                        c.z(src[-1], m8)
                    bank = list(c.free)
                    c.push_cond(m8)
                    c.flip(target[:-1])
                    NW.game_add(c, src[:-1], target, cin_wire, debts, len(c.free), top_phase=m8, branch=False)
                    c.flip(target[:-1])
                    c.pop_cond()
                    assert set(c.free) == set(bank); c.free = bank[:]
                    c.ops.append(('INV', m8))
                    c.push_cond(m8)
                    c.free_([c0_w])
                    if src[-2] is not None:
                        c.z(src[-2], m7a)
                    c.flip(target[:-2])
                    NW.game_add(c, src[:-2], target[:-1], cin_wire, debts, len(c.free),
                                top_phase=m7a, last_debt=debts.get(len(target) - 2), branch=False)
                    c.flip(target[:-2])
                    c.reclaim([c0_w])
                    c.pop_cond()
                    c.ops.append(('INV', m8))
                    assert set(c.free) == set(bank); c.free = bank[:]
                    c.reclaim([top])
                else:
                    c.ops.append(('HMR', top, m7b))
                    c.free_([top])
                    if src[-1] is not None:
                        c.push_cond(m8); c.z(src[-1], m7b); c.pop_cond()
                        c.ops.append(('INV', m8))
                        c.push_cond(m8); c.z(src[-1], m7a); c.pop_cond()
                        c.ops.append(('INV', m8))
                    c.flip(target[:-1])
                    NW.game_add(c, src[:-1], target, cin_wire, debts, len(c.free),
                                top_phase=("split", m8, m7b, m7a), branch=False)
                    c.flip(target[:-1])
                    c.reclaim([top])
            c.install(j,undo)
            f=c.ops[j:]
            c.rows.append(['FIVE',target,src,cin_wire,len(c.free),len(c.free)+1,
                           c.toffolis_exp(f),c.toffolis_exp(c.rev(f))])
        for t in terms:
            if i!=1:c.x(t)
            c.cx(Z[i],t)

    c4_w=compute_c4()
    run_row(4,c4_w)
    compute_c4(c4_w,erase=True)

    # The low column in row three must receive the combined
    # majority. The other order reaches 256 at P=261119 or 260735
    # before the ninth output column is present.
    ma_w=fold_maj_abz()
    run_row(3,ma_w)
    fold_maj_abz(ma_w,erase=True)

    carry+=c.alloc()
    mb_w=fold_maj_b()
    run_row(2,mb_w)
    fold_maj_b(mb_w,erase=True)

    mabz_w=fold_maj_a()
    run_row(1,mabz_w)
    fold_maj_a(mabz_w,erase=True)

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
    # Astra #69. The same high word is valid on both sides of the lift.
    # Defer its phase until the c3 repair. On that branch we already have
    # high[0], leaving a separate b product only when m_h0 AND NOT g3.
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

        m_h0=c.hmr(high[0])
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
        c.z(high[0],m_h0)
        c.z(w_c2,g3)
        c.cx(high[0],target[2]);c.cx(w_c2,high[0])
        c.cz(high[0],target[2],g3)
        c.cx(w_c2,high[0]);c.cx(high[0],target[2])
        c.cx(xs2[4],high[0],g3);c.cx(xs2[1],high[0],g3);c.cx(xs2[0],high[0],g3)
        term2(2,lambda x,y:c.cand_erase(x,y,high[0],g3))
        term2(1,lambda x,y:c.cand_erase(x,y,w_b,g3))
        c.bit_store0(m_h0,g3)
        for i in (0,1,4):c.z(xs2[i],m_h0)
        term2(1,lambda x,y:c.cand_compute(x,y,w_b,m_h0))
        term2(2,lambda x,y:c.cz(x,y,m_h0))
        term2(1,lambda x,y:c.cand_erase(x,y,w_b,m_h0))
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
        c.z(high[0],p);c.z(high[1],q)
    c.install(start,undo)
    c.free_(high)
    slot=carry[0]
    c.cx(T[0],slot)
    c.tag('RECOVER')
    def repair():
        z=fold(c,T,5)
        c.cx(slot,T[0])
        rebuild(c,z+[L[6],T[0]],carry[1],high)
        c.cx(slot,T[0])
        fold(c,T,5)
    c.erase_later(carry[1],repair)
    return [slot]+L+T
