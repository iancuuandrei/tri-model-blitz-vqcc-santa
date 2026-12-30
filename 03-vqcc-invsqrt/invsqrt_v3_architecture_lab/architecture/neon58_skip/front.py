# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Centered square root continued in absolute positions, then tapered odd division."""

from core import *


def _compute_s_carry(c, NW, src_i, tgt_i, prev_lit, debt=None):
    f = NW._form_s(src_i, tgt_i, prev_lit)
    assert f[0] == "and", f"Expected AND form, got {f}"
    _, xw, yw, ops = f
    t = c.alloc(1)[0]
    NW._emit(c, ops)
    c.and_compute(xw, yw, t)
    NW._emit(c, ops[::-1])
    NW._xor_lit(c, prev_lit, t)
    if debt is not None:
        c.z(t, debt)
    return t

def _erase_s_carry(c, NW, src_i, tgt_i, prev_lit, t):
    NW._xor_lit(c, prev_lit, t)
    f = NW._form_s(src_i, tgt_i, prev_lit)
    assert f[0] == "and", f"Expected AND form, got {f}"
    _, xw, yw, ops = f
    NW._emit(c, ops)
    c.and_erase(xw, yw, t)
    NW._emit(c, ops[::-1])


def front_start(c):
    X = list(range(22))
    c.tag("NORM")
    F = norm_root.st_norm(c, X)
    c.tag("ROOT")
    root.st_root(c, X, 7)
    c.tag("CENTRE")
    root.st_centre(c, X, 7)
    return F, X[:15], X[15:]


def mux(c, a, b, ctl, ref=None, inv=False):
    # Return a XOR ((b XOR a) AND (ctl XOR ref XOR inv)).
    i = len(c.ops)
    c.xor(ctl, ref, ONE if inv else None)
    if a == ONE:
        c.x(b)
    else:
        c.cx(a, b)
    t = c.and_compute(b, ctl)
    if a == ONE:
        c.x(b)
    else:
        c.cx(a, b)
    c.xor(ctl, ref, ONE if inv else None)
    c.xor(t, a)
    return t, c.mirror(c.ops[i:])


def div1(c, delta, v):
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    history = []
    # The inverse traverses 7 before 6. Allocate this outcome before either
    # row is assembled. Its phase will be paid while carry 2 of row 6 is live.
    cross = c.bit()

    # Carry inputs are expressed in terms of sign bits, not physical addresses.
    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)

        def dig(k):
            if k == 13 - j:
                return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)

        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            # Two occurrences of the same sign on successive levels
            # have opposite orientations. Lower both onto its only wire.
            bits[:2] = [ONE, -1]
            assert bits[2]==a
            bits[2]=-2
        cin = None
        clear = []
        neg = []
        if j <= 2:
            neg = bits[2 : 2 + j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5:
                cin = dig(p - 1)
                neg.append(cin)
            elif j == 6:
                cin = a
            elif j <= 15:
                # The mux is the carry of one extra, reversible position:
                # MAJ(x,y,x^m)=x^((x^y)&m). Its sum is y^m.
                # This keeps its wire in the inverse carry bank.
                x,y=dig(-7),dig(-6)
                flip=[dig(k) for k in (-7,-6) if k+j<6]
                for w in tgt:c.xor(w,ONE,a)
                c.flip(neg)
                c.flip(flip)
                c.xor(a,x,sig[6],ONE if sig[6] in flip else None)
                if low:NW.game_add(c,[x]+bits,[y]+tgt,a,{},len(c.free))
                elif j == 7:
                    src_f = [x] + bits
                    tgt_f = [y] + tgt
                    pos7 = len(c.ops)
                    d7 = NW.fwd(c, src_f, tgt_f, a)
                    def undo_div1_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, x=x, y=y, rm5=tgt[0], rm4=tgt[1], rm3=tgt[2]):
                        # Free affine carries c1,c2,c3 + early wire release of rm5,rm3 +
                        # generalized Theorem 3 HMR+CCZ (live-wire cin) erasure of c4 from c2 on rm4 (-0.50 T net).
                        c.flip(tgt_f)
                        # Bit 0: restore y = ~pre_0
                        NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                        # Bit 1: transform rm5 in-place to c1, pay d7[1], erase via HMR+CZ (0 T) & free rm5
                        c.xor(rm5, a, x, y, src_f[1])
                        if 1 in d7: c.z(rm5, d7[1])
                        m1 = c.hmr(rm5)
                        c.free_([rm5])
                        c.z(a, m1)
                        c.x(y); c.cx(a, x); c.cx(a, y)
                        c.cz(x, y, m1)
                        c.cx(a, y); c.cx(a, x); c.x(y)
                        # Bit 2: transform rm4 in-place to c2, pay d7[2] (keep c2 on rm4)
                        c.xor(rm4, ONE, a, x, src_f[1], src_f[2])
                        if 2 in d7: c.z(rm4, d7[2])
                        # Bit 3: transform rm3 in-place to c3, pay d7[3]
                        c.xor(rm3, a, x, y, src_f[1], src_f[2], src_f[3])
                        if 3 in d7: c.z(rm3, d7[3])
                        # Compute w_c4 = MAJ(src_f[3], pre_3, c3) onto clean wire (1 ANDC), pay d7[4]
                        c.xor(a, ONE, x, y, src_f[1], src_f[2])
                        c.cx(rm3, src_f[3]); c.cx(rm3, a)
                        w_c4 = c.and_compute(src_f[3], a)
                        c.cx(rm3, w_c4)
                        c.cx(rm3, a); c.cx(rm3, src_f[3])
                        c.xor(a, ONE, x, y, src_f[1], src_f[2])
                        if 4 in d7: c.z(w_c4, d7[4])
                        # Erase c3 on rm3 using c2 on rm4 (0 T and_erase) & free rm3 -> C = 6 for L = 8!
                        c.xor(a, x, src_f[1])
                        c.cx(rm4, rm3)
                        c.cx(rm4, src_f[2]); c.cx(rm4, a)
                        c.and_erase(src_f[2], a, rm3)
                        c.cx(rm4, a); c.cx(rm4, src_f[2])
                        c.xor(a, x, src_f[1])
                        # Upper adder: L = 8 carries in C = 6 clean wires (10.00 T)
                        NW.game_add(c, src_f[4:], tgt_f[4:], w_c4, {k-4:m for k,m in d7.items() if k>4}, len(c.free))
                        # Erase w_c4 = c4 from c2 on rm4 via generalized Theorem 3 HMR+CCZ (0.50 T)
                        m4 = c.hmr(w_c4)
                        c.free_([w_c4])
                        c.z(rm4, m4)
                        c.xor(a, ONE, x, y, src_f[1], src_f[2])
                        c.cx(rm4, src_f[3]); c.cx(rm4, a)
                        c.cz(src_f[3], a, m4)
                        c.cx(rm4, a); c.cx(rm4, src_f[3])
                        c.xor(a, ONE, x, y, src_f[1], src_f[2])
                        c.xor(src_f[3], ONE, a, x, y, src_f[1], src_f[2])
                        c.cx(rm4, src_f[2])
                        c.xor(a, x, src_f[1], rm4)
                        c.ccz(src_f[3], src_f[2], a, m4)
                        c.xor(a, x, src_f[1], rm4)
                        c.cx(rm4, src_f[2])
                        c.xor(src_f[3], ONE, a, x, y, src_f[1], src_f[2])
                        # Erase c2 on rm4 via cross (paid for 0 T in j=6)
                        c.ops.append(("HMR", rm4, cross))
                        c.free_([rm4])
                        # Reclaim rm3, rm4, rm5 and restore ~pre_3, ~pre_2, ~pre_1
                        c.reclaim([rm3]); c.xor(rm3, a, x, y, src_f[1], src_f[2])
                        c.reclaim([rm4]); c.xor(rm4, ONE, a, x, src_f[1])
                        c.reclaim([rm5]); c.xor(rm5, a, x, y)
                        c.flip(tgt_f)
                    c.install(pos7, undo_div1_j7)
                    f7 = c.ops[pos7:]
                    c.rows.append(["DIV1", tgt_f, src_f, a, len(c.free), len(c.free), c.toffolis_exp(f7), c.toffolis_exp(c.rev(f7))])
                else:plus(c,[x]+bits,[y]+tgt,a)
                c.xor(a,x,sig[6],ONE if sig[6] in flip else None)
                c.xor(y,a,sig[6],ONE if sig[6] in flip else None)
                c.flip(flip)
                c.flip(neg)
                for w in tgt:c.xor(w,ONE,a)
                return
            else:
                cin = dig(-6)

        # When one of the source digits is also the frame, flip it only inside the frame.
        def frame():
            for t in tgt:
                c.xor(t, ONE, a)

        frame()
        neg=[z for z in neg if z!=-2]
        c.flip(neg)
        start=len(c.ops);blk=len(c.blocks)
        if j == 5:
            pos5 = len(c.ops)
            d5 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                NW._xor_src(c, bits[1], tgt[1]); c.cx(c1, tgt[1])
                c2 = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), d5.get(2))
                c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                NW.game_add(c, bits[2:], tgt[2:], c2, {k-2:m for k,m in d5.items() if k>2}, len(c.free))
                c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), c2)
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos5, undo_div1_j5)
            f5 = c.ops[pos5:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f5), c.toffolis_exp(c.rev(f5))])
        elif j == 6:
            pos6 = len(c.ops)
            d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                # Free affine carry c1 + early release of tgt[0],tgt[1] + cross settlement +
                # generalized Theorem 3 HMR+CCZ (live-wire cin) erasure of c2 (-0.50 T net).
                c.flip(tgt)
                # Bit 0: restore tgt[0] = ~pre_0, zero & free
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c.xor(tgt[0], ONE, s5, s4, a); c.free_([tgt[0]])
                # Bit 1: transform tgt[1] in-place to c1, pay d6[1]
                c.xor(tgt[1], a, s4, bits[0], bits[1])
                if 1 in d6: c.z(tgt[1], d6[1])
                # Compute w_c2 = MAJ(bits[1], pre_1, c1) onto clean wire (1 ANDC), pay d6[2]
                c.xor(s4, ONE, a, bits[0])
                c.cx(tgt[1], bits[1]); c.cx(tgt[1], s4)
                w_c2 = c.and_compute(bits[1], s4)
                c.cx(tgt[1], w_c2)
                c.cx(tgt[1], s4); c.cx(tgt[1], bits[1])
                c.xor(s4, ONE, a, bits[0])
                if 2 in d6: c.z(w_c2, d6[2])
                # Pay cross (c2 of row 7) while both c1 (tgt[1]) and c2 (w_c2) are live (0 T)!
                s_top = tgt[-1]
                c.neg(cross)
                for u, wv in ((cin, s5), (cin, s4), (s5, s4)):
                    c.cz(u, wv, cross)
                for u in (s5, bits[1], bits[2], tgt[2], tgt[1], w_c2):
                    c.cz(s_top, u, cross)
                # Erase c1 on tgt[1] via HMR+CZ (0 T) & free tgt[1] -> C = 8 for L = 8!
                m1 = c.hmr(tgt[1])
                c.free_([tgt[1]])
                c.z(cin, m1)
                c.cx(cin, bits[0]); c.cx(s4, s5)
                c.cz(bits[0], s5, m1)
                c.cx(s4, s5); c.cx(cin, bits[0])
                # Upper adder: L = 8 carries in C = 8 clean wires (9.00 T, 0.00 overhead!)
                NW.game_add(c, bits[2:], tgt[2:], w_c2, {k-2:m for k,m in d6.items() if k>2}, len(c.free))
                # Erase w_c2 = c2 via generalized Theorem 3 HMR+CCZ from live-wire cin (0.50 T)
                m2 = c.hmr(w_c2)
                c.free_([w_c2])
                c.z(cin, m2)
                c.xor(s4, ONE, bits[0])
                c.cx(cin, bits[1])
                c.cz(bits[1], s4, m2)
                c.cx(cin, bits[1])
                c.xor(s4, ONE, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                c.cx(cin, bits[0]); c.cx(s4, s5)
                c.ccz(bits[1], bits[0], s5, m2)
                c.cx(s4, s5); c.cx(cin, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                # Reclaim tgt[1], tgt[0] and restore ~pre_1, ~pre_0
                c.reclaim([tgt[1]]); c.xor(tgt[1], a, s4, bits[0])
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, s5, s4, a)
                c.flip(tgt)
            c.install(pos6, undo_div1_j6)
            f6 = c.ops[pos6:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f6), c.toffolis_exp(c.rev(f6))])
        else:
            plus(c, bits, tgt, cin)
        if j<=2:
            from stream import splice
            def emit(slot,w):
                if slot==-2:c.x(w)
            c.ops[start+1:-1]=splice(c,c.ops[start+1:-1],{-1,-2},a,emit)
            c.blocks[blk]=splice(c,c.blocks[blk],{-1,-2},a,emit)
        c.flip(neg)
        frame()
        if clear:
            c.ops.extend(clear)
            c.free_([cin])

    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)

        def dig(k):
            if k == 13 - j:
                return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)

        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    for j in range(1, 14):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], ONE, sig[4], sig[3])
            c.x(r[-2])
        if j == 6:
            r[-3] = c.alloc()[0]
            c.xor(r[-3], ONE, sig[5], sig[4])
        if j == 7:
            r[-4], r[-5] = c.alloc(2)
            c.xor(r[-4], sig[6], sig[4])
            c.xor(r[-5], sig[6], sig[5])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        step(j, [r[k] for k in range(p, 15 - j)])

    # Carry the first two low columns across four reverse additions.
    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(14, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 15:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
        else:
            cin = dig(-6)
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4])
        c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 14):
            step(j, [r[-5], r[-4]], True)

        # The continued root now takes the first discarded bit in rows
        # 16 and 17. Keep the two virtual carry-ins for 14 and 15 and the
        # first arithmetic carries for rows 15 through 17 on five lines.
        kept = {}
        for j in (14,15,16,17):
            a,p,dig,bits,neg=_step_params(j)
            low=[r[-5],r[-4]]
            for w in low:c.xor(w,ONE,a)
            c.flip(neg)
            if j<16:
                x,y=dig(-7),dig(-6)
                c.cx(x,y)
                c.cx(sig[6],a)
                cb=c.and_compute(a,y)
                c.cx(sig[6],a);c.cx(x,y)
                c.cx(x,cb)
            else:cb=dig(-6)
            c.cx(cb,bits[0]);c.cx(cb,low[0])
            if j>14:
                carry=c.and_compute(bits[0],low[0])
                c.cx(cb,carry)
                c.xor(low[1],bits[1],carry)
            else:
                carry=None
                c.ccx(bits[0],low[0],low[1])
                c.xor(low[1],bits[1],cb)
            c.cx(cb,low[0]);c.cx(cb,bits[0])
            c.xor(low[0],bits[0],cb)
            c.flip(neg)
            for w in low:c.xor(w,ONE,a)
            kept[j]=(cb,carry)
        c.z(r[-5],b0)
        c.z(r[-4],b1)
        for j in (17,16,15,14):
            a,p,dig,bits,neg=_step_params(j)
            cb,carry=kept[j]
            tgt=[r[k] for k in range(p,15-j)]
            debts=debts_tail[j]
            virtual=int(j<16)
            for w in tgt:c.xor(w,ONE,a)
            c.flip(neg);c.flip(tgt)
            if virtual:c.z(cb,debts[1])
            n=virtual+int(carry is not None)
            remaining={s-n:m for s,m in debts.items() if s>n}
            if carry is not None:
                c.z(carry,debts[n])
                NW.game_add(c,bits[1:],tgt[1:],carry,remaining,len(c.free))
                c.xor(tgt[0],bits[0],cb)
            else:
                NW.game_add(c,bits,tgt,cb,remaining,len(c.free))
            c.flip(tgt)
            if carry is not None:
                c.cx(cb,carry);c.cx(cb,bits[0]);c.cx(cb,tgt[0])
                c.and_erase(bits[0],tgt[0],carry)
                c.cx(cb,tgt[0]);c.cx(cb,bits[0])
            if virtual:
                x,y=dig(-7),dig(-6)
                c.cx(x,cb);c.cx(x,y)
                c.cx(sig[6],a)
                c.and_erase(a,y,cb)
                c.cx(sig[6],a);c.cx(x,y)
            c.flip(neg)
            for w in tgt:c.xor(w,ONE,a)

    c.install(bundle_start, restore_bundle)
    c.tag("DIV1_LOW")
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]


def div2(c, D, v):
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(D[-1], sign)
    u = dict(enumerate(D + [sign]))
    div = [ONE] + v + [ONE]
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        if j <= 9:
            cin = None
        elif j == 10:
            cin = s
        else:
            cin = v[0]
        if j == 1:
            # The first sign is a copy. The top target is constant
            # after framing, so discard it before rebuilding the bank.
            for z in win: c.xor(z, ONE, s)
            pos = len(c.ops)
            debts = NW.fwd(c, div, win, None)

            def undo_first(win=win, debts=debts):
                top = win[-1]
                bit = c.hmr(top)
                c.neg(bit)
                c.free_([top])
                low = win[:-1]
                c.flip(low)
                # Fixed-width first row. Keep the low three of the
                # seven inverse carries across the scale boundary.
                # The leading 1 of div makes c1 the complement of sum0.
                keep = c.scale_holds
                c.free[:] = [w for w in c.free if w not in keep] + keep[::-1]
                c.x(low[0])
                cw = {1: ("w", low[0], 1)}
                for i in range(1, 9):
                    NW._xor_src(c, div[i], low[i])
                    NW._xor_lit(c, cw[i], low[i])
                    if i < 8:
                        p = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i+1))
                        cw[i+1] = ("w", p, 0)
                assert [cw[i][1] for i in (2,3,4)] == keep
                # Only a measurement sign is due for the old top bit.
                t = cw[8][1]
                c.z(t, bit)
                c.x(t); c.x(low[8])
                c.cz(t, low[8], bit)
                c.x(t); c.x(low[8])
                for i in (7,6,5,4):
                    _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i+1][1])
                # The caller owns these three values until the classifier
                # has paid their phases. No intervening gate aliases them.
                c.flip(low)
                c.reclaim([top])
                c.x(top)

            c.install(pos, undo_first)
            for z in win: c.xor(z, ONE, s)
        else:
            row(c, s, div[lo - t :], win, cin)

    # j=12..18 + DIV2_LOW bundled so carry products h_j computed in DIV2_LOW
    # stay live and are consumed & and_erased in reverse j=17..j_keep (saves 4-5 T net!).
    u[-1] = c.alloc()[0]
    c.xor(u[-1], u[8], v[0])
    keep_count = min(len(c.free) - 1, 5)
    keep_js = list(range(17, 17 - keep_count, -1))
    # First run non-kept j=12 .. 17-keep_count with mid-adder linear free of u[-1] at j=12 (-0.50 T)!
    for j in range(12, 18 - keep_count):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        if j == 12:
            src12 = [a] + div[lo - t :]
            tgt12 = [b] + win
            pos12 = len(c.ops)
            d12 = NW.fwd(c, src12, tgt12, s)
            def undo_div2_j12(src12=src12, tgt12=tgt12, s=s, d12=d12, b=b, u8=u[8], um1=u[-1]):
                c.flip(tgt12)
                NW._xor_src(c, src12[0], tgt12[0]); NW._xor_lit(c, NW._lit(s), tgt12[0])
                c1 = _compute_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), d12.get(1))
                NW._xor_src(c, src12[1], tgt12[1]); c.cx(c1, tgt12[1])
                c2 = _compute_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), d12.get(2))
                c.xor(um1, u8, b, s); c.free_([um1])
                NW.game_add(c, src12[2:], tgt12[2:], c2, {k-2:m for k,m in d12.items() if k>2}, len(c.free))
                c.reclaim([um1]); c.xor(um1, u8, b, s)
                _erase_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), c2)
                _erase_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), c1)
                c.flip(tgt12)
            c.install(pos12, undo_div2_j12)
            f12 = c.ops[pos12:]
            c.rows.append(["DIV2", tgt12, src12, s, len(c.free), len(c.free), c.toffolis_exp(f12), c.toffolis_exp(c.rev(f12))])
        else:
            plus(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(18 - keep_count, 18):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        debts2[j] = NW.fwd(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)

    # j=18
    t18 = 9 - 18
    s18 = u[1]
    x18, y18 = u[-1], u[0]
    a18, b18 = div[-1 - 2 - t18 : -1 - t18]
    def do_j18():
        i18 = len(c.ops)
        c.cx(a18, b18)
        h18 = c.and_compute(s18, b18)
        c.xor(h18, a18)
        c.xor(x18, ONE, s18)
        undo18 = c.mirror(c.ops[i18:])
        c.xor(y18, x18, h18)
        c.ccx(x18, h18, y18)
        c.ops.extend(undo18)
        c.free_([h18])
    do_j18()

    b_um1 = c.hmr(u[-1])
    c.free_([u[-1]])

    def restore_div2():
        c.reclaim([u[-1]])
        c.xor(u[-1], u[8], v[0])
        kept = {}
        for j in range(12, 18):
            pos = j - 10
            a, b = div[pos - 2], div[pos - 1]
            if j in keep_js:
                c.xor(b, a)
                wj = c.and_compute(u[19 - j], b)
                c.xor(b, a)
                c.xor(wj, a)
                c.xor(u[-1], wj, div[pos])
                kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos])
                c.xor(b, a)
                c.ccx(u[19 - j], b, u[-1])
                c.xor(b, a)
        c.z(u[-1], b_um1)
        # Reverse j=18 using the remaining clean wire (self-inverse!)
        do_j18()
        # Reverse j=17 down to 18-keep_count consuming kept[j]
        for j in keep_js:
            t = 9 - j
            lo = -1
            s = u[19 - j]
            win = [u[i] for i in range(lo, 19 - j)]
            a, b = div[lo - 2 - t : lo - t]
            wj = kept[j]
            d = debts2[j]
            for w in win: c.xor(w, ONE, s)
            c.flip(win)
            if 1 in d: c.z(wj, d[1])
            sub_d = {k - 1: m for k, m in d.items() if k > 1}
            NW.game_add(c, div[lo - t :], win, wj, sub_d, len(c.free))
            c.flip(win)
            for w in win: c.xor(w, ONE, s)
            c.xor(wj, a)
            c.xor(b, a)
            c.and_erase(s, b, wj)
            c.xor(b, a)

    c.install(bundle_start, restore_div2)
    c.tag("DIV2_LOW")
    c.flip(D)
    return D + [sign]
