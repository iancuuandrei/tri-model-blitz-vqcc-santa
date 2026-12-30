# SPDX-License-Identifier: Apache-2.0
"""Centered square root continued in absolute positions, then tapered odd division."""

from core import *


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
            elif j <= 16:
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
                else:plus(c,[x]+bits,[y]+tgt,a,release=(2,cross) if j==7 else None)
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
        plus(c, bits, tgt, cin,settle=(cross,sig[5],sig[4]) if j==6 else None)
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

    for j in range(1, 15):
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

    # Bundle DIV1 j=15..17 and DIV1_LOW so carry products computed during
    # DIV1_LOW stay live on the 5 free wires and are consumed & and_erased
    # by reverse j=17, 16, 15 (saves 5.0 T net!).
    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(15, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 16:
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
        for j in range(7, 15):
            step(j, [r[-5], r[-4]], True)

        kept = {}
        # j=15, 16: compute c1 and c2 onto clean wires, update [r[-5], r[-4]], keep both!
        for j in (15, 16):
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            low_tgt = [r[-5], r[-4]]
            for w in low_tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.cx(a, x); c.cx(a, y)
            w1 = c.and_compute(x, y)
            c.cx(a, y); c.cx(a, x); c.cx(a, w1)
            c.cx(w1, bits[0]); c.cx(w1, r[-5])
            w2 = c.and_compute(bits[0], r[-5])
            c.cx(w1, r[-5]); c.cx(w1, bits[0]); c.cx(w1, w2)
            c.xor(r[-5], bits[0], w1)
            c.xor(r[-4], bits[1], w2)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in low_tgt: c.xor(w, ONE, a)
            kept[j] = (w1, w2)

        # j=17: compute c1 onto a clean wire, update [r[-5], r[-4]], keep it!
        a, p, dig, bits, neg = _step_params(17)
        cin = dig(-6)
        low_tgt = [r[-5], r[-4]]
        for w in low_tgt: c.xor(w, ONE, a)
        c.flip(neg)
        c.cx(cin, bits[0]); c.cx(cin, r[-5])
        w0 = c.and_compute(bits[0], r[-5])
        c.cx(cin, r[-5]); c.cx(cin, bits[0]); c.cx(cin, w0)
        c.xor(r[-5], bits[0], cin)
        c.xor(r[-4], bits[1], w0)
        c.flip(neg)
        for w in low_tgt: c.xor(w, ONE, a)

        c.z(r[-5], b0)
        c.z(r[-4], b1)

        # Reverse j=17 consuming w0 (0 free wires needed, frees w0 -> 1 free!)
        tgt17 = [r[k] for k in range(p, 15 - 17)]
        for w in tgt17: c.xor(w, ONE, a)
        c.flip(neg); c.flip(tgt17)
        if 1 in debts_tail[17]: c.z(w0, debts_tail[17][1])
        NW.game_add(c, bits[1:], tgt17[1:], w0, {}, 0)
        c.xor(r[-5], bits[0], cin)
        c.flip(tgt17)
        c.cx(cin, w0); c.cx(cin, bits[0]); c.cx(cin, r[-5])
        c.and_erase(bits[0], r[-5], w0)
        c.cx(cin, r[-5]); c.cx(cin, bits[0])
        c.flip(neg)
        for w in tgt17: c.xor(w, ONE, a)

        # Reverse j=16, 15 consuming kept[j] = (w1, w2) and freeing them!
        for j in (16, 15):
            w1, w2 = kept[j]
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            tgt = [r[k] for k in range(p, 15 - j)]
            d = debts_tail[j]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(tgt)
            if 1 in d: c.z(w1, d[1])
            if 2 in d: c.z(w2, d[2])
            sub_d = {k - 2: m for k, m in d.items() if k > 2}
            NW.game_add(c, bits[1:], tgt[1:], w2, sub_d, len(c.free))
            c.xor(r[-5], bits[0], w1)
            c.flip(tgt)
            c.cx(w1, w2); c.cx(w1, bits[0]); c.cx(w1, r[-5])
            c.and_erase(bits[0], r[-5], w2)
            c.cx(w1, r[-5]); c.cx(w1, bits[0])
            c.cx(a, w1); c.cx(a, x); c.cx(a, y)
            c.and_erase(x, y, w1)
            c.cx(a, y); c.cx(a, x)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)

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
                NW.game_add(c, div, win, None, debts, len(c.free), top_phase=bit)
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
    # First run non-kept j=12 .. 17-keep_count normally
    for j in range(12, 18 - keep_count):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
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
