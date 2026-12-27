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

    for j in range(1, 18):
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
    sig[18] = r[-3]
    c.tag("DIV1_LOW")
    # Only the residue modulo four needs rebuilding on the way back.
    start = len(c.ops)
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])

    def restore():
        c.xor(r[-4], sig[6], sig[4])
        c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 18):
            step(j, [r[-5], r[-4]], True)
        c.z(r[-5], b0)
        c.z(r[-4], b1)

    c.install(start, restore)
    c.free_([r[-5], r[-4]])
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]


def div2(c, D, v):
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(D[-1], sign)
    u = dict(enumerate(D + [sign]))
    div = [ONE] + v + [ONE]
    for j in range(1, 19):
        t = 9 - j
        lo = t if j <= 9 else 0 if j <= 11 else -1
        if j == 12:
            u[-1] = c.alloc()[0]
            c.xor(u[-1], u[8], v[0])
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        clr = []
        if j <= 9:
            cin = None
        elif j == 10:
            cin = s
        elif j == 11:
            cin = v[0]
        else:
            a,b=div[lo-2-t:lo-t]
            if j == 18:
                # Only the sign survives. Pass the selected carry through
                # the final 1-bit column as OR and leave u[-1] unchanged.
                x, y = win
                i = len(c.ops)
                c.cx(a,b)
                h = c.and_compute(s,b)
                c.xor(h,a)
                c.xor(x,ONE,s)
                undo = c.mirror(c.ops[i:])
                c.xor(y,x,h)
                c.ccx(x,h,y)
                c.ops.extend(undo)
                c.free_([h])
                continue
            for w in win:c.xor(w,ONE,s)
            c.xor(s,a)
            plus(c,[a]+div[lo-t:],[b]+win,s)
            c.xor(s,a);c.cx(s,b)
            for w in win:c.xor(w,ONE,s)
            continue
        if j==1:
            # The first sign is a copy. The top target is constant
            # after framing, so discard it before rebuilding the bank.
            for z in win:c.xor(z,ONE,s)
            pos=len(c.ops)
            debts=NW.fwd(c,div,win,None)
            def undo_first(win=win,debts=debts):
                top=win[-1]
                bit=c.hmr(top)
                c.neg(bit)
                c.free_([top])
                low=win[:-1]
                c.flip(low)
                NW.game_add(c,div,win,None,debts,len(c.free),top_phase=bit)
                c.flip(low)
                c.reclaim([top])
                c.x(top)
            c.install(pos,undo_first)
            for z in win:c.xor(z,ONE,s)
        else:
            row(c, s, div[lo - t :], win, cin)
        if clr:
            c.ops.extend(clr)
            c.free_([cin])
    c.tag("DIV2_LOW")

    def restore():
        c.xor(u[-1], u[8], v[0])
        for j in range(12, 18):
            pos = j - 10
            a, b = div[pos - 2], div[pos - 1]
            c.xor(u[-1], a, div[pos])
            c.xor(b, a)
            c.ccx(u[19 - j], b, u[-1])
            c.xor(b, a)

    c.erase_later(u[-1], restore)
    c.flip(D)
    return D + [sign]
