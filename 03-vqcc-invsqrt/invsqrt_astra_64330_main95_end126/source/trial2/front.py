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
            cp = c.alloc()[0]
            c.cx(a, cp)
            bits[:2] = [ONE, cp]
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
        c.flip(neg)
        plus(c, bits, tgt, cin)
        c.flip(neg)
        frame()
        if j <= 2:
            c.cx(a, cp)
            c.free_([cp])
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
        if j==17:
            # The last decision only reads the carry across positions
            # -5 and -4. Keep both low input digits unchanged.
            a,b,z=r[-5],r[-4],r[-3]
            s=sig[17]
            k=len(c.ops)
            c.xor(a,ONE,s,v[5]);c.cx(v[5],v[6])
            t=c.and_compute(a,v[6]);c.cx(v[5],t)
            undo=c.mirror(c.ops[k:])
            c.xor(b,ONE,s)
            # MAJ(1,b,t) = b OR t.
            c.xor(z,b,t);c.ccx(b,t,z)
            c.xor(b,ONE,s)
            c.ops.extend(undo);c.free_([t])
        else:
            step(j, [r[k] for k in range(p, 15 - j)])
    sig[18] = r[-3]
    c.tag("DIV1_LOW")
    # Only the residue modulo four needs rebuilding on the way back.
    start = len(c.ops)
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])

    def restore():
        c.xor(r[-4], sig[6], sig[4])
        c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 17):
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
            if j==18:
                # The last row uses a mux followed by carry through
                # a constant one. Retain the old low digit for reversal.
                k=len(c.ops)
                c.cx(a,b);m=c.and_compute(b,s);c.cx(a,m)
                undo=c.mirror(c.ops[k:])
                w=win[0]
                c.xor(w,ONE,s)
                c.xor(win[1],w,m);c.ccx(w,m,win[1])
                c.xor(w,ONE,s)
                c.ops.extend(undo);c.free_([m])
                continue
            for w in win:c.xor(w,ONE,s)
            c.xor(s,a)
            plus(c,[a]+div[lo-t:],[b]+win,s)
            c.xor(s,a);c.cx(s,b)
            for w in win:c.xor(w,ONE,s)
            continue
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
