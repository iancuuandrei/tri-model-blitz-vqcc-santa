# SPDX-License-Identifier: Apache-2.0
"""Folded top, sliding non-restoring division and tapered final seven rows."""

from core import *
from front import mux
from program import via, program


def mainstage(c, U, v):
    import json
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    # Form (U - d * 2**18) mod 2**24 on the four sign extension wires.
    a, s = reg[18:20]
    c.x(s)
    c.x(a)
    for i in range(1, 5):
        x, z = v[i - 1], reg[19 + i]
        lo = reg[18 + i] if i > 1 else a
        # MAJ(v[i-1], ~sign, previous carry)
        c.cx(s, x)
        c.cx(s, lo)
        c.and_compute(x, lo, z)
        c.cx(s, lo)
        c.cx(s, x)
        c.cx(s, z)
    c.x(s)
    for i in range(2, 6):
        c.xor(reg[18 + i], s, v[i - 1])
    c.xor(s, a, v[0])
    row(c,None,src,reg[17:])
    from formulae import frame16,frame15,frame14
    tables={'16':frame16,'15':frame15,'14':frame14}
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles bits 14..22.
    def frame(p,ins,flip,debts):
        j=len(c.ops)
        q=reg[14]
        for w in reg[15:23]: c.cx(q,w)
        if flip: c.x(q)
        if p is program("w23"):
            from w23 import digit
            digit(c,ins,q)
        else:
            via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[15:23]: c.cx(q,w)
        inv=c.mirror(c.ops[j:])
        if debts:
            def undo():
                for bit in debts: c.z(q,bit)
                c.ops.extend(inv)
                for bit in debts: c.z(q,bit)
            c.install(j,undo)
    for t in (16,15,14):
        spec=tables[str(t)]
        assert spec['inputs']==['v6','v5','v4','v3',f'r{t}']
        frame(spec,v[::-1][:4]+[reg[23]],t==16,[c.owed[15]] if t==14 else [])
        plus(c,src,reg[t:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13, -1, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
        if t == 13:
            z = reg[23]

            def restore():
                c.x(reg[22])
                via(c, v[::-1][:6] + [reg[22]], z, program("w22"), reg[:2])
                c.x(reg[22])
                c.x(z)

            pos = len(c.ops)
            top_measure = c.bit()

            def rev():
                restore()
                c.z(z, top_measure)

            c.install(pos, rev)
            c.extra.append(z)
        if t==12 and getattr(c,"fourbank",False):
            from fourbank import restore21
            zz=reg[22]
            debt21=c.bit()
            def second():
                c.x(reg[21])
                restore21(c,v+[reg[21]],zz)
                c.x(reg[21]);c.x(zz);c.z(zz,debt21)
            c.install(len(c.ops),second,c.free+c.extra)
            c.extra.append(zz)
    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, ONE, s)
        if j in (3, 4):
            # MAJ(a,b,a XOR z) = a XOR z(a XOR b), with z=s XOR ref.
            # The virtual low sum b XOR z is restored by two CNOTs.
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        elif j == 5:
            a, b = src[j - 2], src[j - 1]
            c.xor(a, s, ref)
            plus(c, [ONE] + sub, [b] + win, a)
            c.xor(b, ONE, a)
            c.xor(a, s, ref)
        else:
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)
    c.extra = []

    # Leave the top sign in use through the endpoint. Its measurement
    # supplies the third carry workspace to the reverse rows.
    def finish():
        c.ops.append(("HMR", z, top_measure))
        if getattr(c,"fourbank",False):c.ops.append(("HMR",zz,debt21))

    return reg, finish
