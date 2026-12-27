# SPDX-License-Identifier: Apache-2.0
"""Folded top, sliding non-restoring division and tapered final seven rows."""

from core import *
from front import mux
from program import via, program


def mainstage(c, U, v):
    import json
    c.tag("BM_HEAD")
    m=len(v);p=m-7
    reg = U + c.alloc(24-len(U))

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    from lead70 import init
    init(c,v,reg)
    from formulae import frame16,frame15,frame14
    tables={'16':frame16,'15':frame15,'14':frame14}
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles bits 14..22.
    def frame(prog,ins,flip,debts):
        j=len(c.ops)
        q=reg[14-p]
        for w in reg[15-p:23]: c.cx(q,w)
        if flip: c.x(q)
        via(c,ins,q,prog,reg[:3],initial_zero=False)
        for w in reg[15-p:23]: c.cx(q,w)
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
        plus(c,src,reg[t-p:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13-p, -1, -1):
        row(c, reg[t + m + 3], src, reg[t : t + m + 3])
        if t == 13-p and not c.slim:
            z = reg[23]

            def restore():
                c.x(reg[22])
                from sparse import restore_top
                restore_top(c,v[::-1][:6]+[reg[22]],z)
                c.x(reg[22])
                c.x(z)

            pos = len(c.ops)
            top_measure = c.bit()

            def rev():
                restore()
                c.z(z, top_measure)

            c.install(pos, rev)
            c.extra.append(z)
    c.tag("BM_TAIL")
    for j in range(1, m+1):
        s = reg[m + 3 - j]
        if j == 2:
            ref = s
        low = 0
        win = reg[low : m + 3 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, ONE, s)
        if j in (3, 4) or (c.tail==4 and j>=3):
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
            if c.slim:
                c.x(a);c.x(b);h=c.and_compute(a,b);c.x(b);c.x(a);c.x(h)
                i0=len(c.ops)
                chain=[h]+sub[:-1];assert sub[-1]==ONE
                for x,y,z in zip(chain,win,chain[1:]):
                    c.cx(z,y);c.cx(z,x);c.ccx(x,y,z)
                x=chain[-1];y,z=win[-2:]
                c.x(x);c.x(y);c.x(z);c.ccx(x,y,z);c.cx(x,y);c.x(x);c.x(y)
                for x,y,z in reversed(list(zip(chain,win,chain[1:]))):
                    c.ccx(x,y,z);c.cx(z,x);c.cx(x,y)
                c.x(h);c.x(a);c.x(b);c.and_erase(a,b,h);c.x(b);c.x(a)
            else:plus(c, [ONE] + sub, [b] + win, a)
            if not c.slim:c.xor(b, ONE, a)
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
    c.top_measure = None if c.slim else top_measure
    def finish():
        assert c.slim or z in c.free   # retired in endpoint after the last use of w22

    return reg, finish






