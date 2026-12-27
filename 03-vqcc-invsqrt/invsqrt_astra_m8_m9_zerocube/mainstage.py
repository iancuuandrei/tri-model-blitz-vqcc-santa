# SPDX-License-Identifier: Apache-2.0
"""Folded top, sliding non-restoring division and tapered final rows."""

from core import *
from program import via, program


def mainstage(c, U, v,spec):
    m=len(v);lo=25-m
    import json
    c.tag("MAIN_PREFIX")
    reg = U + c.alloc(m-3)

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    # Form (U - d * 2**(25-m)) mod 2**24 on the extra sign extension wires.
    a, s = reg[lo:lo+2]
    c.x(s)
    c.x(a)
    for i in range(1, m-2):
        x, z = v[i - 1], reg[lo+1 + i]
        last = reg[lo + i] if i > 1 else a
        # MAJ(v[i-1], ~sign, previous carry)
        c.cx(s, x)
        c.cx(s, last)
        c.and_compute(x, last, z)
        c.cx(s, last)
        c.cx(s, x)
        c.cx(s, z)
    c.x(s)
    for i in range(2, m-1):
        c.xor(reg[lo + i], s, v[i - 1])
    c.xor(s, a, v[0])
    row(c,None,src,reg[lo-1:])
    tables=json.loads((ROOT/'analysis/decisions.json').read_text())
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles the lower framed bits.
    def frame(p,ins,flip,debts):
        j=len(c.ops)
        q=reg[21-m]
        for w in reg[22-m:23]: c.cx(q,w)
        if flip: c.x(q)
        via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[22-m:23]: c.cx(q,w)
        inv=c.mirror(c.ops[j:])
        if debts:
            def undo():
                for bit in debts: c.z(q,bit)
                c.ops.extend(inv)
                for bit in debts: c.z(q,bit)
            c.install(j,undo)
    for t in (16,15,14):
        prog=tables[str(t)]
        assert prog['inputs']==['v6','v5','v4','v3',f'r{t}']
        frame(prog,v[::-1][:4]+[reg[23]],t==16,[c.owed[15]] if t==14 else [])
        plus(c,src,reg[t+7-m:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("MAIN_FULL")
    for t in range(20-m, -1, -1):
        row(c, reg[t + m+3], src, reg[t : t + m+3])
        if t == 20-m:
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
    c.tag("MAIN_TAIL")

    mode=spec['mode']
    for j in range(1,m+1):
        s=reg[m+3-j]
        if j==2:ref=s
        win=reg[:m+3-j]
        sub=src[j:]
        if not mode or j>mode:row(c,s,sub,win,src[j-1]);continue
        for a in win:c.xor(a,ONE,s)
        if j<=2:
            if j==2:c.x(s)
            plus(c,sub,win,s)
            if j==2:c.x(s)
        else:
            a,b=src[j-2:j]
            c.xor(s,a,ref)
            plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref)
            c.xor(b,s,ref)
        for a in win:c.xor(a,ONE,s)
    c.extra=[]
    def finish():
        c.ops.append(("HMR",z,top_measure))
    return reg,finish
