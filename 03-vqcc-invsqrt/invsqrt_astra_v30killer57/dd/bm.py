# SPDX-License-Identifier: Apache-2.0
"""Folded top, sliding non-restoring division and tapered final m rows."""

from core import *
from front import tail
from program import via, program


def mainstage(c, U, v):
    import json
    c.tag("BM_HEAD")
    m=len(v);off=7-m
    reg = U + c.alloc(24-len(U))

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    from head import init
    init(c,v,reg)
    from formulae import frame16,frame15,frame14
    tables={'16':frame16,'15':frame15,'14':frame14}
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles bits 14..22.
    def frame(p,ins,flip,debts):
        j=len(c.ops)
        q=reg[14+off]
        for w in reg[15+off:23]: c.cx(q,w)
        if flip: c.x(q)
        via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[15+off:23]: c.cx(q,w)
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
        plus(c,src,reg[t+off:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13+off, -1, -1):
        row(c, reg[t + m+3], src, reg[t : t + m+3])
        if t == 13+off:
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
    for j in range(1,m+1):
        sign=reg[m+3-j]
        if j==1:ref=sign
        tail(c,sign,src,reg[:m+3-j],j,ref,rule=9)
    c.extra = []

    # Leave the top sign in use through the endpoint. Its measurement
    # supplies the third carry workspace to the reverse rows.
    c.top_measure=top_measure
    def finish():
        assert z in c.free

    return reg, finish


