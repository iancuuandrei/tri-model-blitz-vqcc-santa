# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Folded top, sliding non-restoring division and tapered final seven rows."""

from core import *
from front import mux
from program import via, program


def mainstage(c, U, v, F, coeff):
    import json
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    from head import init
    from idle import tap
    for name in ('const','seed','v','k'):tap(c,name,reg,v,F)
    init(c,v,reg)
    tap(c,'init',reg,v,F)
    from formulae import frame16,frame15,frame14
    tables={'16':frame16,'15':frame15,'14':frame14}
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles bits 14..22.
    def frame(p,ins,flip,debts):
        j=len(c.ops)
        q=reg[14]
        for w in reg[15:23]: c.cx(q,w)
        if flip: c.x(q)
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
        tap(c,'orient'+str(t),reg,v,F)
        plus(c,src,reg[t:])
        tap(c,'post'+str(t),reg,v,F)
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13, -1, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
        if t>0:tap(c,'post'+str(t),reg,v,F)
        if t == 13:
            z = reg[23]

            def restore():
                c.x(reg[22])
                from sparse import restore_top
                restore_top(c,v[::-1][:6]+[reg[22]],z)
                c.x(reg[22])
                c.x(z)

            pos = len(c.ops)
            top_measure = c.bit()
            c.join_sign=c.bit()
            def rev():
                restore()
                # Restored wires z and reg[22] are ~w22 and ~w21.
                # A needs w22. A+B needs w22(1+q18+q19+w21).
                c.x(z)
                c.z(z,top_measure)
                for a in (v[3],v[4],reg[22]):c.cz(z,a,c.join_sign)
                c.x(z)

            c.install(pos, rev)
            c.extra.append(z)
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
        else:
            # Astra #69. Tail steps 5 and 6 both take the first
            # discarded divisor digit. Step 5 loses one full carry.
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)
    # The low quotient sign is live, complemented, in reg[2]. This
    # phase is computed before digit extraction and has no adjoint copy.
    start=len(c.ops)
    a=reg[2]
    taps=[F[i] for i in (0, 1)]
    c.xor(a,ONE,*taps)
    c.zp(a,coeff['angles'][0])
    c.xor(a,ONE,*taps)
    c.install(start,lambda:None)
    c.extra = []

    # Leave the top sign in use through the endpoint. Its measurement
    # supplies the third carry workspace to the reverse rows.
    c.top_measure = top_measure
    def finish():
        assert z in c.free   # retired in endpoint after the last use of w22

    return reg, finish


