# SPDX-License-Identifier: Apache-2.0
# Modified for signed phase selectors on 29 December 2026.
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
    from reduced import prefix
    z,top_measure=prefix(c,v,F,reg,src)
    c.tag("BM")
    c.w21_measure = c.bit()
    for t in range(12,-1,-1):
        row(c,reg[t+10],src,reg[t:t+10])
        if t>0:tap(c,'post'+str(t),reg,v,F)
        if t == 12:
            # Borrow reg[22] (= q26 = ~w21) as a 4th clean carry wire across
            # BM_TAIL and BM reverse rows t=0..11, restoring it right before row t=12.
            i_w21 = len(c.ops)
            def restore_w21():
                from borrow_w21 import restore_w21_complemented
                c.reclaim([reg[22]])
                restore_w21_complemented(c, v, reg[21], reg[22])
                c.z(reg[22], c.w21_measure)
            c.install(i_w21, restore_w21, c.free + c.extra + [reg[22]])
            c.extra.append(reg[22])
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
        if j == 3:
            # MAJ(a,b,a XOR z) = a XOR z(a XOR b), with z=s XOR ref.
            # The virtual low sum b XOR z is restored by two CNOTs.
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            # Tail steps 4 through 6 use the first
            # discarded divisor digit without the virtual low position.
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
    # Complementary basis offset paired with the direct T in NORM.
    # This position is zero, returned to zero, and used only on the way in.
    s_offset=c.alloc()[0]
    c.x(s_offset)
    c.zp(s_offset,1<<62)
    c.x(s_offset)
    c.free_([s_offset])
    assert not coeff['mask'][0]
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
        assert z in c.free and reg[22] in c.free   # retired in endpoint for C=4 reverse rows

    return reg, finish


