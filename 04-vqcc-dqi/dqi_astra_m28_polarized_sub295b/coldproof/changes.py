# SPDX-License-Identifier: Apache-2.0
"""Linear reuse and measurement scheduling at the original converter/extractor interface."""
from pathlib import Path
from prepare import replace,write

def endnode(folder):
    p=folder/'code/endnode.py'
    s=p.read_text()
    line="            lin(b, head, fwd); xor_product(b, mh, n, e); lin(b, head, inv)"
    assert s.count(line)==2
    s=s.replace(line,"            if k>=3 or not self.at_zero:\n    "+line)
    # Keep the first flag over the fresh reciprocal. The padded tail already
    # requires the pre-normalization pivot flag to equal the double-zero test.
    s=replace(s,'        mc0 = hmr_word(b, km.array([c0]))','        Cm = c0  # F8: carry the original decision through the scaling pass.')
    s=replace(s,'        Cm = one(b); self.zx(b, km.array([*v2, *w2]), Cm); b.cz(mc0[0], Cm); b.free(mc0)','        assert Cm == c0')
    # R0. d0 is unchanged by the isolated-slot guard. Only the guard modifies D.
    s=replace(s,'''        Cw = one(b); zx(b, km.array([*d0, *D0]), Cw)
        s = one(b); zx(b, d0, s); b.cx(Cw, s)''','''        # S1: share [d0=0] across Cw and s, without increasing the guard peak.
        s = one(b); zx(b, d0, s)
        Cw = one(b); b.x(s); zx(b, km.array([s, *D0]), Cw); b.x(s)
        b.cx(Cw, s)''')
    # Never assume that the later F8 class bit denotes the measured R0 bit.
    s=replace(s,'''        y = one(b); zx(b, d0, y)
        b.push_condition(mCr[0]); b.cz(s, y); b.pop_condition()
        b.cz(mCr[0], z); b.free(mCr)
        zx(b, d0, y); free1(y)''','''        # S1: only the parity of this predicate is consumed.
        b.x(s)
        self.Tail.zero_phase(b, km.array([s, *d0]), mCr[0])
        b.x(s)
        b.cz(mCr[0], z); b.free(mCr)''')
    # Hold Cm instead of converting it to a mask and then recomputing it from d2,e2.
    s=replace(s,'        mCk = hmr_word(b, km.array([Cm]))','        c0 = Cm  # S1: 865 + s + Cm + 22 helpers = 889.')
    s=replace(s,'        c0 = one(b); zx(b, km.array([*d2, *e2]), c0); b.cz(mCk[0], c0); b.free(mCk)','        assert c0 == Cm')
    # F3 s denotes exactly [nA=0] after the swap. Consume it before erasure.
    s=replace(s,'''        b.cswap(s, nA, dA); self.Tail.erase_zero_flag(b, nA, s); free1(s)
        out = None
        if ext is not None:   # f31 = h and [head 32 = 0], h = [nA = 0 and eA = 0] here
            hh = one(b); zx(b, km.array([*nA, *eA]), hh)
            out = ext.prev_flag(hh, heads[32], mE31)
            zx(b, km.array([*nA, *eA]), hh); free1(hh)''','''        b.cswap(s, nA, dA)
        out = None
        if ext is not None:
            hh = one(b); b.x(s); zx(b, km.array([s, *eA]), hh); b.x(s)
        self.Tail.erase_zero_flag(b, nA, s); free1(s)
        if ext is not None:
            out = ext.prev_flag(hh, heads[32], mE31)
            self.Tail.erase_zero_flag(b, km.array([*nA, *eA]), hh); free1(hh)''')
    write(p,s)

if __name__=='__main__':endnode(Path('stack'))

