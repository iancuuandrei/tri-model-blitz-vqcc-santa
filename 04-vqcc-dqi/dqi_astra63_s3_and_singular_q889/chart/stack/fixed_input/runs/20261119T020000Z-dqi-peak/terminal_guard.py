# SPDX-License-Identifier: Apache-2.0
"""Drive the isolated-head escrow from the original decoder's physical padded-seed bit."""
from contextlib import contextmanager


def apply(b,tail,heads,N,D,h,reverse=False):
    import kickmix as km
    import ripple_mask_handoff as handoff
    import ripple_seed
    @contextmanager
    def choose(b,tail,heads,N,D,slot):
        z=b.alloc_qubits(1)[0]
        tail.zero_xor(b,heads[slot+1],z)
        f=b.alloc_qubits(1)[0];b.init_and(z,h,f)
        yield f
        b.del_and(z,h,f);b.free(km.array([f]))
        mask=b.alloc_bits(1);b.hmr(km.array([z]),mask);b.free(km.array([z]))
        handoff.debts[slot+1].append(mask)
    original=ripple_seed.selected
    try:
        ripple_seed.selected=choose
        ripple_seed.apply(b,tail,heads,N,D,17,reverse)
    finally:
        ripple_seed.selected=original


def patch(path):
    raw=path.read_text()
    line="        b.cx(h, C); b.cx(Cm, C); b.free(km.array([C])); b.ccx(s, Cm, h); b.free(km.array([h]))"
    assert raw.count(line)==1
    raw=raw.replace(line,"        b.cx(h, C); b.cx(Cm, C); b.free(km.array([C]))")
    line="        return [d0, d1], [D0, D1, D2], R"
    assert raw.count(line)==1
    raw=raw.replace(line,"        import terminal_guard\n        terminal_guard.apply(b,self.Tail,heads,[d0,d1],[D0,D1,D2],h)\n        R['escrow_h'] = hmr_word(b,km.array([h]))\n"+line)
    line="        hw = one(b); zx(b, km.array([*d0, *d1]), hw)"
    assert raw.count(line)==1
    raw=raw.replace(line,line+"\n        debt=R.pop('escrow_h');b.cz(debt[0],hw);b.free(debt)\n        import terminal_guard\n        terminal_guard.apply(b,self.Tail,heads,N,D,hw,True)")
    # Tail belongs to SeqEnd rather than the two separate end-pass objects.
    assert 'self.Tail' in raw
    path.write_text(raw)
