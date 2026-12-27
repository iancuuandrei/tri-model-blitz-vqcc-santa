# SPDX-License-Identifier: Apache-2.0
"""GF(2^12) 2x2 outer product (a, b) x (x, y) -> (a*x, a*y, b*x, b*y) in 154 Toffolis, zero ancillas.

Tensor: gf2-rank-forge wave 2 (`wave2_multiout/best_outer2x2_gf12_R154.txt`, 14-place GF(4) lift of the 11-term GF(4)
2x2 outer product). This module re-verifies it from scratch against the official kickmix GF2Field(12) multiplication
on all 24 x 24 basis pairs (the map is bilinear, so basis pairs are a complete check) before it can be used, and emits
it through the same zero-ancilla parity-pivot accumulator as field_tensor.accumulate_product (dirty targets:
|a,b>|x,y>|t> -> |a,b>|x,y>|t ^ f(a,b,x,y)>).
"""
from functools import cache
from pathlib import Path

TENSOR = Path(__file__).resolve().with_name('outer2x2_gf12_R154.txt')   # copy of the wave-2 file (sha256 in README)


@cache
def terms():
    import kickmix as km
    F = km.GF2Field(12)
    lines = [ln.split() for ln in TENSOR.read_text().splitlines() if ln.strip()]
    nu, nv, nw, R = map(int, lines[0])
    assert (nu, nv, nw, R) == (24, 24, 48, 154)
    tt = tuple(tuple(int(x, 16) for x in ln) for ln in lines[1:1 + R])
    assert len(tt) == 154
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in tt:
                if u >> i & 1 and v >> j & 1:
                    got ^= w
            a, b = (1 << i) & 4095, (1 << i) >> 12
            x, y = (1 << j) & 4095, (1 << j) >> 12
            want = F.mul(a, x) | F.mul(a, y) << 12 | F.mul(b, x) << 24 | F.mul(b, y) << 36
            assert got == want, (i, j)
    assert all(u and v and w for u, v, w in tt)
    return tt


def emit(builder, a, b, x, y, tax, tay, tbx, tby):
    """t_ax ^= a*x, t_ay ^= a*y, t_bx ^= b*x, t_by ^= b*y (12-qubit words, all ten registers disjoint)."""
    import kickmix as km
    from field_tensor import accumulate_product
    left = km.array([*a, *b]); right = km.array([*x, *y])
    target = km.array([*tax, *tay, *tbx, *tby])
    accumulate_product(builder, left, right, target, terms())


if __name__ == '__main__':
    import kickmix as km, numpy as np
    t = terms()
    print('outer2x2 tensor verified on 576 basis pairs:', len(t), 'terms')
    # circuit-level check: random dirty targets, all words, kickmix simulator
    F = km.GF2Field(12)
    bld = km.CircuitBuilder()
    regs = [bld.create_quantum_register(12, n) for n in ('a', 'b', 'x', 'y', 'tax', 'tay', 'tbx', 'tby')]
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # local accumulate (same algorithm as field_tensor.accumulate_product) to keep this check standalone
    def parity_pivot(reg, mask):
        p = (mask & -mask).bit_length() - 1
        for i, w in enumerate(reg):
            if i != p and mask >> i & 1:
                bld.cx(w, reg[p])
        return reg[p]
    left = km.array([*regs[0], *regs[1]]); right = km.array([*regs[2], *regs[3]])
    target = km.array([*regs[4], *regs[5], *regs[6], *regs[7]])
    for u, v, w in t:
        xq = parity_pivot(left, u); yq = parity_pivot(right, v)
        p = (w & -w).bit_length() - 1
        fan = [q for i, q in enumerate(target) if i != p and w >> i & 1]
        for q in fan: bld.cx(target[p], q)
        bld.ccx(xq, yq, target[p])
        for q in reversed(fan): bld.cx(target[p], q)
        parity_pivot(right, v); parity_pivot(left, u)
    c = bld.finish_circuit()
    st = c.operation_statistics()
    print('toffoli-like', st.num_toffoli_like, 'qubits', c.num_qubits)
    n = 8192
    rng = np.random.default_rng(154)
    vals = rng.integers(0, 4096, size=(8, n), dtype=np.int64)
    sim = km.Simulator(batch_size=n, seed=1)
    sim.use_same_registers_as(c)
    def bits(v): return ((v[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    for r, v in zip(regs, vals): sim.write_across_shots(r, bits(v))
    sim.do(c)
    out = []
    for r in regs:
        m = sim.read_across_shots(r)
        out.append((m.astype(np.int64) << np.arange(12)[:, None]).sum(axis=0))
    a, b, x, y = vals[:4]
    mul = np.vectorize(lambda p, q: F.mul(int(p), int(q)))
    want = [vals[4] ^ mul(a, x), vals[5] ^ mul(a, y), vals[6] ^ mul(b, x), vals[7] ^ mul(b, y)]
    ok = all((out[i] == vals[i]).all() for i in range(4)) and all((out[4 + i] == want[i]).all() for i in range(4))
    ph = int(sim.read_phase_flipped_across_shots().sum())
    print('simulator check', n, 'random dirty shots:', 'PASS' if ok and ph == 0 else 'FAIL', 'phase flips', ph)
