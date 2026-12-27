# SPDX-License-Identifier: Apache-2.0
"""GF(2^12) dual-number jet (s, a) x (u, w) -> (s*u, s*w + a*u) in 99 Toffolis, zero ancillas.

Tensor: gf2-rank-forge wave 2 (`wave2_multiout/seeds/gf12_jet_p1gf16_99T.txt`: 11 rational points of P^1(GF(16)),
9-Toffoli GF(16) products). Re-verified here against kickmix GF2Field(12) on all 24 x 24 basis pairs (bilinear map:
complete check) before use. Emitted with the zero-ancilla parity-pivot accumulator (dirty targets).
"""
from functools import cache
from pathlib import Path

TENSOR = Path(__file__).resolve().with_name('dualjet_gf12_99T.txt')


@cache
def terms():
    import kickmix as km
    F = km.GF2Field(12)
    lines = [ln.split() for ln in TENSOR.read_text().splitlines() if ln.strip()]
    nu, nv, nw, R = map(int, lines[0])
    assert (nu, nv, nw, R) == (24, 24, 24, 99)
    tt = tuple(tuple(int(x, 16) for x in ln) for ln in lines[1:1 + R])
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in tt:
                if u >> i & 1 and v >> j & 1:
                    got ^= w
            s, a = (1 << i) & 4095, (1 << i) >> 12
            uu, ww = (1 << j) & 4095, (1 << j) >> 12
            want = F.mul(s, uu) | (F.mul(s, ww) ^ F.mul(a, uu)) << 12
            assert got == want, (i, j)
    assert all(u and v and w for u, v, w in tt)
    return tt


def emit(builder, s, a, u, w, t_su, t_jet):
    """t_su ^= s*u ; t_jet ^= s*w + a*u   (12-qubit words, six disjoint registers)."""
    import kickmix as km
    from field_tensor import accumulate_product
    accumulate_product(builder, km.array([*s, *a]), km.array([*u, *w]), km.array([*t_su, *t_jet]), terms())


if __name__ == '__main__':
    print('dual jet tensor verified on 576 basis pairs:', len(terms()), 'terms')
