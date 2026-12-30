# SPDX-License-Identifier: Apache-2.0
"""Small algebraic certificates, no circuit generation. Run with python -B check.py."""
from random import Random

EXP = [1]
for _ in range(4094):
    a = EXP[-1]
    EXP.append((a << 1) ^ (0x1053 if a & 2048 else 0))
assert len(set(EXP)) == 4095 and 0 not in EXP
LOG = [0] * 4096
INV = [0] * 4096
for j, a in enumerate(EXP):
    LOG[a], INV[a] = j, EXP[-j]


def mul(a, b):
    return EXP[(LOG[a] + LOG[b]) % 4095] if a and b else 0


def value(poly, x):
    acc = 0
    for v in reversed(poly):
        acc = mul(acc, x) ^ v
    return acc


def factor(poly, x):
    out = [mul(x, c) for c in poly] + [0]
    for i, c in enumerate(poly):
        out[i+1] ^= c
    return out


def interpolate(err):
    p, prod = [0]*35, [1]
    for x, v in err.items():
        w = value(prod, x)
        assert w
        a = mul(v ^ value(p, x), INV[w])
        for i, c in enumerate(prod):
            p[i] ^= mul(a, c)
        prod = factor(prod, x)
    return p


def synd(err):
    s = [0]*70
    for x, e in err.items():
        for i in range(70):
            e = mul(x, e)
            s[i] ^= e
    return s


def rank_certificate():
    # 4060 evaluations, 1 + 12 affine columns plus 35*12 reciprocal columns.
    piv = {}
    for y in range(36, 4096):
        w = (y << 1) | 1
        for x in range(1, 36):
            w = (w << 12) | INV[x ^ y]
        while w:
            i = w.bit_length() - 1
            if i not in piv:
                piv[i] = w
                break
            w ^= piv[i]
    assert len(piv) == 433
    assert (4095**34).bit_length() == 408
    print("VERIFIED rank GF(2) 4060 x 433 =", len(piv), "independent reciprocal bits per 34 poles = 408")


def certificate_transition():
    # At t with the mark set, exactly one active rank j below is possible.
    n = 0
    for t in range(98):
        lo, hi = max(0, t-63), min(t, 34)
        for j in range(lo, hi+1):
            ranks = 1 << j
            for i in range(hi, lo-1, -1):
                f = (ranks >> i) & 1
                ranks ^= (3*f) << i
                assert ((ranks >> (i+1)) & 1) == f
            assert ranks == 1 << (j+1)
            n += 1
    assert n == 2240
    print("VERIFIED marked rank transitions =", n, "unmarked transitions are identity")


def select(parent, low, d, offset, phases, count):
    if not d:
        return parent & phases[offset]
    bit = (low >> (d-1)) & 1
    right = parent & bit
    count[0] += 1
    parent ^= right
    out = select(parent, low, d-1, offset, phases, count)
    out ^= select(right, low, d-1, offset + (1 << (d-1)), phases, count)
    parent ^= right
    assert right == (parent & bit)  # coefficient of the independent HMR outcome
    return out


def check_case(points, rng, full_tree):
    err = {x: rng.randrange(1, 4096) for x in points}
    masks = [0] + [rng.getrandbits(12) for _ in range(4095)]
    def parity(x, e):
        return (e & masks[x]).bit_count() & 1
    target = sum(parity(x, e) for x, e in err.items()) & 1
    padded = [0]*(35-len(points)) + sorted(points)
    lows = [x & 63 for x in padded]
    marks = sum(1 << (i + (x >> 6)) for i, x in enumerate(padded))
    assert marks.bit_length() <= 98 and marks.bit_count() == 35
    p = interpolate(err)
    phases = [parity(x, value(p, x)) for x in range(4096)] if full_tree else None
    r, got, recovered, count = 1, 0, {}, [0]
    for t in range(98):
        hbit = (marks >> t) & 1
        for i in range(min(34, t), max(0, t-63)-1, -1):
            f = hbit & (r >> i)
            off = 64*(t-i)
            count[0] += 1
            if full_tree:
                got ^= select(f, lows[i], 6, off, phases, count)
            if f:
                x = off + lows[i]
                if x:
                    recovered[x] = value(p, x)
                    if not full_tree:
                        got ^= parity(x, recovered[x])
            r ^= (3*f) << i
            assert f == (hbit & (r >> (i+1)))
    assert not (r ^ (1 << 35))
    assert got == target and recovered == err and synd(recovered) == synd(err)
    assert count[0] == (143360 if full_tree else 2240)


def degree_certificate():
    # All coefficient masks see a nonzero (X+x)^r for some x and 31<=r<=34.
    # This Boolean support test is sufficient since the degree in x is <=34.
    seen = set()
    for r in range(31, 35):
        seen.update(j for j in range(r+1) if j & r == j)
    assert seen == set(range(35))
    print("VERIFIED union of binomial supports r=31..34 =", len(seen), "degree floor =", 12*31+1)


if __name__ == "__main__":
    rank_certificate()
    degree_certificate()
    certificate_transition()
    rng = Random(290)
    for k in range(36):
        check_case(rng.sample(range(1,4096), k), rng, k in {0, 1, 17, 34, 35})
    for start in [1, 4061]:
        check_case(range(start, start+35), rng, True)
    print("VERIFIED 38 cases incl. every weight and two bucket extremes, 7 explicit trees x 143360 local signs")
    print("PROJECTED phase Q(local) =", 98+210+420+36+7, "T =", 35*64*64)
