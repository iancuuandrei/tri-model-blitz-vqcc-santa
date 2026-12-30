# SPDX-License-Identifier: Apache-2.0
"""Algebra and a conditional operation ledger only. No circuit or verifier."""
from collections import Counter
import json
from math import comb, log2
from pathlib import Path
from random import Random

assert __debug__
Q = 4096
M = Q - 1
MOD = 0x1053
SEED = 0xA572A02


def raw(a, b):
    """Polynomial-basis reference, independent of the working exp/log table."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        if a & Q:
            a ^= MOD
        b >>= 1
    return out


exp = [1]
for _ in range(M - 1):
    x = exp[-1] << 1
    exp.append(x ^ (MOD if x & Q else 0))
assert set(exp) == set(range(1, Q)) and raw(exp[-1], 2) == 1
lg = [0] * Q
for i, x in enumerate(exp):
    lg[x] = i
exp *= 2


def mul(a, b):
    return exp[lg[a] + lg[b]] if a and b else 0


def inv(a):
    assert a
    return exp[M - lg[a]]


def sq(a):
    return mul(a, a)


def direct(nodes, size):
    out = [0] * size
    for a, g in nodes:
        for i in range(size):
            out[i] ^= g
            g = raw(g, a)
    return out


# Polynomials stored low coefficient first. The zero polynomial is [].
def trim(p):
    while p and not p[-1]:
        p.pop()
    return p


def add(p, q):
    out = p[:] + [0] * max(0, len(q) - len(p))
    for j, v in enumerate(q):
        out[j] ^= v
    return trim(out)


def prod(p, q):
    if not p or not q:
        return []
    out = [0] * (len(p) + len(q) - 1)
    for i, v in enumerate(p):
        for j, w in enumerate(q):
            out[i + j] ^= mul(v, w)
    return trim(out)


def divmod_poly(p, q):
    assert q and q[-1]
    rem = trim(p[:])
    ans = [0] * (len(rem) - len(q) + 1)
    scale = inv(q[-1])
    while len(rem) >= len(q):
        j = len(rem) - len(q)
        c = ans[j] = mul(rem[-1], scale)
        for i, v in enumerate(q):
            rem[i + j] ^= mul(v, c)
        trim(rem)
    return ans, rem


def gcd(p, q):
    while q:
        p, q = q, divmod_poly(p, q)[1]
    return prod(p, [inv(p[-1])])


def exact(p, q):
    a, b = divmod_poly(p, q)
    assert not b
    return a


def padded(p, n):
    assert len(p) <= n
    return p + [0] * (n - len(p))


def from_series(s):
    """Classical rational reconstruction from the syndrome alone."""
    r = len(s) // 2
    hi, lo, a, b = [0] * (2*r) + [1], trim(s[:]), [], [1]
    while len(lo) > r:
        v, rem = divmod_poly(hi, lo)
        hi, lo, a, b = lo, rem, b, add(a, prod(b, v))
    common = gcd(b, lo)
    den, num = exact(b, common), exact(lo, common)
    c = inv(den[0])
    d = padded(prod(den, [c]), r + 1)[::-1]
    n = padded(prod(num, [c]), r)[::-1]
    return d, n


def moments(d, n):
    """Series expansion at infinity, without the roots."""
    r = len(n)
    assert d[-1] == 1 and len(d) == r + 1
    out = n[::-1] + [0] * r
    for j in range(2*r):
        for i in range(1, min(r, j) + 1):
            out[j] ^= mul(d[r - i], out[j - i])
    return out


def partition(d):
    """One classical trace partition of all roots. No scan over field points."""
    zeros = 0
    while d[zeros] == 0:
        zeros += 1
    mod = d[zeros:]
    if len(mod) == 1:
        return [0] * zeros
    xp = [divmod_poly([0, 1], mod)[1]]
    for _ in range(11):
        p = [0] * (2 * len(xp[-1]) - 1)
        p[::2] = map(sq, xp[-1])
        xp.append(divmod_poly(p, mod)[1])
    factors = [mod]
    for j in range(12):
        c, tr = 1 << j, []
        for v in xp:
            tr = add(tr, prod(v, [c]))
            c = sq(c)
        new = []
        for f in factors:
            if len(f) == 2:
                new.append(f)
                continue
            h = gcd(f, tr)
            if len(h) > 1:
                new.append(h)
            if len(h) < len(f):
                new.append(exact(f, h))
        factors = new
    assert all(len(f) == 2 and f[0] and f[1] == 1 for f in factors)
    return [0] * zeros + sorted(f[0] for f in factors)


def insert(d, n, pair):
    """Independent inverse via addition of a simple fraction."""
    a, g = pair
    return prod(d, [a, 1]), padded(add(prod(n, [a, 1]), prod(d, [g])), len(d))


def pair_step(d, n, a, b, undo=False):
    """In-place coefficient order model. a,b come from an UNPRICED selector.
    In reverse, d,n already have the pair prepended in entries 0,1.
    Python names are views for the schedule, not a physical allocation test.
    """
    r = len(n)
    assert r >= 3 and len(d) == r + 1 and d[-1] == 1
    d, n = d[:], n[:]
    cnt = Counter()
    s = a ^ b  # affine forms of the two label words

    def times(x, y, monic=False):
        if monic:
            assert y == 1
            return x
        cnt["ordinary_mul"] += 1
        return mul(x, y)

    def check_release(v, expected):
        # Arithmetic equality of 12 bits. No physical lowering of CZs here.
        assert v == expected
        cnt["other_HMR_bits"] += 12

    def scale_word(w, h):
        # E1 interface. The full 378 T and 108 HMR are charged per call.
        # Test the input promise and algebra independently of the gate schedule.
        assert h or not w
        cnt["E1"] += 1
        if undo:
            v = mul(h, w)
            assert (mul(v, inv(h)) if h else 0) == w
        else:
            v = mul(w, inv(h)) if h else 0
            assert mul(h, v) == w
        return v

    def d_reduce(p):
        # D = Q^2 T + Q U. Squarings and monic terms are affine.
        for i in (range(r-3) if undo else reversed(range(r-3))):
            d[i] ^= times(sq(p), d[i+4], i+4 == r)
            d[i+2] ^= times(sq(s), d[i+4], i+4 == r)

    def n_reduce(p):
        # N = Q W + J.
        for i in (range(r-2) if undo else reversed(range(r-2))):
            n[i] ^= times(p, n[i+2])
            n[i+1] ^= times(s, n[i+2])

    def head():
        p = times(a, b)
        if not undo:
            d_reduce(p)
            d[2] ^= times(s, d[3], r == 3)
            check_release(d[0], mul(p, d[2]))
            check_release(d[1], mul(s, d[2]) ^ mul(p, d[3]))
            d[:2] = a, b
            n_reduce(p)
            n[0] ^= times(a, n[1])
        else:
            n[0] ^= times(a, n[1])
            n_reduce(p)
            assert d[:2] == [a, b]
            d[0] = times(p, d[2])
            d[1] = times(s, d[2]) ^ times(p, d[3], r == 3)
            d[2] ^= times(s, d[3], r == 3)
            d_reduce(p)
        check_release(p, mul(a, b))

    def divide():
        # U0 toggles through U(a),U(b); no spare word survives any E1.
        if not undo:
            n[0] = scale_word(n[0], s)
            n[1] ^= n[0]
        u, v = (b, a) if undo else (a, b)
        i, j = (1, 0) if undo else (0, 1)
        d[2] ^= times(u, d[3], r == 3)
        n[i] = scale_word(n[i], d[2])
        d[2] ^= times(s, d[3], r == 3)
        n[j] = scale_word(n[j], d[2])
        d[2] ^= times(v, d[3], r == 3)
        if undo:
            n[1] ^= n[0]
            n[0] = scale_word(n[0], s)

    def adjust():
        g, h = n[:2]
        if r >= 4:
            z = times(b, g) ^ times(a, h)
            for i in range(r-3):
                n[i+2] ^= times(z, d[i+4], i+4 == r)
                n[i+3] ^= times(g ^ h, d[i+4], i+4 == r)
            check_release(z, mul(b, g) ^ mul(a, h))
        n[2] ^= times(g ^ h, d[3], r == 3)

    def recover():
        if r < 4:
            return
        p = times(a, b)
        for i in (reversed(range(r-3)) if undo else range(r-3)):
            d[i+2] ^= times(p, d[i+4], i+4 == r)
            d[i+3] ^= times(s, d[i+4], i+4 == r)
        check_release(p, mul(a, b))

    if not undo:
        head()
        divide()
        adjust()
        recover()
    else:
        recover()
        adjust()
        divide()
        head()
    cnt["T"] = cnt["ordinary_mul"] * 42 + cnt["E1"] * 378
    cnt["HMR_bits_including_E1"] = 108*cnt["E1"] + cnt["other_HMR_bits"]
    target = (31 + 2*undo if r == 3 else 8*r + 9 + 3*undo)
    assert cnt["T"] == target * 42 and cnt["E1"] == 3
    return d, n, cnt


def bias_model():
    # The infinite-precision comparisons use integers only.
    L, t, h = 256, 33, 37
    n, C = M - L, 1 << h
    choices = comb(L, 2)*M*M
    den = comb(n, t) * M**t
    top = [abs(sum(comb(z, j)*comb(n-z, t-j)*(-M)**j
                   for j in range(t+1))) for z in range(70)]
    num = max(top)
    assert 0 < num < den and choices > C

    def minimum(v, w):
        # Least d with 2^d * w >= v.
        d = (v - 1).__floordiv__(w).bit_length()
        assert 2**(d-1)*w < v <= 2**d*w
        return d

    diff = (choices - C)*den
    return dict(first_positions=L, later_positions=n, pairs_and_amplitudes=choices,
                advice_bits=h, worst_z=top.index(num), abs_numerator=num,
                denominator=den, neg_log2_bias_approx=log2(den/num),
                adaptive_min=minimum(diff, C*num),
                keyed_two_round_min=minimum(diff**2, choices*C*C*num*num),
                common_projection_min=minimum(diff**2, choices*C*num*num))


def fixtures():
    rnd = Random(SEED)
    for k in range(36):
        for trial in range(3):
            xs = sorted(rnd.sample(range(1, Q), k))
            yield "uniform_by_weight", [(x, rnd.randrange(1, Q)) for x in xs]
        xs = sorted(rnd.sample(range(1, Q), k))
        directed = []
        for x in xs:
            deriv = 1
            for y in xs:
                if x != y:
                    deriv = raw(deriv, x ^ y)
            e = inv(raw(x, deriv))
            assert raw(e, raw(x, deriv)) == 1
            directed.append((x, raw(e, x)))
        yield "inverse_derivative", directed
    for k in [1, 2, 33, 34, 35]:
        for start in [1, Q-k]:
            yield "consecutive_equal_g", [(x, M) for x in range(start, start+k)]
    # Nonzero labels whose sum is zero.
    yield "zero_S0", [(1, 3), (2, 5), (M, 6)]


def check():
    groups, pads, first = Counter(), Counter(), Counter()
    ledger = {}
    witness = {}
    for family, nodes in fixtures():
        k = len(nodes)
        groups[family] += 1
        gold = [(0, 0)] * (35-k) + nodes
        s = direct(nodes, 70)
        if family == "inverse_derivative" and k:
            assert s[:k] == [0] * (k-1) + [1]
            if k == 35:
                witness = dict(first_two=nodes[:2], first_35_moments=s[:35])
        d, n = from_series(s)
        assert moments(d, n) == s
        labels = partition(d)
        assert labels == [a for a, _ in gold]
        # All actual input to this point in the decoder was the syndrome.
        # The classical partition, Padé and the later selectors are not priced.
        reg_d, reg_n = d[:], n[:]
        all_pairs = []
        active = s
        for r in range(35, 2, -2):
            a, b = labels[35-r:37-r]
            pads[int(a == 0) + int(b == 0)] += 1
            if r == 35:
                first[int(a == 0) + int(b == 0)] += 1
            out_d, out_n, cnt = pair_step(reg_d, reg_n, a, b)
            assert ledger.setdefault(r, {}).setdefault("forward", cnt) == cnt
            u, v = (a, out_n[0]), (b, out_n[1])
            all_pairs.extend((u, v))
            assert [u, v] == gold[35-r:37-r]
            reg_d, reg_n = out_d[2:], out_n[2:]
            # Reconstruct the genuine intermediate r-1 boundary, then r-2.
            mid_d, mid_n = insert(reg_d, reg_n, v)
            for pair, local_d, local_n in [(u, mid_d, mid_n), (v, reg_d, reg_n)]:
                x, g = pair
                updated = []
                for value in active[:-2]:
                    updated.append(value ^ g)
                    g = raw(g, x)
                assert moments(local_d, local_n) == updated
                active = updated
        all_pairs.append((reg_d[0], reg_n[0]))
        assert reg_d[1] == 1 and all_pairs == gold
        # Reverse without using the original syndrome, label oracle or old tails.
        reg_d, reg_n = [all_pairs[-1][0], 1], [all_pairs[-1][1]]
        for r in range(3, 36, 2):
            (a, g), (b, h) = all_pairs[35-r:37-r]
            ref_d, ref_n = insert(*insert(reg_d, reg_n, (b,h)), (a,g))
            reg_d, reg_n, cnt = pair_step([a,b] + reg_d, [g,h] + reg_n,
                                          a, b, True)
            assert ledger[r].setdefault("reverse", cnt) == cnt
            assert reg_d == ref_d and reg_n == ref_n
        assert (reg_d, reg_n) == (d, n) and moments(reg_d, reg_n) == s
    cases = sum(groups.values())
    sums = {}
    for which in ("forward", "reverse"):
        sums[which] = sum((v[which] for v in ledger.values()), Counter())
    subtotal = sums["forward"]["T"] + sums["reverse"]["T"] + 5288 + 20125
    assert subtotal == 257253
    return dict(
        VERIFIED=dict(scope="Classical algebra, isolated identities and integer bounds only",
                      field_modulus=hex(MOD), seed=hex(SEED), cases=cases, families=groups,
                      weights="0..35 inclusive", first_two_number_of_pads=first,
                      all_blocks_number_of_pads=pads, forward_pair_blocks=cases*17,
                      recovered_single_step_prefixes=cases*34, reverse_pair_blocks=cases*17,
                      k35_inverse_derivative=witness, bias_bound=bias_model(), mismatches=0),
        PROJECTED=dict(
            scope="With root labels given. No synthesis of state conversion or coherent selector",
            per_block=ledger, pair_totals=sums, prior_removed_T=194208+756,
            prior_retained_T=5288+20125, conditional_T=subtotal,
            local_Q=877, residual_exclusive_T_at_877=round(316513.386314-subtotal, 6),
            measured_total_T=None, global_Q=None, build=False))


if __name__ == "__main__":
    result = check()
    Path("EVIDENCE.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["VERIFIED"], indent=2))
    print(json.dumps({k: v for k, v in result["PROJECTED"].items() if k != "per_block"}, indent=2))
