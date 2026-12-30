# SPDX-License-Identifier: Apache-2.0
r"""Independent algebra checks only. Run with python -I -B ..\guard.py check.py."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random

ORDER = 4095
EXP = [1]
for _ in range(1, ORDER):
    x = EXP[-1] << 1
    EXP.append(x ^ (0x1053 if x & 4096 else 0))
assert len(set(EXP)) == ORDER and 0 not in EXP
LOG = [0] * 4096
for i, x in enumerate(EXP):
    LOG[x] = i
EXP *= 2


def m(x, y):
    return EXP[LOG[x]+LOG[y]] if x and y else 0


def inv(x):
    assert x
    return EXP[ORDER-LOG[x]]


def pw(x, n):
    return EXP[LOG[x]*n % ORDER] if x else int(n == 0)


def trim(p):
    while p and not p[-1]:
        p.pop()
    return p


def coef(p, i):
    return p[i] if 0 <= i < len(p) else 0


def add(p, q):
    out = p.copy() if len(p) >= len(q) else q.copy()
    for i, t in enumerate(q if len(p) >= len(q) else p):
        out[i] ^= t
    return trim(out)


def scale(p, x):
    return trim([m(a, x) for a in p])


def prod(p, q):
    if not p or not q:
        return []
    out = [0]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i+j] ^= m(a, b)
    return trim(out)


def divmod_poly(p, q):
    assert q
    a = p.copy()
    b = [0]*(len(a)-len(q)+1)
    d = inv(q[-1])
    while len(a) >= len(q):
        i = len(a)-len(q)
        c = b[i] = m(a[-1], d)
        for j, t in enumerate(q):
            a[i+j] ^= m(c, t)
        trim(a)
    return b, a


def val(p, x):
    z = 0
    for a in reversed(p):
        z = a ^ m(x, z)
    return z


def deriv(p):
    return trim([a if i % 2 else 0 for i, a in enumerate(p) if i])


def moments(pairs, n=70):
    out = [0]*n
    for x, g in pairs:
        for i in range(n):
            out[i] ^= g
            g = m(g, x)
    return out


def rootpoly(xs):
    p = [1]
    for x in xs:
        p = prod(p, [x, 1])
    return p


def four_rev(p, degree):
    return [coef(p, degree-i) for i in range(4)]


def series(num, den):
    assert coef(den, 0) == 1
    w = []
    for j in range(4):
        t = coef(num, j)
        for i in range(j):
            t ^= m(w[i], coef(den, j-i))
        w.append(t)
    return w


def prefix(s):
    """Two reduced polynomial rows, one from each side of the degree crossing."""
    assert len(s) == 66
    v, f = [], [0]*66+[1]
    u, r = [1], trim(s[::-1])
    while len(r) >= len(u):
        q, rem = divmod_poly(f, r)
        (v, f), (u, r) = (u, r), (add(v, prod(q, u)), rem)
    d, e = len(u)-1, len(f)
    u, r = scale(u, inv(u[-1])), scale(r, inv(u[-1]))
    v, f = scale(v, inv(f[-1])), scale(f, inv(f[-1]))
    assert len(r) <= d and len(v) <= e and d+e == 67
    assert add(prod(u, f), prod(v, r)) == [0]*66+[1]
    return (d, e, u, v, four_rev(u, d), four_rev(v, e),
            four_rev(r, d-1), four_rev(f, e-1))


def tail_coordinates(row, t):
    _, _, _, _, u, v, r, f = row
    w = series(add(r, prod(u, t)), add(f, prod(v, t)))
    assert series(add(r, prod(f, w)), add(u, prod(v, w))) == t
    # Independent expansion. With a fixed prefix, only the last two products
    # t[0]^2*t[0] and t[0]^2*t[1] are nonlinear over the binary field.
    c, (zero, h, j, l), lam = series(r, f), series(v, f), pw(f[1], 2)
    assert not zero
    x, y, z, t3 = t
    x2, h2 = pw(x, 2), pw(h, 2)
    assert w == [
        c[0] ^ x,
        c[1] ^ y ^ m(h, x2),
        c[2] ^ z ^ m(lam, x) ^ m(j, x2) ^ m(h2, m(x2, x)),
        c[3] ^ t3 ^ m(lam, y) ^ m(l ^ m(lam, h), x2)
        ^ m(h, pw(y, 2)) ^ m(h2, m(x2, y)) ^ m(pw(h, 3), pw(x, 4))]
    return w


def padded(row, w):
    """Solve A* w = B* mod z^4. Include X^(35-k) implicitly at the low end."""
    d, e, u, v = row[:4]
    x, y, z, t = w
    ar, br, k = [1], [], d
    if d == 35:
        br = w
    elif d == 34:
        if z:
            ar = [1, m(t, inv(z))]
            k = 35
        br = prod(ar, w)[:3]
    elif d == 33:
        delta = pw(y, 2) ^ m(x, z)
        if delta:
            ar = [1, m(m(y, z) ^ m(x, t), inv(delta)),
                  m(pw(z, 2) ^ m(y, t), inv(delta))]
            k = 35
        elif x:
            ar = [1, m(y, inv(x))]
            k = 34
        br = prod(ar, w)[:2]
    elif d == 32 and x:
        ar = series([1], scale(w, inv(x)))
        br, k = [x], 35
    assert series(br, ar) == w
    a = trim([0]*(36-d-len(ar)) + ar[::-1])
    b = trim([0]*(36-e-len(br)) + br[::-1])
    den = add(prod(a, u), prod(b, v))
    assert len(den) == 36 and den[-1] == 1
    return k, den, a, b


# Additive polynomials L_h have kernel {0,...,2^h-1}.
LS = [[0, 1]]
OMEGA = []
for j in range(11):
    vj = val(LS[j], 1 << j)
    assert vj
    OMEGA.append(vj)
    LS.append(prod(LS[j], add(LS[j], [vj])))


def fold(p, w):
    """Decompose p = P(Z)+X Q(Z), Z=X^2+wX. Norm to the next quotient."""
    a, b = [], []
    for c in reversed(p):
        a, b = trim([c]+b), add(a, scale(b, w))
    r = [m(z, z) for pair in itertools.zip_longest(a, b, fillvalue=0) for z in pair]
    return add(trim(r), scale(prod(a, b), w))


def select_two(den):
    fs = [den]
    for w in OMEGA:
        fs.append(fold(fs[-1], w))
    a = b = 0
    for h in range(11, -1, -1):
        ya, yb = val(LS[h], a), val(LS[h], b)
        left_a = val(fs[h], ya) == 0
        left_b = val(fs[h], yb) == 0
        multiple = val(deriv(fs[h]), yb) == 0
        # While the paths coincide b wants rank 2. After splitting both
        # paths want the minimum in their respective half.
        take_left_b = left_b and (a != b or multiple)
        a ^= (not left_a) << h
        b ^= (not take_left_b) << h
    return a, b


def forward(s):
    row = prefix(s[:66])
    w = tail_coordinates(row, s[66:])
    k, den, alpha, beta = padded(row, w)
    a, b = select_two(den)
    dp = deriv(den)
    def weight(x):
        if not x:
            return 0
        assert val(den, x) == 0
        uq, vq = val(row[2], x), val(row[3], x)
        if vq:
            return m(val(alpha, x), inv(m(vq, val(dp, x))))
        return m(val(beta, x), inv(m(uq, val(dp, x))))
    u, v = weight(a), weight(b)
    rest = [t ^ z for t, z in zip(s, moments([(a, u), (b, v)], 66))]
    return rest+[b, v, a, u], (row[0], k, w, alpha, beta, den)


def inverse(state):
    row = prefix(state[:66])
    assert row[0] <= 33
    b, v, a, u = state[66:]
    tail = series(row[6], row[4])
    return [t ^ z for t, z in zip(state[:66]+tail, moments([(a, u), (b, v)]))]



def trace(x):
    z = 0
    for _ in range(12):
        z ^= x
        x = m(x, x)
    return z


C = next(x for x in range(1, 4096) if pw(x, 16) == x and trace(x) == 1)


def family(k):
    groups = {}
    for x in range(1, 4096):  # Fixture construction only.
        if k == 35:
            t = pw(x, 35)
            g = inv(pw(x, 34))
        else:
            e = pw(x, 32) ^ pw(x, 2)
            if not e:
                continue
            c = pw(x, 2) ^ x ^ C
            t = m(pw(c, 17), inv(e))
            g = inv(m(e, pw(c, 16)))
        groups.setdefault(t, []).append((x, g))
    assert len(groups) == (120 if k == 34 else 117)
    assert all(len(pairs) == k and t for t, pairs in groups.items())
    return sorted(groups.items())


def independent_binary(cols):
    pivots = {}
    basis = []
    for col in cols:
        p = col
        while p:
            b = p.bit_length()-1
            if b not in pivots:
                pivots[b] = p
                basis.append(col)
                break
            p ^= pivots[b]
    return basis


def bitcolumns(words):
    return [sum(((w >> j) & 1) << i for i, w in enumerate(words))
            for j in range(12)]


def monomials(words, degree):
    bits = bitcolumns(words)
    cols = [(1 << len(words))-1]
    for k in range(1, degree+1):
        for factors in itertools.combinations(bits, k):
            col = factors[0]
            for f in factors[1:]:
                col &= f
            cols.append(col)
    return independent_binary(cols)


def rank_f(rows):
    """Rank certificate for a rejected interpolation, never part of forward/inverse."""
    pivots = {}
    for row in rows:
        for i in range(len(row)):
            a = row[i]
            if not a:
                continue
            if i not in pivots:
                pivots[i] = scale(row, inv(a))
                break
            p = pivots[i]
            for j in range(i, len(p)):
                row[j] ^= m(a, p[j])
    return len(pivots)


def interpolation_audit(samples, degree):
    ts = [t for t, _ in samples]
    support = [[x for x, _ in pairs[:len(pairs)-33]] for _, pairs in samples]
    r = len(support[0])
    cols = monomials(ts, degree)
    def block(i, coefs):
        return [v if (col >> i) & 1 else 0 for v in coefs for col in cols]
    def locator_rows():
        for i, xs in enumerate(support):
            for x in xs:
                yield block(i, [pw(x, j) for j in range(r+1)])
    def recurrence_rows():
        for i, xs in enumerate(support):
            for j in range(4-r):
                yield block(i, [0]*j + rootpoly(xs) + [0]*(3-r-j))
    out = {'binary_dimension': len(cols),
           'locator_rank_columns': [rank_f(locator_rows()), len(cols)*(r+1)],
           'four_moments_rank_columns': [rank_f(recurrence_rows()), len(cols)*4]}
    for name, targets in (
            ('positions', support),
            ('pair_moments', [moments(p[:r], 4) for _, p in samples]),
            ('projective', [rootpoly(xs)[:r] for xs in support])):
        bits = [x for words in zip(*targets) for x in bitcolumns(words)]
        out[name+'_independent_bits_mod_code'] = len(independent_binary(cols+bits))-len(cols)
    return out


def digest(seq):
    z = hashlib.sha256()
    for i in seq:
        z.update(i.to_bytes(2, 'little'))
    return z.hexdigest()


def weighted_fixture(xs, numerator):
    dp = deriv(rootpoly(xs))
    return [(x, m(val(numerator, x), inv(val(dp, x)))) for x in xs]


counts = Counter()
weights = Counter()
signatures = []
pivots = []


def test(pairs, tag):
    pairs = sorted(pairs)
    k = len(pairs)
    assert len({x for x, _ in pairs}) == k and all(x and y for x, y in pairs)
    s = moments(pairs)
    out, (d, k1, w, a, b, den) = forward(s)
    (x, g), (y, h), *rest = [(0, 0)]*(35-k) + pairs
    assert k1 == k and den == [0]*(35-k)+rootpoly([z for z, _ in pairs])
    assert out == moments(rest, 66)+[y, h, x, g]
    assert inverse(out) == s
    counts[tag] += 1
    weights[k, d] += 1
    signatures.extend(s+out)
    return s, out, (d, w, a, b)


def pencil_audit(k):
    samples = family(k)
    common = set()
    extended = set()
    for t, pairs in samples:
        s, out, extra = test(pairs, 'pencil_'+str(k))
        if k == 35:
            assert s == [0]*34 + [1]+[0]*34 + [t]
        else:
            sp, op, extra_plus = test([(1, 1)]+pairs, 'pencil_34_plus_one')
            assert sp == [z ^ 1 for z in s]
            assert op == out[:68]+[1, 1]
            sp[67] ^= t
            sp[69] ^= t ^ pw(t, 2)
            extended.add(tuple(sp))
            s[67] ^= t
            s[69] ^= t ^ pw(t, 2)
        common.add(tuple(s[:69] if k == 35 else s))
    assert len(common) == 1 and len(extended) == (k == 34)
    return {'size': len(samples), 'normalized_sha256': digest(next(iter(common))),
            'first_and_last_minima': [[t, [x for x, g in p[:k-33]]]
                                      for t, p in (samples[0], samples[-1])],
            'degrees': {j: interpolation_audit(samples, j) for j in (1, 2)}}


def run():
    data = {}
    for k in range(36):
        s, out, extra = test(weighted_fixture(range(1, k+1), [1]), 'leading_zeros')
        if k:
            assert s[:k] == [0]*(k-1)+[1]
    for k, n in [(34, [0, 1]), (35, [0, 0, 1]), (35, [C, 1, 1])]:
        s, out, (d, w, a, b) = test(weighted_fixture(range(1, k+1), n),
                                      'wrong_small_locator')
        assert d == 33 and a == [0]*(35-k)+n
        pivots.append(dict(k=k, d=d, numerator=n, w=w, A=a, B=b, output=out[66:]))
    assert test(weighted_fixture(range(1, 36), [0, 1]), 'pivot_d34_k35')[2][0] == 34
    for k in (34, 35):
        points = list(range(2, k+1))
        rest = weighted_fixture(points, [0]*(k-34)+[1])
        rest = [(x, m(g, inv(x ^ 1))) for x, g in rest]
        g1 = 1 if moments(rest, 1)[0] != 1 else 2
        s, out, (d, w, a, b) = test([(1, g1)]+rest, 'zero_V_at_selected_root')
        assert d == 33 and val(prefix(s[:66])[3], 1) == 0
    shared = weighted_fixture(range(1, 68), [1])
    for low, high in ((32, 35), (33, 34)):
        sa = test(shared[:low], 'ambiguous_k')[0]
        sb, out, (d, w, a, b) = test(shared[low:], 'ambiguous_k')
        assert d == low and sa[:66] == sb[:66] and sa[66] != sb[66]
    for k in (34, 35):
        data['pencil_'+str(k)] = pencil_audit(k)
        test([(x, 1) for x in range(4096-k, 4096)], 'late_minimum')
        test([(x, 1) for x in range(2048, 2048+k)], 'cluster')
    rng = random.Random(351234)
    for k in list(range(36))+[33, 34, 35]*24:
        pts = rng.sample(range(1, 4096), k)
        test([(x, rng.randrange(1, 4096)) for x in pts], 'uniform_directed')
    for k, expected in ((34, 110), (35, 201)):
        observed = data['pencil_'+str(k)]['degrees'][2]
        assert observed['locator_rank_columns'] == [expected, expected]
        assert observed['pair_moments_independent_bits_mod_code'] == 48
    assert all(weights[k, d] for k in (34, 35) for d in range(67-k, k+1))
    data.update(status='VERIFIED algebra only, local deterministic inputs',
                modulus='0x1053', c=C, cases=sum(counts.values()), tests=dict(counts),
                leading_pivot_examples=pivots, zero_mismatches=True, sha256=digest(signatures),
                top_k_d={str((k, d)): n for (k, d), n in sorted(weights.items()) if k >= 32})
    return data


if __name__ == '__main__':
    data = run()
    body = json.dumps(data, sort_keys=True, indent=2)
    Path('receipt.json').write_text(body+'\n', encoding='utf-8')
    print(body)


