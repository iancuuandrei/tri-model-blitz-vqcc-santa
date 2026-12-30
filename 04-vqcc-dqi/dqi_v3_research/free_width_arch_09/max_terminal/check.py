# SPDX-License-Identifier: Apache-2.0
r"""Fixed DQI 70-moment word experiment. No circuit, emission or score.
Run only as python -I -B ..\guard.py check.py from max_terminal.
"""
from pathlib import Path
from collections import Counter
import json
import sys

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND / 'chair'))
import stieltjes as st

np, mul, blank, eq = st.np, st.mul, st.blank, st.eq
N = 35
SQUARE = np.array([st.M.mul(i, i) for i in range(4096)], np.int32)
BITS = (0, 0, 1, 1, 0, 0)


def parse(t):
    """Complete blocks only. Each suffix of zeros starts at an even cut."""
    off = np.zeros(t.shape[1], np.int32)
    for i in range(70):
        ids = np.flatnonzero(off == i)
        if not len(ids):
            continue
        for ell, subset in st.groups(st.first(t[i:, ids])):
            if ell == 70-i:
                assert not i % 2
                continue
            j = i + 2*ell+1
            at = ids[subset]
            assert j <= 70 and t[i+ell, at].all()
            yield i, j, ell, at
            off[at] = j
    assert not (off & 1).any()


def reverse_blocks(t):
    # Reverse blocks, preserving internal order AND the right zero extension.
    # No read of any index from tape extraction. This map is its own inverse.
    a = np.zeros_like(t)
    count = np.zeros(t.shape[1], np.int32)
    for i, j, ell, ids in parse(t):
        a[70-j:70-i, ids] = t[i:j, ids]
        count[ids] = j
    out = np.zeros_like(t)
    for k, ids in st.groups(count):
        out[:k, ids] = a[70-k:, ids]
    return out


def continuant(t):
    """Row (w,z*u) for a tape, returned in the two 35-word monic slots.
    After block reversal u is the original numerator. No call to phi.
    """
    size = t.shape[1]
    left = blank(36, size)
    right = blank(35, size)
    left[0] = 1
    for i, j, ell, ids in parse(t):
        a, b = st.wc(i)
        c, f = st.wc(j)
        d = t[i+ell:j, ids]
        w = left[:a, ids].copy()
        v = st.prod(d, w)
        if len(v) < c:
            v = st.cut(v, c)
        if b:
            v[ell+1:ell+1+b] ^= right[:b, ids]
        left[:c, ids] = v
        right[:ell, ids] = 0
        right[ell:f, ids] = w
    # Active leading 1 belongs to w. Left pad BOTH rows by the same z^l.
    deg = st.degree(left)
    pad = blank(70, size)
    for m, ids in st.groups(deg):
        assert (left[m, ids] == 1).all() and left[0, ids].all()
        pad[35-m:35, ids] = left[:m, ids]
        pad[70-m:, ids] = right[:m, ids]
    return pad


def unpack_tape(wp):
    """Inverse of continuant, using only physical monic w and numerator."""
    size = wp.shape[1]
    level = 2*(35-st.first(wp[:35]))
    w = blank(36, size)
    u = blank(35, size)
    for n, ids in st.groups(level):
        m = n//2
        w[:m, ids] = wp[35-m:35, ids]
        w[m, ids] = 1
        u[:m, ids] = wp[70-m:, ids]
        assert not wp[35:70-m, ids].any()
    tape = blank(70, size)
    for j in range(70, 0, -1):
        ids = np.flatnonzero(level == j)
        if not len(ids):
            continue
        c, f = st.wc(j)
        for ell, ss in st.groups(st.first(u[:f, ids])):
            i = j-2*ell-1
            assert i >= 0
            a, b = st.wc(i)
            at = ids[ss]
            last = u[ell:f, at]
            cur = w[:c, at]
            d = st.ag.solve(cur, last, ell+1)
            assert d[0].all()
            r = st.plus(cur, st.prod(last, d))
            assert not r[:ell+1].any() and len(r) == b+ell+1
            tape[i+ell:j, at] = d
            w[:a, at] = last
            u[:b, at] = r[ell+1:]
            level[at] = i
    assert not level.any() and (w[0] == 1).all()
    return tape


# The entire weighted step below is branch-free in data, including m=0.
# w stores coefficients 0..34. Its coefficient 35 is the public constant 1.
def triangle(q, w, undo=False):
    """In-place high division by monic w. Reverse is the opposite shear order."""
    for i in (range(1, len(q)) if undo else range(len(q)-1, 0, -1)):
        q[:i] ^= mul(w[N-i:], q[i])


def low_xor(dst, w, q):
    # dst += (w*q) mod z^35, including all products at low positions only.
    for j in range(len(q)):
        dst[j:] ^= mul(w[:N-j], q[j])


def square_xor(dst, w, b):
    """dst += b^2 mod w, b and w unchanged, no reciprocal."""
    q = blank(34, b.shape[1])
    q[1::2] = SQUARE[b[18:]]
    triangle(q, w)
    dst[::2] ^= SQUARE[b[:18]]
    low_xor(dst, w, q)
    triangle(q, w, True)
    q[1::2] ^= SQUARE[b[18:]]
    assert not q.any()


def walk(w, a, b, undo=False):
    """Six reversible steps. One register finishes at z^2048 modulo w."""
    for c in (BITS[::-1] if undo else BITS):
        if undo:
            a, b = b, a
        square_xor(a, w, b)
        if c:
            a ^= b
        if not undo:
            a, b = b, a
    return a, b


def product_xor(dst, w, a, b):
    """dst += a*b mod w with a monic coefficient implicit only in w."""
    # The full product is an XOR oracle into dst and the high register.
    full = st.prod(a, b)
    dst ^= full[:N]
    q = full[N:]
    triangle(q, w)
    low_xor(dst, w, q)
    triangle(q, w, True)
    # Recompute the high band alone from unchanged controls to clear it.
    for i in range(1, len(a)):
        k = N-i
        if k < len(b):
            q[:len(b)-k] ^= mul(a[i], b[k:])
    assert not q.any()


def multiply_derivative(dst, w, y):
    der = blank(35, y.shape[1])
    der[::2] = np.vstack((w[1::2], np.ones_like(w[:1])))
    product_xor(dst, w, der, y)


def weighted_xor(dst, w, p):
    """dst += C*p mod w. Nonsquarefree zero padding is allowed.
    C=(Z^2+R^2/z)/w, Z=z^2048 mod w, R=Z^2 mod w.
    """
    a = np.zeros_like(w)
    z = np.zeros_like(w)
    z[32] = 1
    a, z = walk(w, a, z)
    r = np.zeros_like(w)
    square_xor(r, w, z)
    assert not r[0].any()
    high = blank(34, w.shape[1])
    high[::2] = SQUARE[r[18:]]
    high[1::2] = SQUARE[z[18:]]
    triangle(high, w)
    # Test-only assertion of exact division, independent of any output Y.
    low = np.zeros_like(w)
    low[::2] = SQUARE[z[:18]]
    low[1::2] = SQUARE[r[1:18]]
    low_xor(low, w, high)
    assert not low.any()
    product_xor(dst, w, high, p)
    triangle(high, w, True)
    high[::2] ^= SQUARE[r[18:]]
    high[1::2] ^= SQUARE[z[18:]]
    assert not high.any()
    square_xor(r, w, z)
    assert not r.any()
    a, z = walk(w, a, z, True)
    z[32] ^= 1
    assert not (a.any() or z.any())


def exchange(rows, backward=False):
    # A reversible map on (word, clean) by two XOR oracles and a register swap.
    # The two functions are mutual inverses on the active ideal z^l*(...), even
    # when zero has multiplicity l>=2. Off that subspace both XORs remain legal.
    w, src = rows[:35], rows[35:].copy()
    out = np.zeros_like(src)
    if backward:
        multiply_derivative(out, w, src)
        weighted_xor(src, w, out)
    else:
        weighted_xor(out, w, src)
        multiply_derivative(src, w, out)
    assert not src.any()
    return np.vstack((w, out))


def rational_inverse(wp):
    # Raw S is the expansion of p/w at z=0. Only w's HIGH coefficient
    # is monic. This audit of tape recovery uses a scalar reciprocal of w[0].
    out = blank(70, wp.shape[1])
    for ell, ids in st.groups(st.first(wp[:35])):
        w = np.vstack((wp[ell:35, ids], np.ones_like(wp[:1, ids])))
        assert w[0].all()
        p = st.cut(wp[35+ell:, ids], 70)
        out[:, ids] = st.ag.solve(p, w, 70)
    return out


def canonical(physical):
    """Audit-only public basis change to the chair's degree-<m K."""
    d = np.vstack((np.ones_like(physical[:1]), physical[34::-1]))
    k = physical[35:][::-1].copy()
    for _ in range(33):
        a = k[0].copy()
        k[:-1] = k[1:]
        k[-1] = 0
        k ^= mul(d[1:], a)
    assert (st.degree(k) < st.degree(d)).all()
    return np.vstack((d, k))


def recover(physical):
    """No level, S, V, quotient, branch decision or witness is an argument."""
    wp = exchange(physical, True)
    reverse = unpack_tape(wp)
    return reverse_blocks(reverse), rational_inverse(wp)


def evaluate(a, x):
    y = np.zeros_like(x)
    for c in a[::-1]:
        y = mul(y, x) ^ c
    return y


def root_test(physical, s, seen):
    """Independent exhaustive field scan for the first row at each degree."""
    points = np.arange(1, 4096, dtype=np.int32)
    degree = 35-st.first(physical[:35])
    for m in np.unique(degree):
        m = int(m)
        if m in seen:
            continue
        i = int(np.flatnonzero(degree == m)[0])
        d = np.r_[np.int32(1), physical[34::-1, i]]
        roots = points[evaluate(d, points) == 0]
        assert len(roots) == m
        values = mul(roots, evaluate(physical[35:, i], st.I[roots]))
        assert values.all()
        for u in s[:, i]:
            assert np.bitwise_xor.reduce(values, initial=0) == u
            values = mul(roots, values)
        seen.add(m)


def fixed_root():
    # Fixed x=1. Each ordinary transfer coefficient is affine in 1,t,t^-1.
    # Check every legal t and the combinatorial degree-four obstruction.
    a = 2
    pole = int(mul(a, st.I[1 ^ a]))
    t = np.arange(1, 4096, dtype=np.int32)
    t = t[(t != 1) & (t != pole)]
    assert len(t) == 4093
    d = blank(70, len(t))
    d[0] = 1
    d[1] = 1 ^ a
    d[2] = mul(1 ^ st.I[t], st.I[a])
    d[3] = mul(a, t)
    assert d[:4].all()
    wp = continuant(reverse_blocks(d))
    physical = exchange(wp)
    r = a ^ mul(1 ^ a, t)
    eq(wp[34], r)
    eq(wp[33], 1 ^ r)
    eq(wp[-2] ^ wp[-1], t)
    eq(np.bitwise_xor.reduce(physical[35:], axis=0), mul(t, st.I[r]))
    assert r.all() and (r != 1).all()
    ex = {0} | {(s * 2**k) % 4095 for s in (-1, 1) for k in range(12)}
    span = {0}
    hist = []
    for _ in range(6):
        span = {(x+y) % 4095 for x in span for y in ex}
        hist.append(len(span))
        if len(hist) == 4:
            assert span.isdisjoint([1364, 1365, 1366])
        if len(hist) == 5:
            assert 1365 not in span
    assert 1365 in span
    return dict(legal_t=len(t), root=1, pole=pole, signed_exponents_through_depth=hist,
                adjacent_missing_after_denominator=[1365, 1366], excluded_boolean_degree_at_most=4)


def stress():
    # All legal one-position locators. Walk is tested against an independent
    # table of square roots, not another modular powering implementation.
    x = np.arange(1, 4096, dtype=np.int32)
    w = blank(35, len(x))
    w[34] = x
    b = np.zeros_like(w)
    b[32] = 1
    a, z = walk(w, np.zeros_like(w), b)
    eq(evaluate(z, x), st.S[x])
    assert not z[:34].any()
    # Four unit Stieltjes blocks (1,1,c,t). The discriminant pole is legal
    # as a symbolic witness only; filter the actual test to split squarefree D.
    c = 2
    r = 1 ^ mul(c ^ 1, x)
    nz = r != 0
    lam = mul(mul(c, x[nz]), SQUARE[st.I[r[nz]]])
    tr = np.zeros_like(lam)
    for _ in range(12):
        tr ^= lam
        lam = SQUARE[lam]
    assert (tr <= 1).all()
    t = x[nz][tr == 0]
    assert len(t) == 2046
    tape = blank(70, len(t))
    tape[:2] = 1
    tape[2] = c
    tape[3] = t
    wp = continuant(reverse_blocks(tape))
    out = exchange(wp)
    frame = canonical(out)
    den = 1 ^ mul(c ^ 1, t)
    eq(frame[1], den)
    eq(frame[2], mul(c, t))
    eq(frame[36], mul(1 ^ t, st.I[den]))
    eq(frame[37], mul(mul(c, t), st.I[den]))
    assert not frame[38:].any()
    back, _ = recover(out.copy())
    eq(back, tape)
    pole = int(st.I[c ^ 1])
    assert pole and int(mul(c, pole)) and int(mul(c ^ 1, pole)) == 1
    return dict(fixed_root=fixed_root(), single_location_walk=len(x), four_units_c=c, legal_split_t=len(t),
                excluded_double_root_t=pole, min_laurent_span_with_zero=len(t)-1,
                failures=0)


def price():
    # Projected conservative rank for a clean XOR oracle. No HMR rebates.
    # Matrix-vector cross updates use n-1 products via the transposed
    # convolution on the two disjoint halves. Diagonal of w is 1.
    tri = [0, 0]
    for n in range(2, 36):
        tri.append(n-1+min(tri[j]+tri[n-j] for j in range(1, n)))
    def sqmod():
        return 2*tri[34]+35+34-1
    def prodmod(a):
        high = a-1
        return 2*(35+a-1)+2*tri[high]+35+high-1
    ranks = dict(six_steps_compute_and_clean=12*sqmod(),
                 padding_R_compute_and_clean=2*sqmod(),
                 high_C_solve_and_clean=2*tri[34],
                 apply_pC=prodmod(34), erase_with_derivative=prodmod(35))
    # One could avoid walk garbage by retaining all powers. Neither schedule
    # is being passed off as narrow. 2 walk rows + R + C + q + target.
    scratch = 2*35+35+34+33+35
    assert 34*2**5 < 2048 <= 34*2**6
    return dict(terminal_only=True, directions="one clean exchange, same on return",
                rank_model="balanced monic shear triangles, full interpolation, no HMR discount",
                products_by_part=ranks, triangular_products={"33":tri[33], "34":tri[34]},
                GF4096_products_each=sum(ranks.values()),
                T_if_42_per_product_each=42*sum(ranks.values()),
                direct_schedule_extra_words=scratch, direct_schedule_data_words=70+scratch,
                direct_schedule_data_qubits_before_local_ancillas=12*(70+scratch),
                complete_T=None, peak_Q=None, HMR=None, new_score=None,
                build=False, net_saving=None)


def test_cohort(src, name, reference):
    stats = Counter()
    degrees = set()
    hashes = st.Hs('raw', 'tape', 'dual', 'physical', 'normalized_terminal', 'recovered')
    for pos, batch in st.pieces(src, 4096):
        s = batch[:70]
        t = st.get_tape(s, stats)
        dual = continuant(reverse_blocks(t))
        physical = exchange(dual)
        # W(z)*S(z) == B(z) through order 69+l, independent of tape reversal.
        frame = canonical(physical)
        convolution = st.prod(frame[:36][::-1], s)
        eq(convolution[:35], dual[35:])
        assert not convolution[35:70].any()
        assert (st.first(convolution[70:]) >= st.first(dual[:35])).all()
        root_test(physical, s, degrees)
        rt, rs = recover(physical.copy())
        eq(rt, t)
        eq(rs, s)
        for h, obj in zip(hashes.values(), (s, t, dual, physical, frame, rs)):
            h.update(st.canonical_bytes(obj))
        if (pos+4096) % 24576 == 0:
            print('checked', name, pos+len(s[0]), flush=True)
    digests = st.hexes(hashes)
    assert digests['normalized_terminal'] == reference['hashes']['normalized_terminal']
    assert digests['raw'] == digests['recovered']
    assert stats == {k:v for k,v in reference['stats'].items() if k.startswith('block_')}
    assert len(src) == reference['rows']
    print("VERIFIED", name, len(src), digests['normalized_terminal'], flush=True)
    return dict(rows=len(src), failures=0, odd_blocks=dict(stats), hashes=digests,
                normalized_terminal_matches_lookahead=True, full_field_scan_degrees=sorted(degrees),
                independent_full_field_rows=len(degrees))


def main():
    checks = stress()
    print("VERIFIED stress", checks, flush=True)
    src = st.data6()
    fixture_hash = st.sha(src)
    assert fixture_hash == '4287662131e3d3ee235fc92cbe21abce321950db447ee554f4bd4d903ec979f8'
    ref = st.read(ROUND/'receipts'/'lookahead.json')['VERIFIED']['cohorts']
    cohorts = {name:test_cohort(src[st.COHORTS[name]], name, ref[name])
               for name in ('historical', 'directed', 'weighted')}
    total = sum(v['rows'] for v in cohorts.values())
    assert total == 103078
    verified = dict(scope="Words only, S -> true reversed odd blocks -> monic w,p -> w,Y -> tape and S.",
                    source_shape=list(src.shape), fixture_sha256=fixture_hash, cohorts=cohorts,
                    rows=total, errors=0, stress=checks, clean_XOR_word_roundtrip=True,
                    physical_output_words=70, implicit_w35=1,
                    public_scan="D(x)=x^35 w(1/x), K(x)=x Y(1/x) when D(x)=0 and x!=0",
                    forward_weighted_scalar_inverses=0, forward_weighted_modular_inverses=0,
                    frobenius_shear_bits=list(BITS), walk_depth=6, minimum_in_public_seed_model=6,
                    root_scan_rows=sum(v['independent_full_field_rows'] for v in cohorts.values()))
    missing = ["coherent reversed block routing and tape extraction",
               "gate lowering for every block length",
               "narrow reversible weighted step, controls, HMR, width and phase",
               "Chien remap and complete gate ledger"]
    project = price()
    project["missing"] = missing
    receipt = dict(VERIFIED=verified, PROJECTED=project)
    handoff = dict(track="max_terminal", source_call="python -I -B ..\\guard.py check.py",
                   scope=verified['scope'],
                   verified=dict(rows=total, failures=0, physical_words=70,
                                 terminal="C=(Z^2+R^2/z)/w, Y=C p mod w, inverse p=w' Y mod w",
                                 scan=verified['public_scan'],
                                 matches_lookahead=True, stress=checks,
                                 weighted_physical_sha256=cohorts['weighted']['hashes']['physical']),
                   projected=project, missing=missing, build=False, net_saving=None)
    for name, doc in (('receipt.json', receipt), ('handoff.json', handoff)):
        (HERE/name).write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                               encoding='utf-8')
    print("VERIFIED", total, "word round trips. PROJECTED", project['GF4096_products_each'],
          "products per clean exchange, no circuit.", flush=True)


if __name__ == '__main__':
    main()
