# SPDX-License-Identifier: Apache-2.0
r"""Fixed DQI (70 words). Run python -I -B ..\guard.py check.py from here.
Only field-word permutations. No circuit, hidden pivot tape, or gate claim.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chair"))
import mirror70 as ref

np, mul, inv, eq = ref.np, ref.mul, ref.I, ref.eq
N = 70
FROB = {r: np.arange(4096, dtype=np.int32) for r in (2, 4, 16)}
for r in FROB:
    for _ in range(r.bit_length() - 1):
        FROB[r] = ref.sq(FROB[r])


def reciprocate(x):
    """Replace a unit by its inverse modulo u**len(x), in the same words.

    For a normalized X, the layers X -> X**(1+r) have exponents
    3, 5, 17. Their product 255 is -1 modulo 256. Any omitted
    layer is the identity at this precision. In a layer, coefficients
    strictly below k are unchanged until the update of k is complete.
    The vector reductions batch independent field products for replay.
    """
    assert x[0].all() and len(x) <= N
    h = inv[x[0]]
    x[0] = h                   # constant 1 is implicit until the final scale
    x[1:] = mul(x[1:], h)
    for r, table in FROB.items():
        if r >= len(x):
            break
        # Cache *encodings* for this batched CPU replay. At k every
        # cached index used below is < k, hence identical in the live x.
        log = ref.p.L[x]
        powers = ref.p.L[table[x[:(len(x)-1)//r+1]]]
        for k in range(len(x) - 1, r - 1, -1):
            # Sources x[j] and x[k-r*j] are both below x[k].
            width = (k - 1) // r
            if width:
                products = ref.p.E[powers[1:width+1] + log[k-r:0:-r]]
                x[k] ^= np.bitwise_xor.reduce(products, axis=0)
            if k % r == 0:
                x[k] ^= table[x[k//r]]
    x[1:] = mul(x[1:], h)


def apply_units(x, active):
    if active.all():
        reciprocate(x)
    elif active.any():
        part = x[:, active]
        reciprocate(part)
        x[:, active] = part


def extract(x):
    """Write the generalized t stream over S. No emitted word is read.
    Nonnegative debt counts zeros before the unit. Negative debt means
    that many more raw quotient coefficients, already formed, to emit.
    """
    debt = np.zeros(x.shape[1], np.int32)
    for k in range(len(x)):
        active = (debt >= 0) & (x[k] != 0)
        apply_units(x[k:], active)
        x[k] ^= 1
        debt = np.where(active, -debt, debt + 1)


def restore(x):
    """Take the code alone to the moments. The only rescans are over
    the as-yet unconsumed code prefix. Neither extracted run lengths
    nor copies of the input are arguments to this inverse.
    """
    for k in range(len(x)-1, -1, -1):
        debt = np.zeros(x.shape[1], np.int32)
        for word in x[:k]:
            debt = np.where((debt >= 0) & (word != 1), -debt, debt + 1)
        x[k] ^= 1
        apply_units(x[k:], (debt >= 0) & (x[k] != 0))


def shifts(j, d):
    # Coefficients of z**j * (1+z)**(2*(d-j)) in characteristic two.
    return (j+2*v for v in range(d-j+1) if v & (d-j) == v)


def paired(v, d, back):
    """Fixed d. v = z^(d+1) P* plus H mirrored into the first d+1
    pairs (forward) or the new polynomial (inverse).  Pair sums never
    change.  One pivot scale per pair, then only additions to other pairs.
    """
    m = len(v)-1
    pairs = (m+1)//2
    core = (v ^ v[::-1])[d:len(v)-d]
    assert core[0].all()
    for j in (range(d+1) if back else range(d, -1, -1)):
        line = ref.blank(pairs-j, v.shape[1])
        for shift in shifts(j, d):
            tail = shift-j
            size = min(len(core), len(line)-tail)
            if size > 0:
                line[tail:tail+size] ^= core[:size]
        eq(line[0], core[0])
        value = mul(v[j], inv[core[0]]) if back else v[j].copy()
        delta = v[j] ^ (value if back else mul(value, core[0]))
        if pairs > j+1:
            add = mul(value, line[1:])
            v[j+1:pairs] ^= add
            v[-pairs:-j-1] ^= add[::-1]
        v[j] ^= delta
        v[m-j] ^= delta
    eq((v ^ v[::-1])[d:len(v)-d], core)


def check_pair_lift(p, h, expected):
    d = len(h)-1
    v = np.zeros_like(expected)
    v[d+1:d+1+len(p)] = p[::-1]
    v[:d+1] ^= h
    v[-d-1:] ^= h[::-1]
    paired(v, d, False)
    eq(v, expected)
    paired(v, d, True)
    eq(v[:d+1], h)
    v[-d-1:] ^= v[:d+1][::-1]
    eq(v[d+1:d+1+len(p)][::-1], p)


def grow(p, h):
    """Block of length 2*d+1. h in increasing orders, h[0] nonzero."""
    d = len(h)-1
    assert h[0].all() and p[0].all()
    if d == 0:
        return ref.reflect(p, h[0] ^ 1)
    pad = np.vstack((p, np.zeros_like(p[:1])))
    out = ref.blank(len(p)+2*d+1, p.shape[1])
    out[d+1:d+1+len(p)] = p[::-1]
    core = pad ^ pad[::-1]
    for j in range(d+1):
        row = mul(core, h[j])
        for shift in shifts(j, d):
            out[shift:shift+len(core)] ^= row
    check_pair_lift(p, h, out)
    return out


def shrink(v, d):
    """Reverse a block from its polynomial alone. d comes from v + v*."""
    # v+v* = z^d (P+zP*). Cancel the d+1 low coefficients in order.
    size = len(v) - 2*d - 1
    assert size >= 1
    core = (v ^ v[::-1])[d:d+size+1]
    assert core[0].all()
    scale = inv[core[0]]
    a = v.copy()
    h = ref.blank(d+1, v.shape[1])
    for j in range(d+1):
        h[j] = mul(a[j], scale)
        row = mul(core, h[j])
        for shift in shifts(j, d):
            a[shift:shift+len(core)] ^= row
    assert h[0].all() and not a[:d+1].any() and not a[d+1+size:].any()
    return a[d+1:d+size+1][::-1], h


def to_packed(t, stats):
    """Complete blocks and trailing 1s only. Return P right-aligned
    without its last coefficient (P(1)=1). Comparison routine on words.
    """
    n, w = t.shape
    out = ref.blank(n, w)
    p = ref.blank(n+1, w)
    p[0] = 1
    pos = np.zeros(w, np.int32)
    for i in range(n):
        ix = np.flatnonzero(pos == i)
        if not len(ix):
            continue
        for d, sub in ref.groups(ref.first(t[i:, ix] ^ 1)):
            ids = ix[sub]
            if d == n-i:
                continue
            b = 2*d+1
            if i+b > n:
                raise ValueError("truncated nonzero quotient has no complete P block")
            h = t[i+d:i+b, ids] ^ 1
            p[:i+b+1, ids] = grow(p[:i+1, ids], h)
            pos[ids] = i+b
            stats[d] += len(ids)
    assert (np.bitwise_xor.reduce(p, axis=0) == 1).all()
    for k, sel in ref.groups(pos):
        assert (t[k:, sel] == 1).all()
        out[n-k:, sel] = p[:k, sel]
    return out


def from_packed(out):
    n, w = out.shape
    t = np.ones_like(out)
    # Right alignment reveals the virtual degree even if P[top] vanishes.
    pos = n - ref.first(out)
    p = ref.blank(n+1, w)
    for k, sel in ref.groups(pos):
        p[:k, sel] = out[n-k:, sel]
        p[k, sel] = 1 ^ np.bitwise_xor.reduce(p[:k, sel], axis=0)
    for k in range(n, 0, -1):
        ix = np.flatnonzero(pos == k)
        if not len(ix):
            continue
        v = p[:k+1, ix]
        for d, sub in ref.groups(ref.first(v ^ v[::-1])):
            assert 2*d+1 <= k
            ids = ix[sub]
            a, h = shrink(v[:, sub], d)
            low = k - (2*d+1)
            p[:low+1, ids] = a
            t[low+d:k, ids] = h ^ 1
            pos[ids] = low
    assert not pos.any() and (p[0] == 1).all()
    return t


def expected_packed(s):
    """Independent trajectory in the old correction chart, for tests only."""
    z = np.vstack((ref.homogeneous(s.shape[1]), s))
    lev = np.zeros(s.shape[1], np.int32)
    ref.advance(z, lev, 0, 35, False, Counter())
    packed = np.zeros_like(s)
    for m, sel in ref.groups(lev):
        a, b, e = ref.ag.decode(z[:, sel], m)
        assert not e.any()
        p, _, _ = ref.convert(a[::-1], b[::-1])
        packed[N-2*m:, sel] = p[:-1]
    return packed, 2*lev

def fused(x, back):
    """Fixed 70-word layout [reversed remaining S | P without P[top]].
    Only the current polynomial and residual are used in each direction.
    The Python arrays p and row evaluate the transition, not gate scratch.
    """
    n, w = x.shape
    degree = n-ref.first(x) if back else np.zeros(w, np.int32)
    for k in (range(n, 0, -1) if back else range(n)):
        ids = np.flatnonzero(degree == k)
        if not len(ids):
            continue
        r = n-k
        p = x[r:, ids]
        p = np.vstack((p, 1 ^ np.bitwise_xor.reduce(p, axis=0)))
        assert p[0].all()
        lengths = ref.first(p ^ p[::-1]) if back else ref.first(x[:r, ids][::-1])
        for d, sub in ref.groups(lengths):
            if not back and d == r:      # terminal zeros already at the left
                continue
            b = 2*d+1
            ix = ids[sub]
            if back:
                assert b <= k
                prev, h = shrink(p[:, sub], d)
                x[r+b:, ix] = prev[:-1]
                x[r+d+1:r+b, ix] = 0
                x[r:r+d+1, ix] = h[::-1]
                row = x[:r+d+1, ix][::-1]
                reciprocate(row)
                x[:r+d+1, ix] = row[::-1]
                degree[ix] -= b
            else:
                assert b <= r
                row = x[:r-d, ix][::-1]
                reciprocate(row)
                x[:r-b, ix] = row[d+1:][::-1]
                x[r-b:, ix] = grow(p[:, sub], row[:d+1])[:-1]
                degree[ix] += b
    if back:
        assert not degree.any()
    else:
        eq(degree, n-ref.first(x))


def audit_fused(s, output):
    frame = s[::-1].copy()
    fused(frame, False)
    eq(frame, output)
    fused(frame, True)
    eq(frame, s[::-1])


def parity_unit(x):
    """Second derivation for normalized units. A(v)+u B(v), v=u^2.
    The middle two updates need just A, D and linear Frobenius maps.
    """
    assert (x[0] == 1).all()
    if len(x) <= 2:
        return
    a, b = x[::2], x[1::2]
    for i in range(1, len(b)):
        b[i] ^= np.bitwise_xor.reduce(mul(a[i:0:-1], b[:i]), axis=0)
    # b = D = B/A. Now form A' = 1/(A (1+v D^2)).
    parity_unit(a)
    for i in range(1, len(a)):
        # D(v)^2 only has even powers of v.
        j = (i-1)//2+1
        a[i] ^= np.bitwise_xor.reduce(mul(FROB[2][b[:j]], a[i-1::-2]), axis=0)
    for i in range(len(b)-1, 0, -1):
        b[i] ^= np.bitwise_xor.reduce(mul(a[i:0:-1], b[:i]), axis=0)


def tri_cost(n):
    if n < 2:
        return 0
    return n-1 + tri_cost(n//2) + tri_cost(n-n//2)


def sparse_cost(n):
    # Unit lower triangular multiply/divide on n words by 1+v D(v)^2.
    # Split the target at h. Each source parity goes to the opposite one.
    if n < 2:
        return 0
    h = n//2
    pairs = [(len(range(r, h, 2)), len(range(h+((1-r-h) % 2), n, 2))) for r in (0, 1)]
    return (sparse_cost(h) + sparse_cost(n-h) +
            sum(p+q-1 for p, q in pairs if p and q))


def parity_cost(n):
    # Linear contribution from the constant 1 in A' costs no product.
    if n <= 2:
        return 0
    a, b = (n+1)//2, n//2
    return parity_cost(a) + 2*tri_cost(b) + sparse_cost(a-1)


def check_middle_maps():
    """For every interpolation size used by the parity bound verify
    the linear basis and its inverse, then test independent dot products.
    Linear maps are not charged as field multiplications in this bound.
    """
    rng = np.random.default_rng(9071)
    pairs = 0
    for m in range(1, 35):
        points = np.arange(m, dtype=np.int32)
        v = np.ones((m, m), np.int32)
        for j in range(1, m):
            v[j] = mul(points, v[j-1])
        a = v.copy()
        q = np.eye(m, dtype=np.int32)
        for j in range(m):
            # Leading minors are Vandermonde matrices on distinct points.
            assert a[j, j] != 0
            scale = inv[a[j, j]]
            a[j] = mul(a[j], scale)
            q[j] = mul(q[j], scale)
            col = a[:, j:j+1].copy()
            col[j] = 0
            a ^= mul(col, a[j])
            q ^= mul(col, q[j])
        eq(a, np.eye(m, dtype=np.int32))
        eq(np.bitwise_xor.reduce(mul(v[:, :, None], q[None, :, :]), axis=1), a)
        for p in range(1, m+1):
            t = m+1-p
            coeff = rng.integers(0, 4096, m, dtype=np.int32)
            x = rng.integers(0, 4096, p, dtype=np.int32)
            weights = np.bitwise_xor.reduce(mul(q, coeff), axis=1)
            at_points = np.bitwise_xor.reduce(mul(v[:p], x[:, None]), axis=0)
            products = mul(weights, at_points)
            calc = np.bitwise_xor.reduce(mul(v[:t], products), axis=1)
            expected = np.array([np.bitwise_xor.reduce(mul(x, coeff[j:j+p])) for j in range(t)])
            eq(calc, expected)
            pairs += 1
    return pairs


def numeric_schur(s):
    """Check each series in the conjecture directly, up to its first pole."""
    r = ref.correlations(s)
    t = s.copy()
    extract(t)
    audit_fused(s, expected_packed(s)[0])
    w = r[1:]
    f = ref.ag.solve(w, r[:-1], len(w))
    checks = 0
    stops = 0
    for i in range(N):
        eq(w[0], f[0])
        ok = f[0] != 1
        eq(~ok, t[i] == 1)
        stops += ref.pop(~ok)
        if not ok.any():
            break
        f, w, t = f[:, ok], w[:, ok], t[:, ok]
        a = f[0]
        den = f.copy()
        den[0] ^= 1
        z = ref.ag.solve(f, den, len(f))
        eq(z[0], t[i])
        eq(z[0], mul(a, inv[a ^ 1]))
        den = w.copy()
        den[1:] ^= w[:-1]
        den[0] ^= 1
        eq(ref.series(z, den, len(w)), w)
        checks += len(a)
        if len(f) == 1:
            break
        den = mul(f, a)
        den[0] ^= 1
        f = ref.ag.solve(f[1:], den, len(f)-1)
        w = z[1:]                     # exactly Y = (Z+t)/z
        den = ref.sh(w[:-1], 1)
        den[0] ^= 1
        eq(ref.series(den, f, len(f)), w)
    return dict(rows=s.shape[1], regular_steps=checks, first_poles=stops,
                fused_layout_rows=s.shape[1])


def edge_cases():
    # One exact 2*d+1 block, at both ends of a full 70-word string.
    # Choose zero interior quotient coefficients to exercise escaped 1s.
    codes = []
    for d in range(35):
        for start in (0, N-(2*d+1)):
            t = np.zeros(N, np.int32)
            t[start:start+d] = 1
            t[start+d] = d+2
            t[start+d+1:start+2*d+1] = 1
            codes.append(t)
    codes.append(np.ones(N, np.int32))
    y = np.stack(codes, axis=1)
    stats = Counter()
    p = to_packed(y, stats)
    eq(from_packed(p), y)
    assert set(stats) == set(range(35))
    s = y.copy()
    restore(s)
    audit_fused(s, p)
    extract(s)
    eq(s, y)
    # Directly test the same paired primitive on every regular degree.
    for n in range(70):
        p0 = np.arange(2, n+3, dtype=np.int32)[:, None]
        if n == 0:
            p0[0] = 1
        else:
            p0[-1] = 1 ^ np.bitwise_xor.reduce(p0[:-1], axis=0)
        h = np.array([[4094-n]], np.int32)
        check_pair_lift(p0, h, ref.reflect(p0, h[0] ^ 1))
    # Finite prefixes which do not describe an exact terminal polynomial.
    # The series permutation itself must remain invertible.
    trunc = np.zeros((N, 35), np.int32)
    for i in range(35):
        trunc[35+i:, i] = 10+i
    x = trunc.copy()
    extract(x)
    eq(ref.first(x ^ 1), np.arange(35, 70))
    try:
        to_packed(x, Counter())
    except ValueError as exc:
        assert "truncated" in str(exc)
    else:
        raise AssertionError("truncation was silently accepted")
    restore(x)
    eq(x, trunc)
    # All lengths of the unit inversion, with non-prime-field inputs.
    rng = np.random.default_rng(9070)
    for length in range(1, N+1):
        a = rng.integers(0, 4096, (length, 19), dtype=np.int32)
        a[0] = rng.integers(1, 4096, 19, dtype=np.int32)
        b = a.copy()
        reciprocate(b)
        normalized = mul(a, inv[a[0]])
        parity_unit(normalized)
        eq(mul(normalized, inv[a[0]]), b)
        one = ref.series(a, b, length)
        assert (one[0] == 1).all() and not one[1:].any()
    return dict(complete_streams=y.shape[1], fused_layout_streams=y.shape[1], all_zero_moments=1,
                complete_d_inclusive=[0, 34], paired_regular_degrees=70, truncated_streams=35,
                truncated_d_inclusive=[35, 69], random_unit_series=N*19,
                middle_product_shapes=check_middle_maps())


def cohort(src):
    blocks = Counter()
    stops = Counter()
    counts = Counter()
    h = ref.Hs("raw_S", "code", "packed_P")
    witness = None
    for pos, part in ref.pieces(src, 4096):
        s = part[:N]
        t = s.copy()
        extract(t)
        ell, _, old = ref.actual(s)
        eq(ell, ref.first(t == 1))
        eq(old, np.where(np.arange(N)[:, None] < ell, t, 0))
        out = to_packed(t, blocks)
        exact, length = expected_packed(s)
        eq(out, exact)
        eq(length, N-ref.first(out))
        assert (length >= ell).all()
        counts["support_35"] += ref.pop(length == N)
        counts["smaller_support"] += ref.pop(length < N)
        counts["mirror_regular_to_end"] += ref.pop(length == ell)
        counts["mirror_internal_pole"] += ref.pop(length > ell)
        counts["mirror_true_early_end"] += ref.pop((length == ell) & (ell < N))
        counts["regular_prefix_words"] += int(ell.sum())
        stops.update(map(int, ell[length > ell]))
        if witness is None and (length > ell).any():
            j = int(np.flatnonzero(length > ell)[0])
            k = int(ell[j])
            d = int(ref.first(t[k:, j:j+1] ^ 1)[0])
            assert d > 0
            audit_fused(s[:, j:j+1], out[:, j:j+1])
            witness = dict(row_zero_based=pos+j, first_pole_zero_based=k,
                           degree=int(length[j]), d=d, fused_layout_ok=True,
                           encoded_block=t[k:k+2*d+1, j].tolist(),
                           s_sha256=hashlib.sha256(ref.canonical_bytes(s[:, j:j+1])).hexdigest())
        for key, array in zip(h.values(), (s, t, out), strict=True):
            key.update(ref.canonical_bytes(array))
        decoded = from_packed(out)
        eq(decoded, t)
        restore(decoded)
        eq(decoded, s)
    assert counts["mirror_internal_pole"] + counts["mirror_regular_to_end"] == len(src)
    return dict(rows=len(src), counts=dict(counts),
                blocks_by_d=dict(sorted(blocks.items())),
                first_internal_pole_positions=dict(sorted(stops.items())),
                first_witness=witness, sha256=ref.hexes(h), failures=0)


def costs():
    # Count the actual elementary word loop on the ordinary path. No
    # zero-skipping inside a layer, no physical prices baked into the count.
    layers = {r: sum((k-1)//r for n in range(1, N+1) for k in range(r, n))
              for r in FROB}
    power_terms = sum(1 for n in range(1, N+1) for r in FROB
                      for k in range(r, n) if k % r == 0)
    tails = N*(N-1)//2
    normalizations = 2*tails
    simple = sum((n-1)*(n-2)//2 for n in range(1, N+1)) + normalizations
    lifted = sum(layers.values()) + normalizations
    parity = sum(parity_cost(n) for n in range(1, N+1)) + normalizations
    assert parity < lifted < simple
    return dict(ordinary_per_direction=dict(
        scalar_inversions=N, normalization_products=normalizations,
        fermat_layer_products=layers, linear_power_terms=power_terms,
        actual_dense_products=lifted, separate_buffer_recurrence_products=simple,
        products_avoided=simple-lifted, parity_interpolation_upper_bound=parity),
        explicit_suffix_lower_bound=dict(
            GF12_product_outputs_each=tails, independent_tail_bits_each=12*tails,
            GF12_product_outputs_both=2*tails))


def main():
    data = ref.data6()
    tests = edge_cases()
    print("VERIFIED synthetic", tests, flush=True)
    schur = numeric_schur(np.vstack((data[:32, :N], data[-32:, :N])).T.astype(np.int32))
    print("VERIFIED chart", schur, flush=True)
    runs = {}
    for name in ("historical", "directed", "weighted"):
        runs[name] = cohort(data[ref.COHORTS[name]])
        print("VERIFIED", name, runs[name]["counts"], runs[name]["blocks_by_d"], flush=True)
    assert sum(v["rows"] for v in runs.values()) == 103078
    c = costs()
    measured = dict(scope="Word permutations and polynomial identities only",
                    data_words=N, word_bits=12, cohorts=runs,
                    schur_series=schur, synthetic=tests, arithmetic=c)
    missing = [
        "A different representation or fused blocks to meet the T target",
        "Reversible routing, prefix tests, normalization and uncomputation",
        "Gate realization, HMR signs, phase, peak width and integration"
    ]
    projected = dict(
        scope="Explicit suffix after each regular step, nonlinear tail operations charged as 42 T GF(4096) products",
        T_per_product=42,
        ordinary_lower_bound_T_both=42*c["explicit_suffix_lower_bound"]["GF12_product_outputs_both"],
        ordinary_lift_products_only_T_both=84*c["ordinary_per_direction"]["actual_dense_products"],
        parity_products_only_upper_bound_T_both=84*c["ordinary_per_direction"]["parity_interpolation_upper_bound"],
        target_T_both_exclusive=75000, physical_T=None, peak_Q=None, HMR=None,
        build=False, net_saving=None, missing=missing)
    handoff = dict(track=HERE.name, source_call=r"python -I -B ..\guard.py check.py",
                   scope="70 raw moments to normalized reflections, including generalized odd blocks and packed polynomial inverse",
                   verified=dict(rows=103078, internal_poles_by_cohort={
                       name: run["counts"]["mirror_internal_pole"] for name, run in runs.items()},
                       failures=0, ordinary_products_each=c["ordinary_per_direction"]["actual_dense_products"]),
                   projected=projected, missing=missing, build=False, net_saving=None)
    for file, value in [("receipt.json", dict(VERIFIED=measured, PROJECTED=projected)),
                        ("handoff.json", handoff)]:
        (HERE / file).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                            allow_nan=False) + "\n", encoding="utf-8")
    print("VERIFIED", c, flush=True)


if __name__ == "__main__":
    main()
