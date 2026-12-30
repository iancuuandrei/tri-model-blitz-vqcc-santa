# SPDX-License-Identifier: Apache-2.0
"""Joint odd-gap and double-clock characteristic-two map for the 70-word DQI test.

No supplied cuts, consumed moments, W, quotient log or support label in either
direction. Arrays are word references, not a simulator of a physical circuit.
"""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'chair'))
import stieltjes as s
from projective import word_sample

# The library imports ascend through older rounds, including a different
# parity.py. Resolve the two test references by exact path.
def chair_module(name):
    source = HERE.parent/'chair'/(name+'.py')
    spec = importlib.util.spec_from_file_location('dqi09_'+name, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(HERE.parent/'chair'))
tr = chair_module('transfer')
sys.modules['transfer'] = tr
transfer = tr.transfer
product_tape = chair_module('parity').product_tape

np, I, mul, sq, eq = s.np, s.I, s.mul, s.sq, s.eq
N = 70
SEED = 904273
CHARTS = ('P', 'E', 'R')


def words(a):
    return np.ascontiguousarray(a.T, dtype='<u2').tobytes()


def one(batch):
    return np.ones((1, batch), np.int32)


def frame(f, g, p):
    # Of the two declared top coefficients exactly one is an implicit 1.
    n = N - len(p)
    assert (len(f), len(g)) == s.wc(n) and f[0].all()
    if n & 1:
        assert (g[-1] == 1).all()
        g = g[:-1]
    else:
        assert (f[-1] == 1).all()
        f = f[:-1]
    z = np.vstack((f, g, p))
    assert z.shape[0] == N
    return z


def unpack(z, n):
    a = (n + 1) // 2
    f, g = z[:a], z[a:n]
    if n & 1:
        g = np.vstack((g, one(z.shape[1])))
    else:
        f = np.vstack((f, one(z.shape[1])))
    assert f[0].all()
    return f, g, z[n:]


def triangle(y, f, stride, undo):
    """y *= f(x^stride) or y /= f(x^stride), using the same cells.

    A vector slice multiplies one source and scatters independent products.
    Each scatter can instead be serialized into single-word XORs.
    """
    assert f[0].all()
    if not len(y):
        return
    if undo:
        u = I[f[0]]
        for j in range(len(y)):
            y[j] = mul(u, y[j])
            col = y[j+stride:j+stride*len(f):stride]
            if len(col):
                col ^= mul(y[j], f[1:1+len(col)])
    else:
        for j in range(len(y)-1, -1, -1):
            col = y[j+stride:j+stride*len(f):stride]
            if len(col):
                col ^= mul(y[j], f[1:1+len(col)])
            y[j] = mul(f[0], y[j])


def parity_pass(f, d, y, k, scale, back):
    """Overwrite y in place. Its first k entries vanish in the forward pass.

    F^2*x^k*Pnew = D^2*y + scale*F*D.
    On a single odd block y=P/x^ell, k=ell+1, scale=1.
    On two ordinary clocks y=P, k=2, scale=second quotient.
    """
    assert len(y) >= k
    if back:
        assert not y[:k].any()
        triangle(y[k:], sq(f), 2, False)
    else:
        triangle(y, sq(d), 2, False)
    # No product polynomial is stored. One scaled operand is sufficient.
    for j in range(min(len(f), len(y))):
        a = f[j] if scale is None else mul(scale, f[j])
        c = min(len(d), len(y) - j)
        y[j:j+c] ^= mul(a, d[:c])
    if back:
        triangle(y, sq(d), 2, True)
    else:
        assert not y[:k].any()
        triangle(y[k:], sq(f), 2, True)


def high(g, f, q):
    # g <- g + (q F) div x^k. On odd input the top 1 is untouched.
    for i in range(len(q)):
        u = f[len(q)-i:]
        if len(u):
            g[:len(u)] ^= mul(q[i], u)


def single(z, n, ell, back):
    """Fixed branch; k temporary cells = ell zeros and one helper word."""
    k = ell+1
    h = ell+k
    if not back:
        f, g, p = unpack(z, n)
        assert not p[:ell].any() and p[ell].all() and len(p) >= h
        y = p[ell:]
        # Interpret ell leading zeros and a clean helper as k zero cells.
        q = np.vstack((p[:ell], s.blank(1, z.shape[1])))
        q[0] ^= 1
        triangle(q, y[:k], 1, True)
        high(g, f, q)
        triangle(q, f, 1, False)
        d = np.vstack((q, g))
        parity_pass(f, d, y, k, None, False)
        # k zeros now supply the low ell slots of Q and the clean helper.
        return frame(d, np.vstack((y[:ell], f)), y[k:])
    d, b, tail = unpack(z, n+h)
    assert not b[:ell].any() and b[ell].all()
    f = b[ell:]
    y = np.vstack((b[:ell], s.blank(1, z.shape[1]), tail))
    parity_pass(f, d, y, k, None, True)
    q, g = d[:k], d[k:]
    triangle(q, f, 1, True)
    high(g, f, q)
    triangle(q, y[:k], 1, False)
    q[0] ^= 1
    assert not q.any()
    return frame(f, g, np.vstack((q[:ell], y)))


def second(f, g, p):
    # Only for a nonzero first pivot. W0 = G0/F0 exactly.
    assert p[0].all() and len(p) >= 2
    z = mul(sq(I[p[0]]), p[1])
    if len(g):
        z ^= mul(g[0], I[f[0]])
    return z


def double(z, n, back):
    """F and D remain present together, the intervening row is never copied.

    At the long pass the two helpers are D0 and v. The two words vacated by
    the annihilation hold D0 and Q0 on output. All other changes are shears,
    nonzero scalings, triangular maps and rewiring on this branch.
    """
    assert not n % 2
    if not back:
        f, g, p = unpack(z, n)
        a = I[p[0]]
        v = I[second(f, g, p)]
        assert v.all()
        g ^= mul(a, f[1:])
        a = mul(a, f[0])
        a = mul(a, v)
        g[:] = mul(v, g) ^ f[:-1]
        d = np.vstack((a, g, one(z.shape[1])))
        parity_pass(f, d, p, 2, v, False)
        f[:-1] = mul(I[v], f[:-1] ^ g)
        v = mul(a, I[v])
        return frame(d, np.vstack((v, f[:-1])), p[2:])
    d, q, tail = unpack(z, n+2)
    a, g = d[0], d[1:-1]
    assert q[0].all()
    v = mul(a, I[q[0]])
    f = np.vstack((mul(v, q[1:]) ^ g, one(z.shape[1])))
    assert f[0].all()
    p = np.vstack((s.blank(2, z.shape[1]), tail))
    parity_pass(f, d, p, 2, v, True)
    g[:] = mul(I[v], g ^ f[:-1])
    a = mul(a, I[v])
    a = mul(a, I[f[0]])
    g ^= mul(a, f[1:])
    # Two local zero checks are the inverse of loading u and v.
    v ^= I[second(f, g, p)]
    a ^= I[p[0]]
    assert not a.any() and not v.any()
    return frame(f, g, p)


def forward(src):
    z = src.copy()
    pos = np.zeros(z.shape[1], np.int32)
    stats = Counter()
    for n in range(N):
        ids = np.flatnonzero(pos == n)
        if not len(ids):
            continue
        for ell, subset in s.groups(s.first(z[n:, ids])):
            ix = ids[subset]
            if ell == N-n:
                continue
            h = 2*ell+1
            assert n+h <= N
            if ell == 0 and n % 2 == 0:
                use = second(*unpack(z[:, ix], n)) != 0
                sub = ix[use]
                if len(sub):
                    z[:, sub] = double(z[:, sub], n, False)
                    pos[sub] += 2
                    stats['double'] += len(sub)
                ix = ix[~use]
            if len(ix):
                z[:, ix] = single(z[:, ix], n, ell, False)
                pos[ix] += h
                stats['single_'+str(h)] += len(ix)
    assert not (pos & 1).any()
    # Pure permutation plus zero extension. Input to inverse contains only D[1:] and V.
    out = np.zeros_like(z)
    for m, ix in s.groups(pos//2):
        assert not z[2*m:, ix].any()
        out[:m, ix] = z[:m, ix][::-1]
        out[35:35+m, ix] = z[m:2*m, ix][::-1]
    return out, stats


def backward(out):
    deg = s.degree(out[:35]) + 1
    z = np.zeros_like(out)
    for m, ix in s.groups(deg):
        assert not out[35+m:, ix].any()
        z[:m, ix] = out[:m, ix][::-1]
        z[m:2*m, ix] = out[35:35+m, ix][::-1]
    pos = 2*deg
    stats = Counter()
    for t in range(N, 0, -1):
        ids = np.flatnonzero(pos == t)
        if not len(ids):
            continue
        d, q, _ = unpack(z[:, ids], t)
        for ell, subset in s.groups(s.first(q)):
            ix = ids[subset]
            n = t - 2*ell - 1
            assert n >= 0
            if ell == 0 and t % 2 == 0:
                # The previous G0 is D1 + (D0/Q0)*Q1.
                y = d[1, subset].copy()
                if len(q) > 1:
                    y ^= mul(mul(d[0, subset], I[q[0, subset]]), q[1, subset])
                use = y != 0
                sub = ix[use]
                if len(sub):
                    z[:, sub] = double(z[:, sub], t-2, True)
                    pos[sub] -= 2
                    stats['double'] += len(sub)
                ix = ix[~use]
            if len(ix):
                z[:, ix] = single(z[:, ix], n, ell, True)
                pos[ix] = n
                stats['single_'+str(2*ell+1)] += len(ix)
    assert not pos.any()
    return z, stats


def compare_external(src, out, ref):
    """Test oracle only. The tape is never used in forward or backward."""
    stats = Counter()
    tape, cuts = transfer(src, stats)
    other, ends = product_tape(src, Counter())
    eq(tape, other)
    eq(cuts, ends)
    eq(cuts, 2*(s.degree(out[:35])+1))
    w = s.blank(71, src.shape[1])
    w[0] = 1
    w[1:36] = out[:35]
    for m, ids in s.groups(cuts//2):
        w[36:36+m, ids] = s.phi(w[:m+1, ids], out[35:35+m, ids])
    expected, _ = s.build(tape)
    eq(w, expected)
    ref.update(words(tape))


def suite(name, reference):
    rows = s.data6()[s.COHORTS[name]]
    h = s.Hs('moments', 'compact_D1_V', 'recovered', 'support', 'oracle_quotients')
    stats = Counter()
    checked = 0
    for pos, arr in s.pieces(rows, 4096):
        src = arr[:N]
        out, count = forward(src)
        rec, undo_count = backward(out)
        eq(rec, src)
        assert count == undo_count
        stats.update(count)
        deg = s.degree(out[:35])+1
        # The old column 70 is the initial run of unit steps, not the support.
        for key, x in zip(('moments', 'compact_D1_V', 'recovered', 'support'),
                          (src, out, rec, deg)):
            h[key].update(words(x))
        # Expensive independent rational, parity and terminal oracles are
        # deliberately outside both maps. All exceptions, plus a fixed stride.
        sl = slice(0, None, 64 if name == 'weighted' else 1)
        compare_external(src[:, sl], out[:, sl], h['oracle_quotients'])
        checked += len(deg[sl])
    hashes = s.hexes(h)
    assert hashes['moments'] == hashes['recovered'] == reference['hashes']['moments']
    assert hashes['support'] == s.read(HERE.parent/'receipts'/'lookahead.json')['VERIFIED']['cohorts'][name]['hashes']['support']
    expanded = Counter()
    for key, num in stats.items():
        if key == 'double':
            expanded['block_1'] += 2*num
        else:
            expanded['block_'+key[7:]] += num
    assert dict(expanded) == reference['stats']
    print('VERIFIED', name, len(rows), stats['double'], hashes['compact_D1_V'], flush=True)
    return dict(rows=len(rows), failed=0, matched_inverse_dispatch=True,
                statistics=dict(sorted(stats.items())), hashes=hashes,
                independent_oracle_rows=checked)



def collision():
    """All 4094 choices in the exact [2,6] obstruction and remainder repair."""
    g = np.arange(2, 4096, dtype=np.int32)
    u = I[g]
    raw = np.tile(np.stack((u, u, u ^ 1)), (24, 1))[:70]
    tape, cuts = transfer(raw, Counter())
    assert (cuts == 6).all() and not tape[6:].any()
    ones = np.ones_like(g)
    eq(tape[:6], np.stack((g, u, ones, u, mul(sq(g), I[g ^ 1]), mul(g ^ 1, u))))
    f = one(len(g))
    b = f[:0]
    for v in tape[2:6][::-1]:
        f, b = s.plus(mul(v, f), s.sh(b, 1)), f
    eq(f, np.stack((ones, g ^ 1, ones)))
    eq(b, np.stack((ones, ones)))
    out, _ = forward(raw)
    eq(backward(out)[0], raw)
    fa = np.stack((ones, ones))
    fb = np.vstack((out[:3][::-1], one(len(g))))
    eq(fb, np.stack((ones, 0*g, 0*g, ones)))
    eq(out[35:38][::-1], mul(np.stack((g, ones, ones)), I[g ^ 1]))
    eq(fb, s.plus(s.prod(f, fa), s.sh(mul(g, b), 1)))
    # H=1+x. Here J=G_a=g and taking a remainder is evaluation at x=1.
    tagged = fb.copy()
    tagged[0] ^= g
    j = np.bitwise_xor.reduce(tagged, axis=0)
    eq(j, g)
    tagged[0] ^= j
    eq(tagged, fb)
    assert len(np.unique(raw[0])) == len(np.unique(j)) == 4094
    print('VERIFIED bridge', len(g), flush=True)
    return dict(cuts=[2, 6], weight=3, distinct_inputs=len(g), raw_bridge_frames=1,
                repaired_bridge_frames=len(np.unique(j)), failed=0,
                moments_sha256=hashlib.sha256(words(raw)).hexdigest())


def port_views(z, n):
    # Three corresponding ports on identical cases, only for the rank test.
    f, g, p = unpack(z, n)
    e = s.ag.solve(p, f, len(p))
    r = s.ag.solve(e, f, len(p))
    return {'P': z, 'E': frame(f, g, e), 'R': frame(f, g, r)}


def binary_columns(data):
    # One Python integer per bit-column, across the deterministic examples.
    u = np.ascontiguousarray(data.astype('<u2')).view(np.uint8)
    bits = np.unpackbits(u, axis=1, bitorder='little').reshape(len(u), -1, 16)
    packed = np.packbits(bits[:, :, :12], axis=1, bitorder='little')
    return [int.from_bytes(b, 'little') for b in packed.transpose(0, 2, 1).reshape(-1, packed.shape[1])]


def add_columns(basis, cols):
    rank = 0
    for x in cols:
        while x:
            i = x.bit_length()-1
            q = basis[i]
            if not q:
                basis[i] = x
                rank += 1
                break
            x ^= q
    return rank


def test_rank():
    """Finite witnesses on deterministic legal syndromes with exactly 35 errors.

    An affine frame of 840 bits can contribute at most 841 dimensions, even
    if first/last rows contain a constant. Each extra carried bit can contribute
    one more. No factor of 42 is assumed here.
    """
    _, _, points, coeff = word_sample(35, 1856, np.random.default_rng(SEED))
    assert points.shape == coeff.shape == (35, 1856)
    assert points.all() and coeff.all() and np.diff(np.sort(points, axis=0), axis=0).all()
    src = s.blank(N, points.shape[1])
    for j in range(N):
        src[j] = np.bitwise_xor.reduce(coeff, axis=0)
        coeff = mul(coeff, points)
    src_digest = hashlib.sha256(words(src)).hexdigest()
    y = src.copy()
    left = port_views(y, 0)
    ranks = {k: [] for k in CHARTS}
    witnesses = {k: hashlib.sha256() for k in CHARTS}
    sizes = []
    for n in range(0, N, 2):
        ii = np.flatnonzero(y[n] != 0)
        sel = second(*unpack(y[:, ii], n)) != 0
        ii = ii[sel]
        y = double(y[:, ii], n, False)
        right = port_views(y, n+2)
        assert len(ii) >= 1728
        sizes.append(len(ii))
        for k in CHARTS:
            x0 = left[k][:, ii[:1728]]
            x1 = right[k][:, :1728]
            witnesses[k].update(words(x0))
            witnesses[k].update(words(x1))
            mat = np.vstack((x0, x1))
            cols = binary_columns(mat)
            assert len(cols) == 1680
            rank = add_columns([0]*1728, [(1 << 1728)-1] + cols)
            ranks[k].append(rank)
        left = right
    assert (s.degree(y[:35][::-1])+1 == 35).all()
    # With one constant and two 840-bit frames 1681 is an absolute upper bound.
    print('VERIFIED binary ranks', {k: (min(x), max(x)) for k, x in ranks.items()}, flush=True)
    assert all(1 <= min(x) <= max(x) <= 1681 for x in ranks.values())
    bounds = {}
    for k, rs in ranks.items():
        delta = [r - 841 for r in rs]
        residual = [max(0, t-49) for t in delta]
        nonlinear_words = sum((t+11)//12 for t in residual)
        bounds[k] = dict(min_excess_bits_by_cut=min(delta),
                         excess_bits_after_49_helpers_each_way=sum(residual),
                         nonlinear_words_each_way=nonlinear_words,
                         nonlinear_words_both_ways=2*nonlinear_words)
    return dict(source='fixed-weight 35 distinct nonzero field points and nonzero labels',
                seed=SEED, initial_cases=src.shape[1], input_sha256=src_digest,
                ordinary_survivors=sizes, chosen_per_cut=1728,
                cuts=list(range(0, N, 2)), frame_pair_sha256=s.hexes(witnesses),
                rank_constant_X_Y=ranks, conditional_dimension_bounds=bounds)


def dense_counts():
    # Data incidence, not the number of T or the rank of convolution.
    def terms(length, variables):
        return sum(max(0, length-2*i) for i in range(variables))
    a = sum(terms(N-n, (n+2)//2) + terms(N-n-1, (n+1)//2) for n in range(N))
    b = sum(terms(N-2*m, m+1) + terms(N-2*m-2, m) for m in range(35))
    return dict(scope='One complete 70-unit path. Variable-coefficient terms in the two parity triangular passes only, per direction. The implicit monic coefficient is free.',
                single_clocks=a, fused_pairs=b, fewer_terms=a-b)


def main():
    print('START max_parity', flush=True)
    witness = collision()
    chair = s.read(HERE.parent/'receipts'/'stieltjes.json')['VERIFIED']['cohorts']
    rank = test_rank()
    tests = {k: suite(k, chair[k]) for k in ('historical', 'directed', 'weighted')}
    scope = ('Joint reversible P,F,G word map without W, from 70 moments to 35+35 compact D[1:],V and back. '
             'Odd blocks and paired ordinary clocks. Independent rank witnesses at every even cut. '
             'No assertion about a physical circuit, HMR or a full decoder.')
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    verified = dict(scope=scope, code_sha256=code, cohorts=tests, data_words=70,
                    repaired_bridge_witness=witness,
                    branch_word_schedule=dict(single_extra_persistent_words=1,
                                              double_extra_persistent_words=2,
                                              includes_gate_workspace=False),
                    parity_triangles=dense_counts(), rank_witness=rank)
    costs = {k: v['nonlinear_words_both_ways']*42
             for k, v in rank['conditional_dimension_bounds'].items()}
    missing = ['coherent controls, physical temporary registers, HMR and phase',
               'a cheaper arithmetic representation or bypass of the priced full ports',
               'weighted terminal, scan, and integrated two-way circuit']
    projected = dict(build=False, net_saving=None, full_T=None, peak_Q=None, HMR=None,
                     new_score=None, missing=missing,
                     model='Every nonlinear primitive emits at most 12 bits and costs at least 42 T. Fixed affine ports for each even cut, at most 49 other bits. Each chart considered separately.',
                     conditional_minimum_T_both_ways=costs,
                     target_T_exclusive=190000, physical_lower_bound_T=None)
    summary = dict(track='max_parity', source_call='free_width_arch_09/max_parity/check.py via ../guard.py',
                   scope=scope, verified=dict(rows=sum(x['rows'] for x in tests.values()),
                       independent_oracle_rows=sum(x['independent_oracle_rows'] for x in tests.values()),
                       rank_ranges={k: [min(x), max(x)] for k, x in rank['rank_constant_X_Y'].items()},
                       bridge_witness=witness,
                       double_steps_weighted=tests['weighted']['statistics'].get('double', 0),
                       parity_triangles=verified['parity_triangles']),
                   projected=projected, missing=missing, build=False, net_saving=None)
    for name, result in [('receipt.json', dict(VERIFIED=verified, PROJECTED=projected)),
                         ('handoff.json', summary)]:
        path = HERE/name
        text = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n'
        path.write_text(text, encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8')) == result
        print(name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()

