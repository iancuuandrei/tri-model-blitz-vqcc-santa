# SPDX-License-Identifier: Apache-2.0
r"""Isolated round 28 DQI S3. New CRT projection plus shared deflations.
Only the public local witnesses and Apache-2.0 leaves are used. No emission.
Run with the prescribed environment: python -I -B ..\guard.py check.py
"""
import ast
import hashlib
import json
from functools import cache
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
CHAIR = HERE.parent / 'chair'
R25 = LAB / 'free_width_arch_25'
LEAVES = LAB / 'source76' / 'polarized_gf16_kernels.py'
sys.path.insert(0, str(CHAIR))
import direct17 as d
from pivot import mulTerms, inv_into, payprod

A, M, D, g = d.A, d.M, d.D, d.g
mul, eq, lin, axpy, hold = d.mul, d.eq, d.linear, d.axpy, d.hold
mm, inv = M.mul, M.inv
assert len(mulTerms[12]) == 42 and len(d.tensor(D[0])) == 99


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def xsum(terms):
    z = 0
    for v in terms:
        z ^= int(v)
    return z


def bits(x):
    while x:
        i = x & -x
        yield i.bit_length()-1
        x ^= i


def mix(x, rows):
    return xsum(rows[i] for i in bits(x))


def dot(a, b):
    return xsum(mm(int(x), int(y)) for x, y in zip(a, b, strict=True))


# Only the two public leaf constants from #76. No compiler hooks.
@cache
def leaf(name):
    assert digest(LEAVES) == 'e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2'
    tree = ast.parse(LEAVES.read_text(encoding='utf-8-sig'))
    (result,) = [ast.literal_eval(x.value) for x in tree.body if isinstance(x, ast.Assign)
                 and getattr(x.targets[0], 'id', None) == name]
    return result


# --- CRT projection, independently checked on the complete coefficient basis.
def lagrange(points):
    return d.plan(d.matrix([d.powrow(a, len(points)) for a in points]))[1].T.tolist()


def rem_pair(coeff, delta):
    return tuple(dot(row, coeff) for row in A.quad_mod_coeffs(len(coeff)-1, delta))


def poly1(a, b, delta):
    u, v = a
    x, y = b
    return (mm(u, x) ^ mm(delta, mm(v, y)), mm(u, y) ^ mm(v, x ^ y))


@cache
def projection(i):
    """C mod L has N coefficients. Interpolate both C and (1+X) C at N+1 points."""
    m = 7-i
    n = 2*m
    _, weights = A.s3_tables()[3][i]
    tail = D[i+1:]
    L = [1]
    for dj in tail:
        L = A.poly_mul_scalar(L, [dj, 1, 1])
    assert len(L) == n+1 and all(rem_pair(L, dj) == (0, 0) for dj in tail)
    # Rows for X^r mod L, including both overflow coefficients of C.
    basis = np.eye(n+2, dtype=np.int32)
    for k in (n+1, n):
        basis[:, k-n:k+1] ^= mul(basis[:, k:k+1], np.asarray(L, np.int32))
    assert not basis[:, n:].any()
    points = tuple(range(n+1))
    terms = []
    for p, lp in zip(points, lagrange(points), strict=True):
        lhs = tuple(dot(v, d.powrow(p, n)) for v in basis[:, :n])
        rhs = []
        for dj, w in zip(tail, weights, strict=True):
            a, b = rem_pair(lp, dj)
            rhs.extend([mm(b, w), mm(a ^ b, w)])
        scalar = [(l, r, mm(p ^ 1, z) | (z << 12)) for l, r, z in mulTerms[12]]
        assert any(lhs) and any(rhs)
        terms.append((lhs, tuple(rhs), p, scalar))
    for k in range(n+2):
        for j in range(n):
            pair = (1, 0) if j % 2 == 0 else (0, 1)
            dj = tail[j//2]
            ck = tuple(row[k] for row in A.quad_mod_coeffs(n+1, dj))
            expected = tuple(mm(x, weights[j//2]) for x in poly1(ck, pair, dj))
            a = b = 0
            for left, right, p, _ in terms:
                v = mm(left[k], right[j])
                a ^= mm(p ^ 1, v)
                b ^= v
            assert (a, b) == expected, (i, k, j)
    return terms


def cross(s, c, q, ys, i, rev):
    m = 7-i
    if not m:
        return
    di = D[i]
    R, weights = A.s3_tables()[3][i]
    assert len(c) == 2*m+2
    mats = plane(len(c), di)
    lin(s, c, mats, True)
    use_new = (2*m+1)*42 < m*99
    for y in ys:
        # Only the lower slots are controls. The final scalar y[-1] is not used.
        t = s.alloc(24)
        if not rev:
            for a in y[:2]:
                s.apply_linear(a, d.linear_ops(R))

        def literal(mask=None):
            for j, w in enumerate(weights, i+1):
                yj = d.flat(y[2*(j-i):2*(j-i)+2])
                d.rem(s, c, D[j])
                if mask is None:
                    s.emit_bipartite(d.flat(c), yj, t, d.tensor(D[j], w))
                else:
                    s.pay_bipartite_hmr(d.flat(c), yj, mask, d.tensor(D[j], w))
                d.rem(s, c, D[j])

        if use_new:
            for left, right, _, scalar in projection(i):
                x, done_x = hold(s, c, left)
                b, done_b = hold(s, y[2:-1], right)
                s.emit_bipartite(x, b, t, scalar)
                done_b()
                done_x()
        else:
            literal()
        d.prod(s, q, [t[:12], t[12:]], y[:2], di)
        signs = s.hmr(t)
        # Pay using the original CRT definition, independent of the interpolation.
        literal(signs)
        s.settle(signs)
        if rev:
            for a in y[:2]:
                s.apply_linear(a, d.linear_ops(R)[::-1])
    lin(s, c, mats)
    d.no_scratch(s)


# --- Two-by-two outer product. Lift as in R27 chair/first.py with plain outputs.
@cache
def outer_terms():
    _, ev, weights = g.tensor_gf4096_42()
    t = []
    for i, (x, y) in enumerate(ev):
        inp = [int(x), int(y), int(x) << 12, int(y) << 12]
        out = [int(w) << (12*j) for j in range(4) for w in weights[2*i:2*i+2]]
        for a, b, z in leaf('OUTER2X2_GF4_11'):
            t.append((mix(a, inp), mix(b, inp), mix(z, out)))
    assert len(t) == 154
    for i in range(24):
        for j in range(24):
            value = xsum(z for a, b, z in t if ((a >> i) & (b >> j) & 1))
            assert value == mm(1 << (i % 12), 1 << (j % 12)) << (12*(2*(i//12)+j//12))
    return t


def outer2(s, x, y, dst):
    s.emit_bipartite(d.flat(x), d.flat(y), sum(dst, []), outer_terms())


# --- Shared scalar denominators at the centre and the outer boundary.
# The last multiply needs the inverse only to pay signs. Recreate it in halves.
# The retained 6 + (3+3+6) norm tower leaves six clean qubits for each half.
def delta6(x):
    delta = g.quad_basis(12)['delta']
    assert 64 <= g.MOD6 < 128
    v = xsum(delta << i for i in bits(x))
    while v >= 64:
        v ^= int(g.MOD6) << (v.bit_length()-7)
    return v


def divide_words(s, key, b, words):
    u = d.df.make(s, b, False)
    for x in words:
        d.df.scale(s, b, u, x, True)
    d.df.pt.tower(s, u)
    s.books.setdefault(('scalar', key), []).append(s.hmr(u))


def finish_words(s, key, b, words):
    """Multiply in place; the original b and both updated words are retained."""
    pt = d.df.pt
    old = []
    for x in words:
        t = s.alloc(12)
        d.xorprod(s, b, x, t)
        s.swap(x, t)
        pt.tower(s, t)
        old.append(s.hmr(t))
        pt.tower(s, x)
    pt.tower(s, b)
    n = pt.subnorm(s, b)
    u, release = inv_into(s, n)
    assert s.live == 870
    debts = s.books.pop(('scalar', key))
    scaled = [(a, y, delta6(w)) for a, y, w in mulTerms[6]]
    for k in (0, 1):
        half = s.alloc(6)
        if not k:
            d.add(s, b[6:], b[:6])
        v = b[6*k:6*k+6]
        d.xorprod(s, v, u, half)
        for mask in debts:
            pt.pay(s, mask[6*k:6*k+6], half)
        for x, mask in zip(words, old, strict=True):
            lo, hi = x[:6], x[6:]
            if not k:
                payprod(s, half, lo, mask[:6])
                payprod(s, half, hi, mask[6:])
            else:
                s.pay_bipartite_hmr(half, hi, mask[:6], scaled)
                d.add(s, hi, lo)
                payprod(s, half, lo, mask[6:])
                d.add(s, hi, lo)
        signs = s.hmr(half)
        payprod(s, v, u, signs)
        s.settle(signs)
        if not k:
            d.add(s, b[6:], b[:6])
    for x, mask in zip(words, old, strict=True):
        s.settle(mask)
        pt.tower(s, x, True)
    release()
    pt.subnorm(s, b, s.hmr(n))
    pt.tower(s, b, True)
    d.no_scratch(s)


def upper(s, a, v, u, w, H, rev):
    """The ratio q recurs before use on return. Keep only the measurement IDs."""
    q = v[-1]
    if rev:
        divide_words(s, 'outer', a[-1], [q])
        d.df.pt.pay(s, s.books.pop('q_later'), q)
        d.xorprod(s, q, w[-1], u[-1])
        d.xorprod(s, q, u[-1], H)
    for x, y in zip(a[:-1], v[:-1], strict=True):
        d.xorprod(s, x, q, y)
    if not rev:
        d.xorprod(s, q, u[-1], H)
        d.xorprod(s, q, w[-1], u[-1])
        t = s.alloc(12)
        d.xorprod(s, a[-1], q, t)
        s.swap(q, t)
        s.books['q_later'] = s.hmr(t)


def centre(s, b, ys, frames, back):
    tau = [w[0] for w in ys]
    if not back:
        divide_words(s, 'centre', b[0], tau)
    sig = [s.alloc(12), s.alloc(12)]

    def collect(h):
        for k in (0, 1):
            d.add(s, h[k][1], sig[k])

    if back:
        for _, _, h in frames:
            collect(h)
    for r, q, h in (frames if back else reversed(frames)):
        def step():
            for k in (0, 1):
                d.xorprod(s, r[1], sig[k], tau[k])

        if back:
            step()
            collect(h)
        outer2(s, q, tau, [h[0][0], h[1][0], h[0][1], h[1][1]])
        if not back:
            collect(h)
            step()
    if not back:
        for _, _, h in frames:
            collect(h)
    for x in reversed(sig):
        s.release(x)
    if back:
        finish_words(s, 'centre', b[0], tau)
    d.no_scratch(s)


def outside(s, a, v, u, w, H, up, rev):
    if up:
        return upper(s, a, v, u, w, H, rev)
    # Initial simultaneous deflation by the two scalar leading ratios.
    ratios = [v[-1], H]
    if not rev:
        divide_words(s, 'outer', a[-1], ratios)
    for j in range(0, 16, 2):
        outer2(s, a[j:j+2], ratios, [v[j], u[j], v[j+1], u[j+1]])
    d.xorprod(s, a[16], ratios[0], v[16])
    d.xorprod(s, a[16], ratios[1], u[16])
    if rev:
        finish_words(s, 'outer', a[-1], ratios)


# --- Joint deflation in an evaluation chart over the 16-element subfield.
# Independently expand the two quadratic corrections of #76's five mixed products.
def gf16(a, b):
    z = xsum(a << i for i in bits(b))
    for i in (6, 5, 4):
        if z & (1 << i):
            z ^= 0x13 << (i-4)
    return z


root = next(i for i in range(2, 4096) if mm(mm(i, i), mm(i, i)) == i ^ 1)
phi = tuple(mix(i, d.powrow(root, 4)) for i in range(16))
assert len(set(phi)) == 16 and all(
    mm(phi[a], phi[b]) == phi[gf16(a, b)] for a in range(16) for b in range(16))


def reduce_mask(basis, x):
    acc = 0
    while x:
        k = x.bit_length()-1
        if k not in basis:
            break
        vec, val = basis[k]
        x ^= vec
        acc ^= val
    return x, acc


def decompose(n, width, fn):
    """Write a vector-valued pure quadratic as linear columns and rank-one terms."""
    assert not fn(0)
    linpart = [fn(1 << i) for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    diff = [linpart[i] ^ linpart[j] ^ fn((1 << i) ^ (1 << j)) for i, j in pairs]
    rows = [sum(((v >> b) & 1) << j for j, v in enumerate(diff)) for b in range(width)]
    span = {}
    for row in rows:
        rem, _ = reduce_mask(span, row)
        if rem:
            span[rem.bit_length()-1] = (rem, 0)
    chosen = []
    basis = {}
    # Use only products whose quadratic part belongs to the target subspace.
    for a in range(1, 1 << n):
        for b in range(a+1, 1 << n):
            vec = sum(((((a >> i) & (b >> j)) ^ ((a >> j) & (b >> i))) & 1) << k
                      for k, (i, j) in enumerate(pairs))
            if reduce_mask(span, vec)[0]:
                continue
            rem, prior = reduce_mask(basis, vec)
            if rem:
                basis[rem.bit_length()-1] = (rem, prior ^ (1 << len(chosen)))
                chosen.append((a, b))
        if len(chosen) == len(span):
            break
    assert len(chosen) == len(span)
    weights = [0]*len(chosen)
    for k, row in enumerate(rows):
        rem, val = reduce_mask(basis, row)
        assert not rem
        for j in bits(val):
            weights[j] ^= 1 << k
    ts = []
    for (a, b), z in zip(chosen, weights, strict=True):
        for i in bits(a & b):
            linpart[i] ^= z
        ts.append((a, b, z))
    for x in range(1 << n):
        assert fn(x) == mix(x, linpart) ^ xsum(z for a, b, z in ts
                                              if ((x & a).bit_count() & (x & b).bit_count() & 1))
    return linpart, ts


@cache
def polarized():
    witness = leaf('CROSS_GF16_5')

    def op(u, h):
        return xsum(z for a, b, c, e, z in witness
                    if (((u & a).bit_count() ^ (h & b).bit_count()) &
                        ((u & c).bit_count() ^ (h & e).bit_count()) & 1))

    for x in range(16):
        for y in range(16):
            assert op(x, y) ^ op(x, 0) ^ op(0, y) == gf16(x, y)
    gl, gt = decompose(4, 4, lambda y: op(0, y))
    ul, ut = decompose(8, 64, lambda x: sum(
        op((x & 15) ^ gf16(x >> 4, p), 0) << (4*p) for p in range(16)))
    assert len(gt) == 4 and len(ut) == 16

    # Cubic power basis over GF(16), with 5 finite points for the product.
    theta = next(i for i in range(2, 4096) if i not in phi)
    cols = [mm(a, phi[1 << j]) for a in d.powrow(theta, 3) for j in range(4)]
    to_poly = g.invert_cols(cols)
    points = phi[:5]
    mixed, gf, uf = [], [], []
    gc = [0]*12
    uc = [0]*24
    for p, lp in enumerate(lagrange(points)):
        coeff = dot(lp, d.powrow(theta, 5))
        forms = [0]*4
        for bit in range(12):
            x = g.apply_rows(to_poly, 1 << bit)
            v = (x & 15) ^ gf16((x >> 4) & 15, p) ^ gf16(x >> 8, gf16(p, p))
            for j in bits(v):
                forms[j] ^= 1 << bit
        for j in range(16):
            for bit in range(12):
                ev = lambda z: sum(((f & z).bit_count() & 1) << k for k, f in enumerate(forms))
                assert ev(mm(phi[j], 1 << bit)) == gf16(j, ev(1 << bit))
        two = forms + [f << 12 for f in forms]
        def lift(z):
            return sum(mm(coeff, phi[(z >> (4*j)) & 15]) << (12*j) for j in range(16))
        for a, b, c, e, z in witness:
            mixed.append((mix(a | (b << 4), two), mix(c | (e << 4), two), mm(coeff, phi[z])))
        for a, b, z in gt:
            gf.append((mix(a, forms), mix(b, forms), mm(coeff, phi[z])))
        for a, b, z in ut:
            uf.append((mix(a, two), mix(b, two), lift(z)))
        for mask, w in zip(forms, gl, strict=True):
            for i in bits(mask):
                gc[i] ^= mm(coeff, phi[w])
        for mask, w in zip(two, ul, strict=True):
            for i in bits(mask):
                uc[i] ^= lift(w)
    assert (len(mixed), len(gf), len(uf)) == (25, 20, 80)
    return mixed, gc, gf, uc, uf


def polar_ccx(s, src, dst, a, b, out):
    """Two independent parities on the same register, single CCX, zero ancillas."""
    if not out:
        return
    assert a and b and a != b
    if not b & ~a:
        a, b = b, a
    p = (a & -a).bit_length()-1
    r = ((b & ~a) & -(b & ~a)).bit_length()-1
    # After forming a on p, undo its effect in the second parity algebraically.
    if b & (1 << p):
        b ^= a ^ (1 << p)
    i = (out & -out).bit_length()-1
    src_p = [src[j] for j in bits(a ^ (1 << p))]
    src_r = [src[j] for j in bits(b ^ (1 << r))]
    out_fan = [dst[j] for j in bits(out ^ (1 << i))]
    for x in src_p:
        s.cx(x, src[p])
    for x in src_r:
        s.cx(x, src[r])
    for z in out_fan:
        s.cx(dst[i], z)
    s.ccx(src[p], src[r], dst[i])
    for z in out_fan:
        s.cx(dst[i], z)
    for x in src_r:
        s.cx(x, src[r])
    for x in src_p:
        s.cx(x, src[p])


@cache
def grid(n):
    return d.matrix([d.powrow(p, n) for p in phi[:n]])


def divided(n, j, delta):
    p = phi[j]
    return np.array([mm(v, inv(mm(p, p) ^ p ^ delta)) for v in d.powrow(p, n)], np.int32)


@cache
def plane(n, delta):
    assert 2 <= n <= 18
    return d.matrix(list(A.quad_mod_coeffs(n-1, delta)) +
                    [divided(n, j, delta) for j in range(n-2)])


@cache
def extrap(n, delta):
    coord = d.plan(plane(n, delta))[1]
    return tuple(dot(divided(n, n-2, delta), x) for x in coord.T)


def deflate(s, heads, dsts, c, delta, back):
    """k=1 or 3 independent payloads divided at the same quadratic."""
    k = len(heads)
    m = len(c)-1
    assert k == len(dsts) and all(len(w) == m for w in dsts)
    use = k == 3 and 95*m+240 < 126*m
    t0 = s.t_count()
    if back:
        for w in dsts:
            lin(s, w, grid(m))
    if use:
        mixed, gc, gf, uc, uf = polarized()
        mask = (1 << (12*m))-1
        for head, dst in zip(heads, dsts):
            w = sum(dst, [])
            x = d.flat(head)
            s.xor_linear_cols(x, w, [v & mask for v in uc])
            for a, b, z in uf:
                polar_ccx(s, x, w, a, b, z & mask)
    for j in range(m):
        v, restore = (c[j+2], None) if j+1 < m else hold(s, c, extrap(len(c), delta))
        if use:
            fan = [x for w in dsts for x in w[j]]
            repeat = (1 << 24) | (1 << 12) | 1
            s.xor_linear_cols(v, fan, [x*repeat for x in gc])
            for a, b, z in gf:
                polar_ccx(s, v, fan, a, b, z*repeat)
        for h, w in zip(heads, dsts, strict=True):
            axpy(s, h[1], h[0], phi[j])
            if use:
                for a, b, out in mixed:
                    polar_ccx(s, h[0]+v, w[j], a, b, out)
            else:
                d.xorprod(s, h[0], v, w[j])
            axpy(s, h[1], h[0], phi[j])
        if restore:
            restore()
    if not back:
        for w in dsts:
            lin(s, w, grid(m), True)
    assert s.t_count()-t0 == (95*m+240 if use else 42*k*m)


# Adaptation of the public, Apache-2.0 R28 chair/direct17.py recursion.
# Keep both visits to B,C and their complete phase ledger. No module is patched.
def recurse(s, a, b, ys, rev, frames=()):
    i = len(frames)
    n = len(b)
    assert n == 17-2*i and len(a) == n+1 and all(len(y) == n for y in ys)
    if n == 1:
        d.stamp(s, 'centre', centre, b, ys, frames, rev)
        return
    delta = D[i]
    r, c = a[:2], a[2:]
    q, e = b[:2], b[2:]
    heads = [y[:2] for y in ys]
    low = [y[2:] for y in ys]

    def chart(w, undo=False):
        lin(s, w, plane(len(w), delta), undo)

    def visit(key, pivot, name, x, op, headop=None, end=False):
        work = [(name, x, op)]
        if headop:
            work.extend((f'h{j}', h, headop) for j, h in enumerate(heads))
        d.stamp(s, 'pivot_'+key, d.visit, pivot, work, delta, (key, i), end)

    def inner(back):
        if back != rev:
            if back:
                d.stamp(s, 'sweep', deflate, [q], [e], c, delta, True)
            d.stamp(s, 'cross', cross, c, q, ys, i, rev)
            if not back:
                d.stamp(s, 'sweep', deflate, [q], [e], c, delta, False)
        else:
            d.stamp(s, 'three', deflate, heads + [q], low + [e], c, delta, back)

    chart(a)
    chart(b)
    if not rev:
        for y in ys:
            chart(y)
    visit('B', q, 'r', r, '/', '*' if rev else None)
    d.stamp(s, 'sweep', deflate, [r], [c], b, delta, False)
    chart(c)
    visit('C', c[:2], 'q', q, '/', None if rev else '/')
    inner(False)
    chart(c, True)
    recurse(s, c, e, low, rev, frames+((r, q, heads),))
    chart(c)
    inner(True)
    visit('C', c[:2], 'q', q, '*' if rev else '*later', '*' if rev else None, rev)
    chart(c, True)
    d.stamp(s, 'sweep', deflate, [r], [c], b, delta, True)
    visit('B', q, 'r', r, '*' if rev else '*later', None if rev else '/', rev)
    if rev:
        for y in ys:
            chart(y, True)
    chart(a, True)
    chart(b, True)


# Reuse the exact input/output wire layout, final cells and basis operations from R28.
# A private namespace is used only for the two local replacements above.
convert_gates = FunctionType(d.convert_gates.__code__,
                             dict(vars(d), recurse=recurse, outside=outside),
                             'convert_gates', d.convert_gates.__defaults__)


def exercise(src, want, op):
    n = len(src)
    s = g.ExactGateSim(d.pack(src.T), n, 24, 852)
    before = s.v.copy()
    w = [list(range(12*i, 12*(i+1))) for i in range(71)]
    f = op(s, w, False)
    d.compare(s, w, want)
    d.no_scratch(s)
    t = s.t_count()
    mids, ops, pending = s.next_mid, s.ops.copy(), len(s.hmr_targets)
    phase = d.ag.phase_probe(s, 852)
    probe_ops = s.ops.copy()
    b = op(s, w, True)
    d.no_scratch(s)
    assert s.v == before and s.phase == phase and 0 < phase.bit_count() < n
    s.check_clean()
    assert s.hmr_checked_lanes == s.next_mid*n and s.peak == 876 and not s.books
    rec = d.ag.measurement(s, before, phase, ops, mids, n, t, s.t_count()-t, probe_ops)
    rec.update(forward=f, backward=b, pending_at_probe=pending, total_T=s.t_count(),
               phase_ones=phase.bit_count(), input_sha=d.sha(src), output_sha=d.sha(want))
    return rec


def source():
    meta = json.loads((R25/'receipts'/'inverted.json').read_text('utf-8-sig'))['VERIFIED']
    f = R25/'tmp'/'boundary.bin'
    assert digest(f) == meta['file_digest']
    mr = meta['cohorts']['weighted']
    assert mr['offset'] == 1332 and mr['rows'] == 102400
    data = np.memmap(f, mode='r', dtype='<u2', shape=(meta['rows'], 106))
    rows = data[mr['offset']:, :71]
    assert len(rows) == mr['rows']
    h = hashlib.sha256()
    out = np.empty(rows.shape, np.uint16)
    for start in range(0, len(rows), 2048):
        batch = rows[start:start+2048]
        h.update(np.ascontiguousarray(batch).tobytes())
        Dp, Pp, _, _ = A.apply_padding_words(batch[:, :36].T.astype(np.int32),
                                             batch[:, 36:].T.astype(np.int32), A.build_padding_family())
        out[start:start+len(batch)] = np.vstack((Dp, Pp)).T
    assert h.hexdigest() == mr['hashes']['DP'] == 'a21c8e5c04e74985a4a8d5867d467f6b8998ad776cb350b2c32ad4dd77a4c0d4'
    return out, mr


def prices():
    rows = []
    for i in range(7):
        m = 7-i
        t = projection(i)
        rows.append(dict(depth=i, tail=m, per_payload_literal_T=99*m, per_payload_pencil_T=42*len(t),
                         method='pencil' if 42*len(t) < 99*m else 'literal',
                         basis_tests=(2*m+2)*(2*m), final_product_T=99))
    return rows


def report(joins, mr, base, got):
    cross_cost = sum(2*(min(z['per_payload_literal_T'], z['per_payload_pencil_T']) +
                        z['final_product_T']) for z in joins)
    assert cross_cost == 6600
    savings = {}
    for key in ('forward', 'backward'):
        x, y = base[key], got[key]
        assert x['cross'] == 6930 and y['cross'] == cross_cost
        assert all(x[p] == y[p] for p in ('pivot_B', 'pivot_C', 'cells'))
        savings[key] = dict(cross=x['cross']-y['cross'], centre=x['centre']-y['centre'],
                             deflation=x['payload']+x['sweep']-y['three']-y['sweep'],
                             outer=x['outer']-y['outer'])
        assert list(savings[key].values()) == [330, 148, 528, 250 if key=='forward' else 184]
        assert sum(x.values())-sum(y.values()) == sum(savings[key].values())
    assert got['total_T'] == 92402 and got['peak_Q'] == 876
    assert (got['forward_T'], got['return_T']) == (43240, 49162)
    assert got['pending_at_probe'] == base['pending_at_probe']+36 == 2052
    assert got['sign_lane_pairs'] == (got['HMR_forward'] + got['HMR_return'])*mr['rows']
    assert got['rows'] == mr['rows']
    verified = dict(
        scope='Isolated S3 from padded reverse D,P through K, boundary phase probe and inverse.',
        sources={'chair/direct17.py': digest(CHAIR/'direct17.py'),
                 'R24/neon_compat/check.py': digest(LAB/'free_width_arch_24'/'neon_compat'/'check.py'),
                 'source76/polarized_gf16_kernels.py': digest(LEAVES),
                 'R25/tmp/boundary.bin': digest(R25/'tmp'/'boundary.bin')},
        weighted_rows=mr['rows'], weighted_DP_sha256=mr['hashes']['DP'], offset=mr['offset'],
        singular_rows_observed=0, input_words=71, live_boundary_Q=852, clean_scratch_Q=24,
        baseline_sample=base, optimized_weighted=got, cross_plans=joins,
        per_stage_saving_T=savings, isolated_saving_T=base['total_T']-got['total_T'],
        cross_saving_T=660, isolated_excluding_outer_saving_T=2012,
        proof_checks=dict(outer_bit_basis=576, label_pairs_GF16=256,
                          corrected_u_cases_per_point=256, points=16,
                          projection_coefficient_basis=sum(r['basis_tests'] for r in joins)),
        triple_lengths=[15, 13, 11, 9], cross_changed_depths=[0, 1, 2, 3, 4],
        HMR_cross_per_direction=7*2*24,
        prior_inverse_signs_at_probe=24, prior_ratio_signs_at_probe=12,
        split_scalar_saving_T=dict(centre=72, outer=210),
        scalar_outer_product_saving_T=dict(centre=224, outer=224),
        cross_HMR_payment='Direct quadratic CRT sum on unchanged lower slots and restored C.')
    proj = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                official_run=False, upload=False,
                missing=['Preparation of the input including padding', 'Chien and phase integration',
                         'Exceptional pivots outside this set', 'Full circuit and official qualification'])
    handoff = dict(schema='free_width_arch_28/max_cross/1', build=False, net_saving=None,
                   weighted_rows=mr['rows'], peak_Q=got['peak_Q'], forward_T=got['forward_T'],
                   return_T=got['return_T'], isolated_T=got['total_T'], isolated_saving_T=2446,
                   cross_T_per_direction=cross_cost, cross_saving_T_roundtrip=660,
                   without_outer_saving_T_roundtrip=2012,
                   stage_deltas_T=savings,
                   sign_lane_pairs=got['sign_lane_pairs'], pending_at_probe=got['pending_at_probe'],
                   entry='check.py:convert_gates(s, regs, rev=False)',
                   integration='Same 71-word boundary. Keep GF16 chart, recursion and the outer scale schedule together.',
                   scope=verified['scope'], output_sha256=got['output_sha'], missing=proj['missing'])
    for filename, doc in [('receipt.json', dict(VERIFIED=verified, PROJECTED=proj)), ('handoff.json', handoff)]:
        path = HERE/filename
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8')) == json.loads(json.dumps(doc))
        print(filename, digest(path), flush=True)


def main():
    joins = prices()
    outer_terms()
    polarized()
    print('Basis tests passed.', flush=True)
    src, mr = source()
    sample = np.arange(0, len(src), 997)
    ref, bad, _ = d.convert(src[sample])
    assert not bad
    base = exercise(src[sample], ref, d.convert_gates)
    assert (base['forward_T'], base['return_T']) == (44496, 50352)
    print('Baseline', base['forward'], base['backward'], flush=True)
    got = exercise(src[sample], ref, convert_gates)
    print('New', got['forward'], got['backward'], flush=True)
    assert got['total_T'] == 94848-2446, got
    print('Checking weighted inputs', len(src), flush=True)
    want, bad, reasons = d.convert(src)
    assert not bad and reasons == {'ok': len(src)}, (bad[:4], reasons)
    print('Word oracle completed', d.sha(want), flush=True)
    full = exercise(src, want, convert_gates)
    for k in ('forward', 'backward', 'pending_at_probe', 'HMR_forward', 'HMR_return'):
        assert got[k] == full[k]
    report(joins, mr, base, full)
    print('Verified', len(src), full['total_T'], full['sign_lane_pairs'], flush=True)


if __name__ == '__main__':
    main()
