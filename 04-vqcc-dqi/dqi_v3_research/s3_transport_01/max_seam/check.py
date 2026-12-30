# SPDX-License-Identifier: Apache-2.0
"""Word experiments for the last S2 products and the #76 quadratic S3 front.
Original local work. No archived main, builder, lowering or verifier is run.
The Apache-2.0 #76 word port supplies S1, the terminal, S2, field arithmetic.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import os
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE and HERE.name == "max_seam"
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert all(os.environ[k] == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
LAB = HERE.parents[1]
SRC = LAB/"source76"
RUNS = SRC/"stack/fixed_input/runs"
PORT = LAB/"free_width_arch_30/neon_bridge/check.py"
TAPE = LAB/"free_width_arch_06/tmp/tape.npy"
REF = LAB.parent/"dqi_astra76_grandfusion_q889/RESULTS.json"
OTHER = LAB/"s3_scalar_02/max_pencil/receipt.json"
SLOTS = LAB/"direct76_night_01/s2_batch/receipt.json"
AUDIT = LAB/"audit/intake.json"
LEVELS = LAB/"audit/levels.csv"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def eq(a, b):
    assert np.shape(a) == np.shape(b), (np.shape(a), np.shape(b))
    if not np.array_equal(a, b):
        raise AssertionError((np.shape(a), np.shape(b), np.argwhere(a != b)[:2]))


def nz(a):
    return int(np.count_nonzero(a))


assert sha(PORT) == "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
spec = importlib.util.spec_from_file_location("dqi76_word_port", PORT)
word = importlib.util.module_from_spec(spec)
spec.loader.exec_module(word)
mul, sm, inv, sq, rt = word.mul, word.smul, word.INV, word.SQ, word.SQRT
Z = np.int32
ARCH = read(REF)
D = tuple(ARCH["converter_places"])
assert D == (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)
TBL = word.build_76_tables()
KAP = tuple(TBL["kap"][i] for i in TBL["slot_node"])
assert set(D).isdisjoint(KAP) and all(word.gf_trace12(x) for x in set(D+KAP))
K = 4
J = 2


def stack(*xs):
    return np.stack(xs)


def red(a, d):
    return word.poly_mod_quad_vec(a, d)


def divexact(a, d):
    r = a.copy()
    for i in range(len(r)-1, 1, -1):
        r[i-2] ^= mul(d, r[i])
        r[i-1] ^= r[i]
    assert not r[:2].any()
    return r[2:]


def scale2(a, d):
    out = np.zeros((len(a)+2,) + a.shape[1:], Z)
    out[2:] = a
    out[1:-1] ^= a
    out[:-2] ^= mul(d, a)
    return out


def lp(p, a):
    out = np.zeros((len(a)+1,) + np.broadcast_shapes(p.shape[1:], a.shape[1:]), Z)
    out[:-1] ^= mul(p[0], a)
    out[1:] ^= mul(p[1], a)
    return out


def km(a, b, d):
    u = mul(a[0], b[0])
    return stack(u ^ mul(d, mul(a[1], b[1])), u ^ mul(a[0] ^ a[1], b[0] ^ b[1]))


def ki(a, d):
    x, y = a
    return mul(stack(x ^ y, y), inv[sq[x] ^ mul(x, y) ^ mul(d, sq[y])])


def ratio(a, b, d):
    return km(a, ki(b, d), d)


def miss(a):
    return ~np.any(a, axis=0)


def merge(e, o):
    a = np.empty((len(e)+len(o),) + e.shape[1:], Z)
    a[::2], a[1::2] = e, o
    return a


def prefix_residue():
    # Remainder of floor(U*S) at the product of the first K S2 factors.
    f = [1]
    for d in KAP[:K]:
        f = word.poly_mul_scalar(f, [d, 1, 1])
    U = TBL["U"]
    W = np.zeros((68, 70), Z)
    for i in range(68):
        W[i, :68-i] = U[i+1:]
    for i in range(67, len(f)-2, -1):
        W[i-2*K:i+1] ^= mul(np.array(f, Z)[:, None], W[i])
    return W[:2*K]


FIRST = prefix_residue()


def first_heads(s):
    # Independent S1 probe. At the first of a double place cancel the common
    # f exactly. At its last occurrence leave the factor in the denominator,
    # including inv0(0) on the second digit. It is a unit at every later place.
    y = word.lin_vec(FIRST, s)
    g = np.zeros_like(y)
    g[0] = 1
    out = []
    for i, d in enumerate(KAP[:K]):
        den = red(y, d)
        if i == 0 or i % 2:
            assert not miss(den).any()
        p = ratio(red(g, d), den, d)
        out.append(p)
        if i+1 == K:
            break
        top = lp(p, y)
        top[:len(g)] ^= g
        if d == KAP[i+1]:
            y, g = divexact(top, d), y
        else:
            y, g = top, scale2(y, d)
    return out


def peel(L, D0, expected=None, stats=None):
    rows = [L, D0]
    heads = []
    for i, d in enumerate(KAP[:K]):
        a, b = rows[-2:]
        aa, bb = red(a, d), red(b, d)
        direct = ratio(aa, bb, d)
        if stats is not None:
            stats[f"pivot_zero_{i}"] += nz(miss(bb))
            stats[f"pivot_both_zero_{i}"] += nz(miss(bb) & miss(aa))
            stats[f"head_zero_{i}"] += nz(miss(direct))
        p = direct if expected is None else expected[i]
        heads.append(p)
        rows.append(divexact(a ^ lp(p, b), d))
        eq(a, scale2(rows[-1], d) ^ lp(p, b))
    return rows, heads


def xor(*args):
    a = max(args, key=len)
    c = np.zeros((len(a),) + np.broadcast_shapes(*(z.shape[1:] for z in args)), Z)
    for z in args:
        c[:len(z)] ^= z
    return c


def poly(a, b):
    # Ascending powers. No trimming of zero leading coefficients.
    c = np.zeros((len(a)+len(b)-1,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]), Z)
    for i, t in enumerate(b):
        c[i:i+len(a)] ^= mul(a, t)
    return c


def public_mod(a, f):
    b = a.copy()
    n = len(f)-1
    assert int(f[-1]) == 1
    for i in range(len(b)-1, n-1, -1):
        b[i-n:i] ^= mul(f[:-1, None], b[i])
    return b[:n]


def upx(a):
    t = np.zeros((2*len(a)-1,) + a.shape[1:], Z)
    t[::2] = a
    return t


def eval_at(p, x):
    y = p[-1]
    for c in p[-2::-1]:
        y = mul(x, y) ^ c
    return y


def prod(nums):
    a = 1
    for x in nums:
        a = sm(a, x)
    return a


P = [np.ones((1, 1), Z) for i in range(9)]
for i in reversed(range(8)):
    P[i] = scale2(P[i+1], D[i])
BETA = {(i, j): word.sinv(prod(D[j] ^ D[l] for l in range(i, 8) if l != j))
        for i in range(8) for j in range(i, 8)}
CROSS = {(i, j): sm(BETA[i+1, j], word.sinv(D[i] ^ D[j]))
         for i in range(7) for j in range(i+1, 8)}
F = tuple(int(rt[d]) for d in KAP)
G, M2 = [np.array([1], Z)], [np.array([1], Z)]
for c in F[:K]:
    G.append(scale2(G[-1], c))
for d in D[:J]:
    M2.append(poly(M2[-1], np.array([sq[d], 0, 0, 0, 1, 0, 0, 0, 1], Z)))


def down(a, b, y, d, mark):
    # The true two quotient services. h is the head divided by C, not by B.
    rb = red(b, d)
    mark("B", miss(rb))
    r = ratio(red(a, d), rb, d)
    c = divexact(xor(a, lp(r, b)), d)
    rc = red(c, d)
    mark("C", miss(rc))
    q = ratio(rb, rc, d)
    h = ratio(red(y, d), rc[:, None], d)
    e = divexact(xor(b, lp(q, c)), d)
    w = divexact(xor(y, lp(h, c[:, None])), d)
    return c, e, w, (r, q, h)


def require_unit(name, test):
    assert not test.any(), name


def border(L, raw):
    a = L[1::2]
    s = a[-1]
    require_unit("A17", s == 0)
    gamma = mul(L[-2], inv[s])
    H = mul(raw[-1], inv[s])
    b = L[:-2:2] ^ mul(gamma, a[:-1])
    y = np.stack((raw[:-1:2] ^ mul(H, a[:-1]), raw[1::2]), axis=1)
    return a, b, y, gamma, H


def regular_front(L, raw, stats):
    a, b, y, gamma, H = border(L, raw)
    fronts = [(a, b, y)]
    frames = []
    dropped = np.zeros_like(H, bool)
    for i, d in enumerate(D):
        a, b, y, frame = down(a, b, y, d, require_unit)
        frames.append(frame)
        fronts.append((a, b, y))
        stats[f"zero_lc_C{i}"] += nz(a[-1] == 0)
        stats[f"zero_lc_E{i}"] += nz(b[-1] == 0)
        stats[f"zero_r{i}"] += nz(miss(frame[0]))
        dropped |= (a[-1] == 0) | (b[-1] == 0)
    require_unit("leaf", b[0] == 0)
    stats["zero_lc_any_admitted"] += nz(dropped)
    return fronts, frames, gamma, H


def forward_heads(a, b, heads, j):
    # Only the top two coefficients and residues modulo prod m_i(z^2)^2.
    # No assumption of exact degree at an internal step.
    g = M2[j]
    h, k = a[-2:], b[-2:]
    u, v = public_mod(a, g), public_mod(b, g)
    for i in reversed(range(len(heads))):
        p = heads[i]
        h, k = stack(k[0] ^ k[1] ^ mul(p[1], h[0]) ^ mul(p[0], h[1]),
                     k[1] ^ mul(p[1], h[1])), h
        u, v = public_mod(xor(lp(p, u), scale2(v, F[i])), g), u
    require_unit("A17", h[1] == 0)
    gamma, H = mul(h[0], inv[h[1]]), mul(k[1], inv[h[1]])
    x = u[1::2]
    y = u[::2] ^ mul(gamma, x)
    w = np.stack((v[::2] ^ mul(H, x), v[1::2]), axis=1)
    out = []
    for d in D[:j]:
        x, y, w, frame = down(x, y, w, d, require_unit)
        out.append(frame)
    return gamma, H, out


def reverse_heads(front, frames, gamma, H, k):
    # Work in F[z]/G_k ONLY. The repeated synthesis place is not square-free.
    g = G[k]
    rem = lambda a: public_mod(a, g)
    A, B, Y = front
    a = rem(upx(A))
    b = rem(upx(B))
    y = rem(merge(Y[:, 0], Y[:, 1]))
    for i in reversed(range(len(frames))):
        r, q, h = frames[i]
        def m(v):
            return xor(mul(v, D[i]), np.pad(v, ((2, 0), (0, 0))),
                       np.pad(v, ((4, 0), (0, 0))))
        b = rem(xor(m(b), poly(upx(q), a)))
        y = rem(xor(m(y), poly(merge(h[:, 0], h[:, 1]), a)))
        a = rem(xor(m(a), poly(upx(r), b)))
    L = rem(xor(b, lp(stack(gamma, np.ones_like(gamma)), a)))
    raw = xor(y, mul(H, a))
    out = []
    for i in range(k):
        p = ratio(red(L, F[i]), red(raw, F[i]), F[i])
        out.append(p)
        L, raw = raw, divexact(xor(L, lp(p, raw)), F[i])
    return out


def jet(a, b, x):
    # Ordinary product reduced by z^2=x. This is not a field extension.
    return (mul(a[0], b[0]) ^ mul(x, mul(a[1], b[1])),
            mul(a[0], b[1]) ^ mul(a[1], b[0]))


def shift_r(a, x):
    return mul(x, a[1]), a[0]


def jsum(a, b):
    return a[0] ^ b[0], a[1] ^ b[1]


def jscale(c, a):
    return mul(c, a[0]), mul(c, a[1])


def local_map(x, inp, heads, gamma, H, frames, backwards):
    # Factor evaluation of the same four by four operator in either direction.
    # Broadcasting permits columns of the identity instead of a data vector.
    if not backwards:
        u, v = inp[:2], inp[2:]
        for i in reversed(range(len(heads))):
            a = jsum(jscale(x ^ F[i], v), shift_r(v, x))
            u, v = jsum(a, jet(heads[i], u, x)), u
        A = u[1]
        B, U, W = u[0] ^ mul(gamma, A), v[0] ^ mul(H, A), v[1]
        for i, (r, q, h) in enumerate(frames):
            mi = inv[sq[x] ^ x ^ D[i]]
            A = mul(mi, A ^ mul(eval_at(r, x), B))
            B = mul(mi, B ^ mul(eval_at(q, x), A))
            U = mul(mi, U ^ mul(eval_at(h[:, 0], x), A))
            W = mul(mi, W ^ mul(eval_at(h[:, 1], x), A))
        return stack(*np.broadcast_arrays(A, B, U, W))
    A, B, U, W = inp
    for i in reversed(range(len(frames))):
        r, q, h = frames[i]
        m = sq[x] ^ x ^ D[i]
        B = mul(m, B) ^ mul(eval_at(q, x), A)
        U = mul(m, U) ^ mul(eval_at(h[:, 0], x), A)
        W = mul(m, W) ^ mul(eval_at(h[:, 1], x), A)
        A = mul(m, A) ^ mul(eval_at(r, x), B)
    u, v = (B ^ mul(gamma, A), A), (U ^ mul(H, A), W)
    for i, p in enumerate(heads):
        a = jsum(u, jet(p, v, x))
        den = sq[x] ^ x ^ KAP[i]
        u, v = v, jscale(inv[den], jsum(jscale(x ^ F[i], a), shift_r(a, x)))
    return stack(*np.broadcast_arrays(*u, *v))


def values(cols, x):
    return stack(*(eval_at(c, x) for c in cols))


def precols(rows, k):
    return [t[o::2] for t in rows[k:k+2] for o in (0, 1)]


def postcols(front):
    a, b, y = front
    return [a, b, y[:, 0], y[:, 1]]


def eq_frames(frames, expected):
    assert len(frames) == len(expected)
    for fr, ex in zip(frames, expected):
        for a, b in zip(fr, ex):
            eq(a, b)


def scan_and_back(L, raw, fronts, frames, gamma, H, stats):
    """Independent Bezout descent result. Then recover via the actual packed
    cells, held cross sums, centre and ascending low rows from #76.
    """
    leaf = fronts[-1]
    T = mul(leaf[2], inv[leaf[1][0]])
    S = T[:0]
    for i in reversed(range(8)):
        r, q, h = frames[i]
        S = xor(scale2(S, D[i]), lp(q[:, None], T), lp(h, P[i+1][:, None]))
        T = xor(scale2(T, D[i]), lp(r[:, None], S))
    even = xor(mul(P[0], H), S[:, 0], mul(gamma, T[:, 0]),
               np.pad(T[:, 1], ((1, 0), (0, 0))))
    odd = xor(S[:, 1], mul(gamma, T[:, 1]), T[:, 0])
    Zk = merge(even, odd)
    # Stronger coefficient identity in z, whose square gives D' K = P^2 N (mod D).
    A, B, _ = fronts[0]
    eq(xor(poly(upx(A), Zk), poly(L, merge(T[:, 0], T[:, 1]))),
       np.pad(poly(upx(P[0]), raw), ((0, 2), (0, 0))))
    # K, locator and the external spectators are the only surviving data at
    # the scan. Use the locator-only A_i,B_i,r_i,q_i, never forward h_i.
    K_out = sq[Zk]
    even, odd = rt[K_out[::2]], rt[K_out[1::2]]
    ve = L[::2]
    gamma_back = mul(ve[-1], inv[A[-1]])
    eq(gamma_back, gamma)
    eta, z, t = [], [], np.zeros_like(gamma)
    for i, d in enumerate(D):
        a, b = red(A, d), red(ve, d)
        theta = stack(np.full_like(gamma, rt[d]), np.ones_like(gamma))
        pivot = b ^ km(theta, a, d)
        require_unit("Hermite", miss(pivot))
        # Inverse of the triangular jet, at the root before multiplication
        # by B0 in restore_divide_fused0, and at the seven ordinary cells.
        e, o = red(even, d), red(odd, d)
        x = ratio(e ^ km(theta, o, d), pivot, d)
        w = ratio(o ^ km(a, x, d), pivot, d)
        u = x ^ km(theta, w, d)
        eq(km(b, u, d) ^ km(stack(np.zeros_like(gamma), np.ones_like(gamma)),
                             km(a, w, d), d), e)
        eq(km(a, u, d) ^ km(b, w, d), o)
        t ^= mul(BETA[0, i], km(a, w, d)[1])
        et = np.stack((u, w), axis=1)
        eta.append(et)
        bz = km(red(fronts[i][1], d)[:, None], et, d)
        z.append(mul(BETA[i, i], bz))
        if i == 0:
            # The two forward HMR inputs of fused0 from the restored cell.
            for val in (w, x):
                eq(km(a, val, d), km(frames[0][0], km(red(B, d), val, d), d))
    tau = stack(odd[-1] ^ mul(gamma_back, even[-1]), even[-1])
    recovered_H = even[-2] ^ mul(P[0][-2], tau[1]) ^ mul(gamma_back, tau[0]) ^ t
    eq(recovered_H, H)
    high = []
    for i, d in enumerate(D):
        v = np.zeros_like(z[i])
        for j in range(i+1, 8):
            c = red(fronts[i+1][0], D[j])
            v ^= mul(CROSS[i, j], km(c[:, None], eta[j], D[j]))
        q = frames[i][1]
        high.append(z[i] ^ km(q[:, None], v, d))
    sigma = np.bitwise_xor.reduce([h[1] for h in high], axis=0)
    back = []
    for i, (r, q, expected) in enumerate(frames):
        tau ^= mul(r[1], sigma)
        sigma ^= high[i][1]
        h = high[i] ^ mul(q[:, None], tau)
        eq(h, expected)
        back.append((r, q, h))
    assert not sigma.any()
    a, b, y = leaf[0], leaf[1], mul(leaf[1][0], tau)[None]
    returned = [None] * 9
    for i in reversed(range(8)):
        returned[i+1] = a, b, y
        r, q, h = back[i]
        y = scale2(y, D[i]) ^ lp(h, a[:, None])
        b = scale2(b, D[i]) ^ lp(q, a)
        a = scale2(a, D[i]) ^ lp(r, b)
        eq_frames([(a, b, y)], [fronts[i]])
    eq(merge(xor(b, mul(gamma_back, a)), a), L)
    eq(merge(xor(y[:, 0], mul(recovered_H, a)), y[:, 1]), raw)
    stats["Bezout_and_inverse_scan_pass"] += len(gamma)
    return K_out, returned, back, gamma_back, recovered_H


def batched_rank(a):
    # Independent Gaussian elimination for every rational point in a slice.
    a = a.copy()
    X = np.arange(len(a))
    rank = np.zeros(len(a), Z)
    assert a.shape[1] > a.shape[2]
    for j in range(a.shape[-1]):
        row = np.argmax(a[:, :, j] != 0, axis=1)
        pivot = a[X, row]
        more = pivot[:, j] != 0
        pivot = mul(pivot, inv[pivot[:, j], None])
        a ^= mul(pivot[:, None, :], a[:, :, j, None])
        rank += more
    return rank


def ranks(heads, g, H, frames, xmax=4096):
    out = {}
    eye = np.eye(4, dtype=Z)[:, :, None, None]
    for k in range(1, K+1):
        for j in range(1, J+1):
            ranks0 = [Counter(), Counter()]
            for off in range(0, xmax, 128):
                x = np.arange(off, min(off+128, xmax), dtype=Z)[:, None]
                for back in (False, True):
                    M = local_map(x, eye, heads[:k], g, H, frames[:j], back)
                    a = M.transpose(2, 3, 0, 1).reshape(len(x), len(g), 16)
                    rk = batched_rank(a[:, 1:] ^ a[:, :1])
                    ranks0[back].update(map(int, rk))
                    if not back:
                        eq(local_map(x, M, heads[:k], g, H, frames[:j], True),
                           np.broadcast_to(eye, M.shape))
            out[f"{k}_{j}"] = [dict(t) for t in ranks0]
    return out


def solve(a, b):
    n = len(a)
    M = np.hstack((a, b)).copy()
    for i in range(n):
        pos = np.flatnonzero(M[i:, i])
        assert len(pos)
        j = i + int(pos[0])
        M[[i, j]] = M[[j, i]]
        M[i] = mul(M[i], inv[M[i, i]])
        mult = M[:, i].copy()
        mult[i] = 0
        M ^= mul(mult[:, None], M[i])
    eq(M[:, :n], np.eye(n, dtype=Z))
    return M[:, n:]


def sum4(a):
    return np.bitwise_xor.reduce(a, axis=-1)


def peel_z(L, raw, k):
    v = [L, raw]
    heads = []
    for d in F[:k]:
        a, b = v[-2:]
        den = red(b, d)
        require_unit("synthesis", miss(den))
        p = ratio(red(a, d), den, d)
        v.append(divexact(a ^ lp(p, b), d))
        heads.append(p)
    return v, heads


def front_words(fronts, frames, g, h):
    # At the fixed locator, every packed S3 payload is binary linear.
    return np.vstack([np.reshape(a, (-1, a.shape[-1])) for a in
                      [g, h, *(f[2] for f in frames), *(f[2] for f in fronts)]])


def pivot_witness(L, raw):
    """One local regular seed. All perturbations below are polynomial-port
    tests, not claims about samples produced by an error source.
    """
    u = np.array([1, 2, 4, 7], Z)
    assert sum4(u) == 0 and sum4(inv[u]) != 0
    rows, p = peel_z(L, raw, K)
    fronts, frames, g, H = regular_front(L, raw, Counter())
    ret, fwd = [], []
    for i, d in enumerate(F[:K]):
        # [a b] is top row of the previous synthesis product mod F_i.
        a = np.array([[1], [0]], Z)
        b = np.zeros_like(a)
        for t in range(i):
            a, b = km(p[t], a, d) ^ b, mul(F[t] ^ d, a)
        den = red(rows[i+1], d)
        eq(red(L, d), km(a, red(rows[i], d), d) ^ km(b, den, d))
        require_unit("continuant", miss(a) | miss(red(L, d)))
        xi = mul(u ^ 1, ratio(den, a, d))
        raw2 = xor(raw, lp(xi, G[i][:, None]))
        LL = np.repeat(L, len(u), axis=1)
        v, pp = peel_z(LL, raw2, i+1)
        eq(red(v[i+1], d), mul(u, den))
        for j in range(i):
            eq(pp[j], np.repeat(p[j], len(u), axis=1))
        fr, h, gg, HH = regular_front(LL, raw2, Counter())
        z = scan_and_back(LL, raw2, fr, h, gg, HH, Counter())[0]
        assert not sum4(raw2).any() and not sum4(z).any()
        assert not sum4(front_words(fr, h, gg, HH)).any()
        assert sum4(pp[-1]).any()
        ret.append(dict(slot=i, pivot_scale=u.tolist(), xor_K=0, xor_input=0,
                        xor_p=sum4(pp[-1]).tolist(), p=pp[-1].T.tolist()))
    for i, d in enumerate(D[:J]):
        # Perturb L by G_K * prod_{j<i} m_j(z^2)^2 * W, deg W < 8.
        # This fixes *all* four S2 digits and every prior S3 frame.
        base = poly(G[K], M2[i])
        basis = poly(base[:, None], np.eye(8, dtype=Z))
        assert len(basis) <= 34
        if len(basis) % 2:
            basis = np.pad(basis, ((0, 1), (0, 0)))
        a = basis[1::2]
        b = basis[::2] ^ mul(g, a)
        for t in range(i):
            a = divexact(xor(a, lp(frames[t][0], b)), D[t])
            b = divexact(xor(b, lp(frames[t][1], a)), D[t])
        m2 = scale2(np.array([d, 1, 1], Z), d)
        M = np.vstack((public_mod(a, m2), public_mod(b, m2)))
        assert M.shape == (8, 8)
        for j, name in enumerate(("r", "q")):
            goal = np.zeros((8, 4), Z)
            if name == "r":
                goal[4:6] = mul(red(fronts[i][1], d), u ^ 1)
            else:
                goal[:4] = scale2(mul(red(fronts[i+1][0], d), u ^ 1), d)
            w = solve(M, goal)
            LL = xor(L, poly(base[:, None], w))
            raw2 = np.repeat(raw, len(u), axis=1)
            v, pp = peel_z(LL, raw2, K)
            for hp, h0 in zip(pp, p):
                eq(hp, np.repeat(h0, len(u), axis=1))
            for z in v:
                assert not sum4(z).any()
            fr, f, gg, hh = regular_front(LL, raw2, Counter())
            scan_and_back(LL, raw2, fr, f, gg, hh, Counter())
            for t in range(i):
                for val, old in zip(f[t], frames[t]):
                    eq(val, np.repeat(old, len(u), axis=-1))
            if j:
                eq(f[i][0], np.repeat(frames[i][0], len(u), axis=1))
            eq(f[i][j], mul(frames[i][j], inv[u]))
            assert sum4(f[i][j]).any()
            fwd.append(dict(frame=i, head=name, xor_head=sum4(f[i][j]).tolist(),
                            xor_prestate=0, jet_map_rank=8, all_synthesis_heads_fixed=K,
                            head_values=f[i][j].T.tolist()))
    return dict(variable="z, square-root coefficients", scales=u.tolist(),
                seed_L=L[:, 0].tolist(), seed_numerator=raw[:, 0].tolist(),
                return_witnesses=ret, forward_witnesses=fwd,
                scope="Local regular port lifts, not extra challenge inputs")


def binary_rank(blocks):
    pivots = {}
    for block in blocks:
        a = np.asarray(block, dtype=Z).reshape(-1, block.shape[-1])
        for b in range(12):
            for row in np.packbits((a >> b) & 1, axis=1, bitorder="little"):
                e = int.from_bytes(row.tobytes(), "little")
                while e:
                    k = e.bit_length()-1
                    prev = pivots.get(k)
                    if prev is None:
                        pivots[k] = e
                        break
                    e ^= prev
    return len(pivots)


def field_rank(rows):
    a = np.vstack(rows).copy()
    i = 0
    for j in range(a.shape[1]):
        p = np.flatnonzero(a[i:, j])
        if not len(p):
            continue
        row = i + int(p[0])
        a[[row, i]] = a[[i, row]]
        c = mul(inv[a[i, j]], a[i, j:])
        a[i+1:, j:] ^= mul(a[i+1:, j, None], c[None])
        i += 1
        if i == len(a):
            break
    return i


def control_ranks(heads, g, H, frames, locator):
    x = np.arange(13, dtype=Z)[:, None]
    eye = np.eye(4, dtype=Z)[:, :, None, None]
    out = {}
    for j in range(1, J+1):
        for k in range(1, K+1):
            free = [np.ones_like(g), g, H, locator[-1], *heads[:k]]
            for r, q, h in frames[:j]:
                free += [r, q, h.reshape(4, -1)]
            initial = field_rank([z[..., :384] for z in free])
            both = []
            for back in (False, True):
                M = local_map(x, eye, heads[:k], g, H, frames[:j], back)
                both.append(M.reshape(-1, len(g)))
            r0, r1 = [field_rank([z[..., :384] for z in free+[m]])-initial for m in both]
            joint = field_rank([z[..., :384] for z in free+both])-initial
            bits = binary_rank(free+both)-binary_rank(free)
            assert bits == 12*joint
            out[f"{k}_{j}"] = dict(free_scalar_rank=initial, forward_new=r0,
                                     return_new=r1, joint_new=joint, binary_new=bits,
                                     degree_cap_forward=3*j+(k+2)//2,
                                     degree_cap_return=3*j+(3*k+1)//2)
            assert max(3*j+(k+2)//2, 3*j+(3*k+1)//2) < 13
    return out


def replay_batch(w, offset, stats, failures, dig, witnesses):
    def upd(key, a):
        dig[key].update(np.ascontiguousarray(a.T, dtype="<u2").tobytes())

    upd("moments", w)
    reasons, L, raw, head0, flags = word.run_76_batch(w)
    failures.update(s for s in reasons if s)
    indices = np.flatnonzero([not s for s in reasons])
    if not len(indices):
        return
    L, raw = L[:, indices], raw[:, indices]
    upd("D", L)
    upd("N", raw)
    stats["port_even_low_weight_passed"] += flags["even_low_weight_passed"]
    # The returned P[0] is a view. Its owning table is only a comparison
    # oracle, never an input to a transfer or a branch.
    p = first_heads(w[:, indices])
    assert head0.base.shape == (33, 2, w.shape[1])
    eq(stack(*p), head0.base[:K, :, indices])
    fw, _ = peel(L, raw, p)
    rv, recovered_p = peel(L, raw, stats=stats)
    bad = np.zeros(len(indices), bool)
    for i, (a, b) in enumerate(zip(p, recovered_p)):
        different = np.any(a != b, axis=0)
        bad |= different
        stats[f"changed_original_p_{i}"] += nz(different)
        stats[f"any_changed_original_p_through_{i}"] += nz(bad)
        different_pair = (np.any(fw[i+1] != rv[i+1], axis=0) |
                          np.any(fw[i+2] != rv[i+2], axis=0))
        stats[f"changed_pair_after_slot_{i}"] += nz(different_pair)
        # Compare *all* old head mask coefficients in the common 2048 basis.
        shift = TBL["t_of"][TBL["slot_node"][i]]
        diff = a ^ b
        diff[0] ^= mul(shift, diff[1])
        eq(np.any(diff != 0, axis=0), different)
        stats["old_head_mask_bit_differences"] += sum(int(x).bit_count() for x in diff[diff != 0])
        for j in np.flatnonzero(different):
            witnesses.append(dict(row=int(offset + indices[j]), slot=i,
                                  original_p=a[:, j].tolist(), recovered_p=b[:, j].tolist(),
                                  old_mask_xor_2048=diff[:, j].tolist()))
    fw = [rt[a] for a in fw]
    rv = [rt[a] for a in rv]
    p, recovered_p = [rt[a] for a in p], [rt[a] for a in recovered_p]
    fronts, frames, g, H = regular_front(fw[0], fw[1], stats)
    out, returned, f_back, g_back, H_back = scan_and_back(
        fw[0], fw[1], fronts, frames, g, H, stats)
    upd("K76", out)
    # Eighteen distinct values determine every fixed-degree row at both ends.
    x = np.arange(18, dtype=Z)[:, None]
    for j in range(1, J+1):
        after = values(postcols(fronts[j]), x)
        backwards = values(postcols(returned[j]), x)
        for k in range(1, K+1):
            gg, hh, f = forward_heads(fw[k], fw[k+1], p[:k], j)
            eq(g, gg)
            eq(H, hh)
            eq_frames(f, frames[:j])
            b = reverse_heads(returned[j], f_back[:j], g_back, H_back, k)
            eq(stack(*b), stack(*recovered_p[:k]))
            v = local_map(x, values(precols(fw, k), x), p[:k], gg, hh, f, False)
            eq(v, after)
            v = local_map(x, backwards, b, g_back, H_back, f_back[:j], True)
            eq(v, values(precols(rv, k), x))
            stats[f"both_legs_k{k}_j{j}"] += len(indices)


def replay(tape):
    ref = read(OTHER)["VERIFIED"]["groups"]
    out = {}
    for tag, start, end in (("historical", 102400, 102414), ("directed", 102414, 103078),
                            ("weighted", 0, 102400)):
        dig = {x: hashlib.sha256() for x in ("moments", "D", "N", "K76")}
        stats, failures, changed = Counter(), Counter(), []
        for off in range(start, end, 3072):
            s = tape[off:min(end, off+3072), :70].T.astype(Z)
            replay_batch(s, off, stats, failures, dig, changed)
        hashes = {x: h.hexdigest() for x, h in dig.items()}
        assert ref[tag]["digest_u16le_by_row"] == hashes
        assert ref[tag]["pre_S3_failures"] == failures
        assert ref[tag]["degree_and_quotient_zeros"] == {
            k: v for k, v in stats.items() if k.startswith("zero_")}
        n = stats["Bezout_and_inverse_scan_pass"]
        assert n + sum(failures.values()) == end-start
        assert stats[f"both_legs_k{K}_j{J}"] == n
        out[tag] = dict(rows=end-start, pre_S3_failures=dict(failures), entered=n,
                        S3_failed_pivots=0, stats=dict(stats),
                        differences_to_native_legs=0, differences_to_original_heads=changed,
                        digest_u16le_by_row=hashes)
        print(tag, n, dict(failures), "changed original heads", len(changed), flush=True)
    return out


def certificates(tape):
    w = tape[:2560, :70].T.astype(Z)
    reasons, L, raw, _, _ = word.run_76_batch(w)
    assert not any(reasons)
    p = [rt[t] for t in first_heads(w)]
    rows, _ = peel_z(rt[L], rt[raw], K)
    f, fr, g, h = regular_front(*rows[:2], Counter())
    # The rank witnesses only test operators. They do not select an algorithm.
    rks = ranks([a[:, :32] for a in p], g[:32], h[:32],
                [tuple(a[..., :32] for a in row) for row in fr])
    crks = control_ranks(p, g, h, fr, rows[0])
    witness = pivot_witness(rows[0][:, :1], rows[1][:, :1])
    return rks, crks, witness


def prices(rks, crks):
    meta = read(SLOTS)["VERIFIED"]["source"]
    st = read(AUDIT)["VERIFIED"]["S3_static"]
    b, t = st["converter"], st["converter_return"]
    assert sum(b.values()) == 41921 and sum(t.values()) == 47038
    assert [s["kappa"] for s in meta["slots"]] == list(KAP)
    assert [s["r"] for s in meta["slots"]] == list(range(34, 1, -1))
    assert meta["closures_untouched_static_T"] == 33*338
    assert meta["forward_products"] == sum(range(4, 37))
    assert meta["return_products"] == sum(range(2, 35))
    assert b["border"] == t["border"] == 1173 + 17*42 + 84
    assert (b["outer"] - 42, t["outer"] - (57+42)) == (141, 170)
    assert (b["ratio"], b["lower"], t["single_return"], t["lower"]) == (
        8*289, 8*655, 8*317, 8*515)
    lev = list(csv.DictReader(LEVELS.read_text().splitlines()))
    native, screens = {}, {}
    for j in range(1, J+1):
        for k in range(1, K+1):
            label = f"{k}_{j}"
            C = sum(int(row["scalar_c"])//4 for row in lev[:j])
            triple = sum(int(row["three_rows"])//2 for row in lev[:j])
            assert C == sum(42*(16-2*i) for i in range(j))
            assert triple == sum(95*(15-2*i)+240 for i in range(j))
            fwd = dict(S2_products=sum((36-i)*42 for i in range(k)), border_pair=1173,
                       gamma_H=141, r=289*j, q_h=655*j, C=C, E_and_both_Y=triple)
            back = dict(S2_products=sum((34-i)*42 for i in range(k)), closing=338*k,
                        border_pair=1173, gamma_H=170, r=317*j, q_h=515*j,
                        C=C, E_and_both_Y=triple)
            total = sum(fwd.values()) + sum(back.values())
            head = sum(m[v] for m in (fwd, back) for v in ("gamma_H", "r", "q_h")) + 338*k
            native[label] = dict(forward=fwd, reverse=back, total_static_T=total,
                                 forward_T=sum(fwd.values()), reverse_T=sum(back.values()),
                                 head_services_both=head, tail_both=total-head)
            # Measured 4x4 affine matrix spaces. In the last two columns, each
            # active two-row block is the regular dual-number representation.
            pairs = 1 if k == 1 else 2
            left = 7 if (k, j) == (1, 1) else 8
            assert rks[label] == [{16: 4096}, {left+2*pairs: 4096}]
            rf, rb = 16, left+3*pairs
            n = 17-2*j
            floor = (rf+rb)*42*n
            full_n = (18-2*j, (37-k)//2)
            dense = 42*(full_n[0]*rf+full_n[1]*rb)
            rank = crks[label]
            coeff = 42*((rank["binary_new"]+11)//12)
            screens[label] = dict(k=k, j=j, independent_products_per_point=[rf, rb],
                                   joint_control_product_floor_T=coeff,
                                   common_with_controls_free_services=total-floor-coeff,
                                   common_with_controls_native_services=total-head-floor-coeff,
                                   full_with_controls_free_services=total-dense-coeff,
                                   full_with_controls_native_services=total-head-dense-coeff,
                                   common_bit_control_floor_native_services=total-head-floor-rank["binary_new"],
                                   common_points_each_way=n, floor_T_forward=rf*42*n,
                                   floor_T_reverse=rb*42*n, floor_T_both=floor,
                                   upper_delta_if_services_free=total-floor,
                                   upper_delta_native_services=total-head-floor,
                                   full_evaluation_points=list(full_n),
                                   full_interpolation_floor_T=dense,
                                   full_upper_delta_free_services=total-dense,
                                   full_upper_delta_native_services=total-head-dense)
    return native, screens


def provenance():
    inputs = [PORT, REF, OTHER, SLOTS, AUDIT, LEVELS, SRC/"NOTICE",
              SRC/"stack/code/confluent_ext.py", SRC/"stack/code/npclose.py",
              SRC/"pair67.py", SRC/"polarized_gf16_kernels.py", SRC/"fused_cell.py",
              RUNS/"20261118T033800Z-dqi-block-source/emit_finish_member.py",
              RUNS/"20261118T033800Z-dqi-block-source/emit_fusion.py",
              RUNS/"20261118T033800Z-dqi-block-source/compact_finish.py",
              RUNS/"20261118T032100Z-dqi-outer-splice/held_phase_splice.py",
              RUNS/"20261118T032100Z-dqi-outer-splice/held_mask_timing.py"]
    out = {p.relative_to(LAB.parent).as_posix(): sha(p) for p in inputs}
    member = "dqi_source/src/controller_work/night_c27/synthesis/fused_crt_synthesis.py"
    with zipfile.ZipFile(SRC/"vendor/dqi_source.zip") as a:
        out[member] = hashlib.sha256(a.read(member)).hexdigest()
    assert out[member] == read(SLOTS)["VERIFIED"]["source"]["text_sha256"]["fused_crt_synthesis.py"]
    return out


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, sort_keys=True,
                                      ensure_ascii=True, allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")


def main():
    tape = np.load(TAPE, mmap_mode="r", allow_pickle=False)
    assert tape.shape == (103078, 141) and tape.dtype == np.uint16
    src = provenance()
    groups = replay(tape)
    n = sum(q["entered"] for q in groups.values())
    assert n == 103004
    rks, controls, anchors = certificates(tape)
    baseline, model = prices(rks, controls)
    nominal = max(m["upper_delta_native_services"] for m in model.values())
    actual = max(m["full_upper_delta_native_services"] for m in model.values())
    delta = {key: max(m[key] for m in model.values())
             for key in ("common_with_controls_native_services", "full_with_controls_native_services",
                         "common_with_controls_free_services", "full_with_controls_free_services",
                         "common_bit_control_floor_native_services")}
    assert delta["common_with_controls_native_services"] == -656
    assert delta["common_with_controls_free_services"] == 4559
    altered = sum(len(q["differences_to_original_heads"]) for q in groups.values())
    archive = dict(official_mean_T=ARCH["official_mean_T"],
                   mean_score_B=ARCH["official_mean_score"]/1e9, Q=ARCH["Q"])
    verified = dict(benchmark="Google Quantum VQCC DQI RS[4095,4025,71]", license="Apache-2.0",
                    orientation="Original first 70 tape columns. Coefficient square roots only after S2.",
                    equations="R_i=P_i R_(i+1)+f_i R_(i+2); D=R0, N=R1, D' K=M^2 N mod D",
                    field_modulus=word.MOD, S3_places=D, S2_places=KAP[:K],
                    groups=groups, entered=n, nonrestored_original_heads=altered,
                    matched_legs_both=K*J*n, tests_per_leg=18, archive_reference=archive,
                    rank_counts_forward_reverse=rks, rank_source="32 weighted controls, all 4096 x",
                    control_ranks=controls,
                    control_sample="First 384 weighted for field rank and first 2560 for binary rank. Points 0..12, both legs together.",
                    inverse_obstruction=anchors, matched_native_outer_legs=baseline,
                    code_sha256=sha(Path(__file__)), sources_sha256=src,
                    mask_scope="Old S2 heads in native basis, returned H/h and fused0 input products as words. No gate simulation.")
    projected = dict(build=False, net_saving=None, eligibility=False, gates_verified=False,
                     Q=None, charged_T=None, score_B=None, blocks=model,
                     model="Per point and direction, one layer of products of public F-linear data forms and arbitrary head-only functions. Public affine bypass and fanout. No shared products between points. 42 T per F multiplication.",
                     comparison="Two outside legs only. Both internal locator traversals, centre, cross contractions, cells and scan unchanged. Static costs, no charged extrapolation.",
                     most_optimistic_common_grid_delta_native_services_T=nominal,
                     most_optimistic_full_grid_delta_native_services_T=actual,
                     control_model="Additional screen: only 1, s, gamma, H, all p, r, q, h have free bit-linear fanout. New coefficient functions from separate scalar products (42 T, 12 output bits) may serve both directions. Also price at one T per new bit.",
                     maxima_with_controls=delta,
                     unpriced=["head projections", "any operator formation above the rank floor", "destructive overwrite",
                               "recovery of changed old heads", "new HMR payments"],
                     width="865 live. Keeping all inputs and four fresh outputs already needs 913 Q. No 889-Q schedule claimed.")
    hand = dict(build=False, net_saving=None, scope="max_seam", charged_T=None, Q=None,
                status="word_identity_only_with_native_inv0_exceptions", entered=n,
                matched_both_legs=K*J*n, different_original_heads=altered,
                best_static_ceiling_common_native_services=nominal,
                best_static_ceiling_full_native_services=actual,
                rank_per_point_first_block=[16, 10], with_controls_static_maxima=delta,
                conclusion="No free reciprocal across the seam. All eight blocks regress with separate 42 T scalar control products and native services. No circuit or full mask claim.",
                artifacts=["check.py", "receipt.json", "REPORT.md"])
    save("receipt.json", dict(VERIFIED=verified, PROJECTED=projected))
    save("handoff.json", hand)
    print(hand, flush=True)


if __name__ == "__main__":
    main()
