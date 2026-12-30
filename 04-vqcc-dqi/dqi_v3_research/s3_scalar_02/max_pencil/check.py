# SPDX-License-Identifier: Apache-2.0
r"""S3 scalar II, max_pencil. Word replay and finite-field certificates, no emission.
Use only python -I -B ..\guard.py check.py from the assigned folder.
The pinned R30 neon_bridge supplies the original #76 S1/terminal/synthesis
port and its polynomial-basis arithmetic. No prior main is invoked.
Local sources and the changed interpolation boundary are listed in REPORT.md.
"""
from pathlib import Path
import hashlib
import importlib.util
import itertools
from collections import Counter
import csv
import json
import os
import numpy as np

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
here = Path(__file__).resolve().parent
assert Path.cwd() == here
root = here.parents[1]
src = root / "source76"
result_path = root.parent / "dqi_astra76_grandfusion_q889/RESULTS.json"
bridge = root / "free_width_arch_30/neon_bridge/check.py"
raw_path = root / "free_width_arch_06/tmp/tape.npy"
audit = root / "audit/levels.csv"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


pin = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
assert sha(bridge) == pin
spec = importlib.util.spec_from_file_location("dqi_word_port_76", bridge)
word = importlib.util.module_from_spec(spec)
spec.loader.exec_module(word)
mul, inv, sq, rt = word.mul, word.INV, word.SQ, word.SQRT
sm, iv = word.smul, word.sinv
ref = read(result_path)
d = tuple(ref["converter_places"])
assert d == (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)
assert all(word.gf_trace12(x) == 1 for x in d)
Z = np.int32


def eq(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((np.shape(x), np.shape(y), np.argwhere(x != y)[:3]))


def prod(values):
    out = 1
    for v in values:
        out = sm(out, v)
    return out


def delta(i, j):
    return d[i] ^ d[j]


def poly(a, b):
    # Ascending powers of X. Leading zero slots are retained.
    c = np.zeros((len(a) + len(b) - 1,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]), dtype=Z)
    for k in range(len(b)):
        c[k:k+len(a)] ^= mul(a, b[k])
    return c


def by_m(a, i):
    c = np.zeros((len(a) + 2,) + a.shape[1:], dtype=Z)
    c[2:] ^= a
    c[1:-1] ^= a
    c[:-2] ^= mul(d[i], a)
    return c


P = [np.ones((1, 1), dtype=Z) for _ in range(9)]
for i in reversed(range(8)):
    P[i] = by_m(P[i+1], i)
R = [prod(delta(i, j) for j in range(i+1, 8)) for i in range(8)]
beta = {(i, j): iv(prod(delta(j, k) for k in range(i, 8) if k != j))
        for i in range(8) for j in range(i, 8)}
assert all(R[i] and iv(R[i]) == beta[i, i] for i in range(8))
wt = {(p, i, j): sm(beta[i, j], iv(delta(p, j)))
      for p in range(7) for i in range(p+1, 8) for j in range(i, 8)}


def rem(a, i):
    return word.poly_mod_quad_vec(a, d[i])


def quotient(a, i):
    v = a.copy()
    for j in range(len(v)-1, 1, -1):
        v[j-2] ^= mul(d[i], v[j])
        v[j-1] ^= v[j]
    assert not v[:2].any()
    return v[2:]


def pair(a, b):
    return np.stack((a, b))


def km(x, y, i):
    a, b = x
    c, e = y
    u, v = mul(a, c), mul(b, e)
    return pair(u ^ mul(d[i], v), mul(a ^ b, c ^ e) ^ u)


def reciprocal(x, i):
    a, b = x
    n = sq[a] ^ mul(a, b) ^ mul(d[i], sq[b])
    return mul(pair(a ^ b, b), inv[n])


def ratio(x, y, i):
    return km(x, reciprocal(y, i), i)


def missing(x):
    return ~np.any(x, axis=0)


def const(x):
    return pair(x, np.zeros_like(x))


def lift(a, b):
    # Ordinary polynomial product by a degree-one coefficient pair.
    v = np.zeros((len(b)+1,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]), dtype=Z)
    v[:-1] ^= mul(a[0], b)
    v[1:] ^= mul(a[1], b)
    return v


def restore(a, b, r, q, i):
    b = by_m(b, i) ^ lift(q, a)
    a = by_m(a, i) ^ lift(r, b)
    return a, b


def contract(source, eta, p, start):
    # Ordinary #76 Lagrange sum divided by P_{p+1}(d_p) for start=p+1.
    v = np.zeros_like(eta[7])
    for j in range(start, 8):
        v ^= mul(wt[p, start, j], km(rem(source, j)[:, None], eta[j], j))
    return v


def transfer(r, q, heads, u, v, trace, back=False, broken=False):
    """Three frames. heads are centre b_i, or normalized Z_i in reverse.
    Only the shifted poles and five quotient pairs occur, not A_1 or A_2.
    r2, r1, q0, q1, q2 are arrays of pairs and broadcast on the RHS axis.
    """
    z2 = heads[2] if back else heads[2] ^ km(q[2], u[2], 2)
    s2 = trace ^ z2[1]
    y = [v[p] ^ mul(iv(delta(p, 2)), z2) for p in range(2)]
    carry2 = const(mul(r[2][1], s2))
    t = [u[p] ^ km(r[2], y[p], p) ^ (0 if broken else carry2) for p in range(2)]
    flip1 = km(q[1], t[1], 1)
    h1 = heads[1] ^ flip1 if back else heads[1]
    s1 = s2 ^ h1[1]
    y0 = y[0] ^ mul(iv(delta(0, 1)), h1 ^ km(q[1], t[0], 0))
    x0 = t[0] ^ km(r[1], y0, 0) ^ const(mul(r[1][1], s1))
    out = [heads[0] ^ km(q[0], x0, 0), heads[1] ^ flip1,
           z2 ^ km(q[2], u[2], 2) if back else z2]
    return out, [x0, t[1], u[2]], s2


def rank(matrix):
    a = np.array(matrix, dtype=Z, copy=True)
    p = 0
    for k in range(a.shape[1]):
        choices = np.flatnonzero(a[p:, k])
        if not len(choices):
            continue
        b = p + choices[0]
        a[[b, p]] = a[[p, b]]
        a[p] = mul(a[p], inv[a[p, k]])
        f = a[:, k].copy()
        f[p] = 0
        a ^= mul(f[:, None], a[p])
        p += 1
    return p



def joint(b, a, bb, eta):
    """The cut is (A_b,B_{b-1}). The first sweep spans q_{b-1}'s life.
    The second sweep includes the high coefficient before Z enters.
    """
    s = b-1
    u = [np.zeros_like(eta[7]) for _ in range(b)]
    v = [np.zeros_like(eta[7]) for _ in range(s)]
    trace = np.zeros_like(eta[7][0])
    for j in range(b, 8):
        x = km(rem(a[b], j)[:, None], eta[j], j)
        for p in range(b):
            u[p] ^= mul(wt[p, b, j], x)
    for j in range(b, 8):
        y = km(rem(bb[s], j)[:, None], eta[j], j)
        for p in range(s):
            v[p] ^= mul(wt[p, s, j], y)
        trace ^= mul(beta[s, j], y[1])
    return u, v, trace


def shift(r, q, heads, u, v, trace, back=False):
    """Move the pole from one frame to the next before changing the head.
    Reverse starts with normalized Z; no saved forward projection is required.
    """
    s = len(v)
    u, v = u.copy(), v.copy()
    result = [None]*(s+1)
    for i in reversed(range(s+1)):
        result[i] = heads[i] ^ km(q[i], u[i], i)
        if i == 0:
            break
        if i == s:
            z = heads[i] if back else result[i]
            sigma = trace ^ z[1]
            for p in range(i):
                v[p] = v[p] ^ mul(iv(delta(p, i)), z)
        else:
            h = result[i] if back else heads[i]
            sigma = sigma ^ h[1]
            for p in range(i):
                v[p] = v[p] ^ mul(iv(delta(p, i)), h ^ km(q[i], u[p], p))
        shared = const(mul(r[i][1], sigma))
        for p in range(i):
            u[p] = u[p] ^ km(r[i], v[p], p) ^ shared
    return result, u


def basis_test(b, a, e, r, q):
    # Check every column of the linear payload interface at the witness,
    # including the directions with a zero response to a whole packet.
    w = 16
    data = np.eye(w, dtype=Z).reshape(8, 2, 1, w)
    heads = data[:b]
    tail = {j:data[j] for j in range(b, 8)}
    u, v, tr = joint(b, a, e, tail)
    got = shift(r, q, heads, u, v, tr)[0]
    for i in reversed(range(b)):
        x = contract(a[i+1], tail, i, i+1)
        z = heads[i] ^ km(q[i], x, i)
        eq(got[i], z)
        tail[i] = ratio(mul(R[i], z), rem(e[i], i)[:, None], i)
    eq(np.stack(shift(r, q, got, u, v, tr, back=True)[0]), heads)


def slot_witness(b):
    # For r_i=0 on the entire suffix, A_b=P_b A_8, hence every U is
    # zero for all eta, while every B_{b-1} at the suffix is a unit.
    # Flip ONLY r_{b-1}; the second run must recover each V independently.
    def k(a, c):
        return np.array([[a], [c]], dtype=Z)
    s = b-1
    def make(x):
        a, e = k(31, 1), np.array([[1]], dtype=Z)
        aa, bb, r, q = {8: a}, {8: e}, {}, {}
        for i in reversed(range(8)):
            r[i], q[i] = k(x if i == s else 0, 0), k(2*i+1, i+3)
            a, e = restore(a, e, r[i], q[i], i)
            assert rem(e, i).any() and rem(aa[i+1], i).any()
            aa[i], bb[i] = a, e
        assert len(a) == 18 and len(e) == 17 and a[-1].all()
        for i in range(8):
            assert (rem(e, i) ^ km(rem(a, i), k(int(rt[d[i]]), 1), i)).any()
        return aa, bb, r, q
    a, e, r, q = make(0)
    fresh, alt, other, q1 = make(1)
    basis_test(b, a, e, r, q)
    basis_test(b, fresh, alt, other, q1)
    eq(a[b], fresh[b])
    eq(e[s], alt[s])
    assert all(rem(e[s], j).any() and not rem(a[b], j).any() for j in range(b, 8))
    m = 2*(8-b)
    eta = {j: np.eye(m, dtype=Z)[2*(j-b):2*(j-b+1), None] for j in range(b, 8)}
    u, v, tr = joint(b, a, e, eta)
    assert not np.stack(u).any()
    h = [np.zeros_like(u[0]) for _ in u]
    plain = np.vstack(shift(r, q, h, u, v, tr)[0])[:, 0]
    active = np.vstack(shift(other, q1, h, u, v, tr)[0])[:, 0]
    eq(plain, np.zeros_like(plain))
    v_rank = rank(np.vstack(v)[:, 0])
    assert v_rank == rank(active) == min(2*s, m)
    given_trace = rank(np.vstack([active, tr])) - rank(tr)
    assert given_trace == min(2*s, m-1)
    return dict(block=b, U_rank=0, V_rank=v_rank, response_rank=[0, rank(active)],
                given_U_and_trace=given_trace, Q_with_free_trace=865+12*given_trace,
                ordinary_pivots=True, regular_final_cells=True,
                A8=[31,1], B8=[1], r_zero_except_last_open=[0,1], gamma=0,
                A_cut=a[b][:, 0].tolist(), B_cut=e[s][:, 0].tolist())


def c_witness():
    # A separate four-level witness, now with B_3=P_4 and V=0.
    # First two U projections can be invisible together even when all
    # denominators are regular. They reappear when r_1 and r_2 vanish.
    def k(a, c=0):
        return np.array([[a], [c]], dtype=Z)
    def sources(special):
        bb = {3: np.pad(P[4], ((0, 2), (0, 0))).astype(Z)}
        bb[4] = np.arange(1, 10, dtype=Z).reshape(-1, 1)
        bb[4][-1] = 0
        # q_3=1 with C selected to make the restoration exact.
        a = {4: (bb[3] ^ by_m(bb[4], 3))[:-1]}
        r = {0:k(1), 1:k(special), 2:k(delta(1,2) if special else 0), 3:k(0)}
        q = {0:k(1, 7), 1:k(1 ^ delta(0, 1)), 2:k(1), 3:k(1)}
        for i in range(4, 8):
            A, B = rem(a[i], i), rem(bb[i], i)
            assert B.any()
            r[i] = ratio(A, B, i)
            a[i+1] = quotient(a[i] ^ lift(r[i], bb[i]), i)
            C = rem(a[i+1], i)
            assert C.any()
            q[i] = ratio(B, C, i)
            bb[i+1] = quotient(bb[i] ^ lift(q[i], a[i+1]), i)
        assert bb[8][0].all()
        for i in reversed(range(4)):
            a[i], bb[i] = restore(a[i+1], bb[i+1], r[i], q[i], i)
            assert rem(a[i+1], i).any() and rem(bb[i], i).any()
        assert a[0][-1].all()
        for i in range(8):
            assert (rem(bb[0], i) ^ km(rem(a[0], i), k(int(rt[d[i]]), 1), i)).any()
        return a, bb, r, q
    a, e, r, q = sources(1)
    a0, e0, rr, qq = sources(0)
    basis_test(4, a, e, r, q)
    basis_test(4, a0, e0, rr, qq)
    eq(a[4], a0[4])
    eq(e[3], e0[3])
    eta = {j:np.eye(8, dtype=Z)[2*(j-4):2*(j-3), None] for j in range(4, 8)}
    u, v, trace = joint(4, a, e, eta)
    assert not np.stack(v).any() and not trace.any()
    h = [np.zeros_like(u[0]) for _ in u]
    inactive = np.vstack(shift(r, q, h, u, v, trace)[0])[:, 0]
    active = np.vstack(shift(rr, qq, h, u, v, trace)[0])[:, 0]
    fixed = np.vstack(u[2:])[:, 0]
    assert rank(np.vstack(u)[:, 0]) == rank(active) == 8
    assert rank(np.vstack([inactive, fixed])) == rank(fixed) == 4
    return dict(block=4, U_rank=8, V_rank=0, U01_given_U23=[0, 4], min_Q=913,
                ordinary_pivots=True, regular_final_cells=True,
                A_cut=a[4][:, 0].tolist(), B_cut=e[3][:, 0].tolist(), gamma=0,
                q=[z[:, 0].tolist() for z in [q[j] for j in range(4)]],
                special_r=[r[j][:, 0].tolist() for j in range(4)])

def count(stats, name, test):
    stats[name] += int(np.count_nonzero(test))


def split_source(dn, nn, stats):
    """Fixed-degree word path. Report the first failing pivot in each lane.
    The code never tests the leading word of a lower frame as a pivot.
    """
    a, even = rt[dn[1::2]], rt[dn[::2]]
    alive = np.ones(a.shape[1], bool)
    def mark(label, bad):
        count(stats, label, alive & bad)
        alive[bad] = False
    mark("s3_lead", a[-1] == 0)
    gamma = mul(even[-1], inv[a[-1]])
    border = mul(rt[nn[-1]], inv[a[-1]])
    b = even[:-1] ^ mul(gamma, a[:-1])
    y = np.stack([rt[nn[:-1:2]] ^ mul(border, a[:-1]), rt[nn[1::2]]], axis=1)
    aa, bb, hs, rr, qq, yy = [a], [b], [], [], [], [y]
    dropped = np.zeros_like(alive)
    for i in range(8):
        A, B = rem(a, i), rem(b, i)
        mark("s3_B"+str(i), missing(B))
        r = ratio(A, B, i)
        tmp = a ^ lift(r, b)
        tmp[:, ~alive] = 0
        c = quotient(tmp, i)
        C = rem(c, i)
        mark("s3_C"+str(i), missing(C))
        q = ratio(B, C, i)
        h = ratio(rem(y, i), C[:, None], i)
        tmp = b ^ lift(q, c)
        tmp[:, ~alive] = 0
        e = quotient(tmp, i)
        tmp = y ^ lift(h, c[:, None])
        tmp[:, :, ~alive] = 0
        y = quotient(tmp, i)
        dropped |= alive & ((c[-1] == 0) | (e[-1] == 0))
        count(stats, "zero_lc_C"+str(i), alive & (c[-1] == 0))
        count(stats, "zero_lc_E"+str(i), alive & (e[-1] == 0))
        count(stats, "zero_r"+str(i), alive & missing(r))
        rr.append(r[:, None])
        qq.append(q[:, None])
        hs.append(h)
        aa.append(c)
        bb.append(e)
        yy.append(y)
        a, b = c, e
    mark("s3_leaf", b[0] == 0)
    for i in range(8):
        root = np.array([[int(rt[d[i]])], [1]], dtype=Z)
        mark("s3_final"+str(i), missing(rem(even, i) ^ km(root, rem(aa[0], i), i)))
    count(stats, "zero_lc_any_admitted", dropped & alive)
    good = np.flatnonzero(alive)
    def keep(xs):
        return [v[..., good] for v in xs]
    return (good, gamma[good], border[good], even[:, good],
            keep(aa), keep(bb), keep(rr), keep(qq), keep(hs), keep(yy))


def interpolate(z):
    a = np.zeros((16, z[0].shape[-1]), dtype=Z)
    for j in range(8):
        basis = quotient(P[0], j)
        a ^= lift(mul(z[j], beta[0, j]), basis)
    return a


def pack(aa, even, eta, tau, gamma, border):
    # Rebuild #76's CRT cells, even/odd border, and unchanged multiplier P_0^2.
    ve, vo, ta = [], [], []
    for j in range(8):
        a, v = rem(aa[0], j), rem(even, j)
        x, y = eta[j][:, 0], eta[j][:, 1]
        z = km(a, y, j)
        ta.append(z)
        ve.append(km(v, x, j) ^ pair(mul(d[j], z[1]), z[0] ^ z[1]))
        vo.append(km(v, y, j) ^ km(a, x, j))
    trace = interpolate(ta)[-1]
    even_top = border ^ mul(gamma, tau[0]) ^ trace
    odd_top = tau[0] ^ mul(gamma, tau[1])
    e = lift(pair(even_top, tau[1]), P[0])
    o = mul(P[0], odd_top)
    e[:16] ^= interpolate(ve)
    o[:16] ^= interpolate(vo)
    k = np.empty((35, e.shape[-1]), dtype=Z)
    k[::2] = sq[e]
    k[1::2] = sq[o]
    return k


def check_equation(dn, nn, k):
    derivative, gain = np.zeros_like(nn), np.zeros((33, 1), dtype=Z)
    derivative[::2] = dn[1::2]
    gain[::2] = sq[P[0]]
    p = poly(derivative, k)
    p[:67] ^= poly(nn, gain)
    for i in range(len(p)-1, 34, -1):
        p[i-35:i+1] ^= mul(dn, mul(p[i], inv[dn[35]]))
    assert not p.any()


def check_batch(dn, nn, stats):
    (good, gamma, border, even, a, b, r, q, hs, yy) = split_source(dn, nn, stats)
    if not len(good):
        return good, np.empty((35, 0), dtype=Z)
    dn, nn = dn[:, good], nn[:, good]
    # The centre is unchanged. For the parallel polynomial check build S,T
    # directly from the raw heads, not from either CRT calculation.
    tau = mul(yy[-1][0], inv[b[8][0]])
    t = tau[None, ...]
    s = t[:0].copy()
    sigma = np.zeros_like(tau)
    heads, sigma_ref = [None]*8, [None]*8
    for i in reversed(range(8)):
        heads[i] = hs[i] ^ mul(q[i], tau)
        sigma = sigma ^ heads[i][1]
        sigma_ref[i] = sigma
        tau = tau ^ mul(r[i][1], sigma)
        s = by_m(s, i) ^ lift(q[i], t) ^ lift(hs[i], P[i+1][:, None])
        t = by_m(t, i) ^ lift(r[i], s)
        eq(s[-1], sigma)
        eq(t[-1], tau)
    # Descendant slots receive the original cross operation.
    eta, z, actual = {}, {}, {}
    for i in reversed(range(8)):
        u = np.zeros_like(heads[7]) if i == 7 else contract(a[i+1], eta, i, i+1)
        actual[i] = u
        z[i] = heads[i] ^ km(q[i], u, i)
        eta[i] = ratio(mul(R[i], z[i]), rem(b[i], i)[:, None], i)
    # Replacement. Only eta[3:8], A_3 and B_2 are used for these projections.
    u, v, trace = joint(3, a, b, eta)
    fresh, intermediate, s2 = transfer(r, q, heads, u, v, trace)
    eq(s2, sigma_ref[2])
    for i in range(3):
        eq(intermediate[i], actual[i])
        eq(fresh[i], z[i])
        eta[i] = ratio(mul(R[i], fresh[i]), rem(b[i], i)[:, None], i)
    # Check all upper block lengths separately against the unaltered sum.
    for width in range(2, 8):
        u0, v0, tr0 = joint(width, a, b, eta)
        test, x = shift(r, q, heads, u0, v0, tr0)
        for i in range(width):
            eq(test[i], z[i])
            eq(x[i], actual[i])
        if width == 4:
            n4 = test
    for i in range(8):
        eq(rem(s, i), km(rem(b[0], i)[:, None], eta[i], i))
        eq(rem(t, i), km(rem(a[0], i)[:, None], eta[i], i))
    broken = transfer(r, q, heads, u, v, trace, broken=True)[0]
    count(stats, "omitted_carry_detected", np.any(np.stack(broken) != np.stack(fresh), axis=(0, 1, 2)))
    k = pack(a, even, eta, tau, gamma, border)
    # At the fused root use the real pre-jet B0 eta0 and r0, with no division.
    base0 = mul(R[0], fresh[0])
    t0 = km(r[0], base0, 0)
    v0 = base0 ^ mul(gamma, t0)
    e0 = v0[:, 0] ^ pair(mul(d[0], t0[1, 1]), t0[0, 1] ^ t0[1, 1])
    o0 = v0[:, 1] ^ t0[:, 0]
    eq(rem(rt[k[::2]], 0), e0)
    eq(rem(rt[k[1::2]], 0), o0)
    check_equation(dn, nn, k)
    # Return from slots. Form z from them again, without a cached forward
    # projection. Frame 0 is the internal B_0 eta_0 boundary of fused0.
    z_back = [mul(iv(R[i]), km(rem(b[i], i)[:, None], eta[i], i)) for i in range(3)]
    u2, v2, tr2 = joint(3, a, b, eta)
    back = transfer(r, q, z_back, u2, v2, tr2, back=True)[0]
    for width in range(2, 8):
        # Recompute the publicly scaled high words and the projections on return.
        zb = [mul(iv(R[i]), km(rem(b[i], i)[:, None], eta[i], i)) for i in range(width)]
        if width == 4:
            eq(np.stack(n4), np.stack(zb))
        uu, vv, tt = joint(width, a, b, eta)
        check, _ = shift(r, q, zb, uu, vv, tt, back=True)
        eq(np.stack(check), np.stack(heads[:width]))
    for i in range(3, 8):
        hi = mul(iv(R[i]), km(rem(b[i], i)[:, None], eta[i], i))
        if i != 7:
            hi ^= km(q[i], contract(a[i+1], eta, i, i+1), i)
        back.append(hi)
    # Invert the centre, then reconstruct the D,N words.
    eq(np.stack(back), np.stack(heads))
    sig = np.bitwise_xor.reduce([h[1] for h in back], axis=0)
    for i in range(8):
        tau ^= mul(r[i][1], sig)
        sig ^= back[i][1]
        back[i] ^= mul(q[i], tau)
        eq(back[i], hs[i])
    assert not sig.any()
    y = mul(tau, b[8][0])[None, ...]
    aa, bb = a[8], b[8]
    for i in reversed(range(8)):
        y = by_m(y, i) ^ lift(back[i], aa[:, None])
        aa, bb = restore(aa, bb, r[i][:, 0], q[i][:, 0], i)
        eq(aa, a[i])
        eq(bb, b[i])
        eq(y, yy[i])
    even2 = mul(aa, gamma)
    even2[:-1] ^= bb
    eq(sq[even2], dn[::2])
    eq(sq[aa], dn[1::2])
    n0 = mul(aa, border)
    n0[:-1] ^= y[:, 0]
    eq(sq[n0], nn[::2])
    eq(sq[y[:, 1]], nn[1::2])
    return good, k


def replay():
    arr = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    assert arr.shape == (103078, 141) and arr.dtype == np.uint16
    groups = {}
    for tag, start, end in (("historical", 102400, 102414), ("directed", 102414, 103078),
                            ("weighted", 0, 102400)):
        digests = {name: hashlib.sha256() for name in ("moments", "D", "N", "K76")}
        def update(name, x):
            digests[name].update(np.ascontiguousarray(x, dtype="<u2").tobytes())
        before, stats = Counter(), Counter()
        admitted = 0
        for offset in range(start, end, 4096):
            w = arr[offset:min(end, offset+4096), :70].T.astype(Z)
            update("moments", w.T)
            reasons, dn, nn, _, _ = word.run_76_batch(w)
            before.update(x for x in reasons if x)
            use = np.flatnonzero([not x for x in reasons])
            if not len(use):
                continue
            dn, nn = dn[:, use], nn[:, use]
            update("D", dn.T)
            update("N", nn.T)
            good, k = check_batch(dn, nn, stats)
            admitted += len(good)
            update("K76", k.T)
        groups[tag] = dict(rows=end-start, pre_S3_failures=dict(before),
            S3_in=end-start-sum(before.values()), S3_out=admitted,
            S3_first_failures={x:n for x,n in stats.items() if x.startswith("s3_") and n},
            degree_and_quotient_zeros={x:n for x,n in stats.items() if x.startswith("zero_")},
            omitted_carry_detected=stats["omitted_carry_detected"],
            transfer_errors=0, return_errors=0, polynomial_errors=0,
            digest_u16le_by_row={x:h.hexdigest() for x,h in digests.items()})
        print(tag, admitted, dict(before), groups[tag]["S3_first_failures"], flush=True)
    return groups

def packet_floor():
    """Combinatorial certificate, on the explicit public-packet tariff only.
    All costs here are analytic models. No circuit is constructed.
    """
    g = []
    for j in range(3, 8):
        g.append(np.vstack([mul(wt[p, 2, j], np.eye(2, dtype=Z)) for p in (0, 1)]))
    direct = [rank(np.hstack((x, y))) for x, y in itertools.combinations(g, 2)]
    assert direct == [4]*10
    # Lower bound for every packet with full two-word maps on each of s
    # places. If one scalar term is present, kill it with an output slice.
    def full_cost(s):
        return min(99*s, 42*(2*s+1))
    cells = []
    for x in range(6):        # number of places covered by only one packet
        # The x singled-out 2-planes are distinct. All other packets are
        # called extras. For k>=8 and x<=5 extras>=3, elementary bound >945.
        for wide in range(8-x):
            for narrow in range(8-x-wide):
                k = x+wide+narrow
                if k < 2 or 2*(x+wide)+narrow < 4:
                    continue
                extras = wide+narrow
                if x == 5 and extras:
                    continue
                sweep = (10-x)*84
                mixing = 99*(x+wide)+42*narrow
                why = "support_count"
                if not extras:
                    # Equality of incidences forces two full-rank maps to
                    # each remaining place. Otherwise pay for one more.
                    prices = []
                    for sizes in itertools.product(range(1, 7-x), repeat=x):
                        if sum(sizes) == 10-x:
                            prices.append(sum(full_cost(s) for s in sizes))
                    sweep = min([sweep+84]+prices)
                    why = "full_two_planes_or_extra_incidence"
                elif wide == 0 and (narrow == 1 or (narrow == 2 and x <= 1)):
                    # A forced 2-plane plus a line cannot contain any other
                    # G_j. Two fixed lines can jointly cover only one G_j.
                    sweep += 84
                    why = "line_needs_extra_incidence"
                cells.append(dict(packets=k, singled=x, extra_pairs=wide, extra_scalars=narrow,
                                  public_products_floor=sweep, mixer_floor=mixing,
                                  sum_floor=sweep+mixing, rule=why))
    by_count = {str(k): min((z for z in cells if z["packets"] == k),
                            key=lambda a: a["sum_floor"]) for k in range(2, 8)}
    by_count["8_or_more"] = dict(sum_floor=840+3*42)
    minimum = min(z["sum_floor"] for z in by_count.values())
    assert minimum == 954
    # Equality example on the two-projection tariff, omitting the trace:
    # recombine V0,V1 by rows cancelling a different endpoint each.
    change = np.array([[wt[1, 2, j], wt[0, 2, j]] for j in (3, 4)], dtype=Z)
    assert rank(change) == 2
    supports = [[j for j in range(3, 8)
                 if sm(int(row[0]), wt[0, 2, j]) ^ sm(int(row[1]), wt[1, 2, j])]
                for row in change]
    assert list(map(len, supports)) == [4, 4]
    return dict(G_pair_ranks=direct, lower_envelope=by_count, minimum=minimum,
                two_packet_change=change.tolist(), two_packet_supports=supports)



def packet_four():
    # b=4. Any three different input places map to independent 2-planes.
    g = [np.vstack([mul(wt[p, 3, j], np.eye(2, dtype=Z)) for p in range(3)])
         for j in range(4, 8)]
    dims = [rank(np.hstack(z)) for z in itertools.combinations(g, 3)]
    assert dims == [6]*4
    choices = []
    for x in range(5):
        for wide in range(7-x):
            for narrow in range(7-x-wide):
                k = x+wide+narrow
                if k < 3 or 2*(x+wide)+narrow < 6 or (x == 4 and k > 4):
                    continue
                val = (8-x)*84 + (x+wide)*99 + 42*narrow
                if x == 4:
                    val = 4*(99+99)
                elif wide == 0 and narrow <= 2:
                    # At most one non-single place can be covered in two
                    # incidences by these packets, and only by two extra lines.
                    val += 84*max(0, 4-x-int(narrow == 2))
                choices.append((val, k))
    by_count = {str(k):min(v for v, n in choices if n == k) for k in range(3, 7)}
    by_count["7_or_more"] = 672+3*42
    assert min(by_count.values()) == 792
    return dict(G_triple_ranks=dims, minimum=792, envelope=by_count)


def prefix_lifetime():
    import zipfile
    name = "dqi_source/src/controller_work/after_c5/arithmetic_t/gf24_nested_norm.py"
    with zipfile.ZipFile(src/"vendor/dqi_source.zip") as z:
        f = z.read(name)
    body = f.decode("utf-8-sig").split("def emit_prefix(", 1)[1].split("def free_product_mask", 1)[0]
    assert "temporary = builder.alloc_qubits(24)" in body
    assert "builder.hmr(temporary, mask)" in body
    slot = (src/"stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_mask_timing.py")
    assert "products.emit_prefix(b,source,target,2048)" in slot.read_text(encoding="utf-8-sig")
    return dict(member=name, member_sha256=hashlib.sha256(f).hexdigest(),
                wrapper_sha256=sha(slot), fresh=24, spare_during_prefix=0)

def accounting(floor, four):
    with audit.open(encoding="utf-8-sig", newline="") as f:
        levels = list(csv.DictReader(f))
    cross = [int(z["cross_one_way"]) for z in levels]
    assert cross == [1458, 1290, 1122, 954, 786, 594, 396, 0]
    assert sum(int(z["cross_pair"]) for z in levels) == 13200
    old = sum(cross[:3])//2
    assert old == 1935
    # The counts below are arithmetic projections, not gate tests.
    blocks = {}
    for w in range(2, 8):
        orig = sum(cross[:w])//2
        wide_price = (2*(8-w)+w+(w-1)**2)*99 + (w-1)*42
        blocks[str(w)] = dict(old=orig, joint=wide_price, gross_four=4*(orig-wide_price))
    assert [k for k,t in blocks.items() if t["gross_four"] > 0] == ["3","4"]
    # Four-frame zero-scratch cut. Charge the V mixers independently,
    # hold ten other K actions, three carries and the A4 sweep fixed.
    other4 = 4*99 + 10*99 + 3*42
    ret4 = other4 + four["minimum"]
    fwd4 = ret4 + 4*42
    upper4 = 2*(2*blocks["4"]["old"] - fwd4 - ret4)
    assert (fwd4, ret4, upper4) == (2472, 2304, 96)
    block = dict(A3=5*99, B2=5*99, q2_q1_q0=3*99, r2_twice=2*99,
                 q1_r1_at_m0=2*99, carries=2*42)
    wide = sum(block.values())
    # Even granting both carries for free, A3 costs five products and
    # the three outer and two inner GF24 actions remain fixed.
    narrow = 10*99 + floor["minimum"]
    assert wide == 1767 and narrow == 1944
    means = ref["official"]["stage_means"]
    gap = means["converter"]+means["converter_return"]-82307.69
    return dict(one_row_one_direction_old=old, three_levels_both_rows_both_ways=4*old,
                all_cross_both_ways=13200, one_way_two_rows=cross,
                S3_charged_reference=means["converter"]+means["converter_return"],
                S3_gap_T_at_brief_threshold=round(gap, 6)), dict(
        build=False, net_saving=None, eligible=False, full_Q=None, full_T=None,
        title="Leading blocks of #76 only. Analytical tariffs, no gate result.",
        all_blocks_per_row_direction=blocks,
        four_frame_packet_tariff=dict(minimum_preconditioning_output_words=4,
              extra_layer_if_only_field_primitives=168, fixed_actions_without_B_packets=other4,
              minimum_forward=fwd4, optimistic_return_floor=ret4,
              upper_difference_two_rows_both_ways_before_HMR=upper4,
              model="Four A4 products before unmodified 24-qubit source_return. Keep q3*U3, all nine other non-anchor K actions, and the three trace carries separate. No extra cut charge on return. The packet tariff below applies to B3, with four sites."),
        unconstrained_arithmetic=dict(per_row_direction=block, one=wide,
              four=4*wide, optimistic_difference_before_space_and_HMR=4*(old-wide),
              temporary_projection_words_per_row=6,
              Q_if_persist_all_U_for_one_row=865+6*12,
              Q_if_persist_U0_U1_both_rows_through_24q_source_return=865+8*12+24),
        narrow_reduction_model=dict(floor_per_row_direction=narrow,
              floor_four_equally_restricted=4*narrow,
              regression_four_equally_restricted=4*(narrow-old),
              assumptions=["A3 uses five 99-T local products. Hold the three final q actions plus q1,r1 at p=0 fixed.",
                 "B2 contributions use independent public F-linear packets of dimension one or two of the five local B2*eta residues.",
                 "Allow arbitrary public bases. No product sharing between packets or rows. At least one separate mixer priced 42 or 99 according to packet dimension.",
                 "Give both trace corrections for free outside those packets. No charge for erasing intermediates.",
                 "This is not a bound for joint product decompositions, mixing with denominator restoration, or a differently priced chart."]),
        HMR="Unpriced. Measuring U0,U1 before use loses data. Equality of returned words does not settle new phases.",
        official_run=False)


def main():
    witness = {str(b):slot_witness(b) for b in range(2, 8)}
    pre = c_witness()
    floor = packet_floor()
    four = packet_four()
    prefix = prefix_lifetime()
    old, projected = accounting(floor, four)
    print("local ranks",witness["3"]["V_rank"],witness["4"]["V_rank"], "packet minima", floor["minimum"],four["minimum"], flush=True)
    groups = replay()
    ntot = sum(v["S3_out"] for v in groups.values())
    passed = sum(v["S3_in"] for v in groups.values())
    both = 2*ntot
    assert ntot > 100000
    assert all(v["S3_out"]+sum(v["S3_first_failures"].values()) == v["S3_in"] for v in groups.values())
    source_files = [bridge, audit, src/"chart63.py", src/"polarized_gf16_kernels.py",
                    src/"stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py",
                    src/"stack/fixed_input/runs/20261118T033800Z-dqi-block-source/compact_finish.py"]
    confirmed = dict(scope="Words, field ranks and accounting identities only. No HMR or gate simulation.",
        benchmark="Google Quantum VQCC DQI RS[4095,4025,71], Apache-2.0",
        source_sha256={p.relative_to(root).as_posix(): sha(p) for p in source_files},
        results76_sha256=sha(result_path), check_sha256=sha(here/"check.py"),
        basis="0x1053", orientation="Original, no reversal or Frobenius before run_76_batch",
        places=list(d), P0=P[0][:, 0].tolist(), R=R,
        groups=groups, accepted_S1_and_synthesis=passed, accepted_S3=ntot,
        comparisons_per_block={str(i):dict(upper_forward_pairs=i*both, inverse_head_pairs=i*both) for i in range(2, 8)},
        unchanged_equation="D' K = P0^2 N (mod D), deg K < 35",
        inverse_scope="Internal slots to D,N incl. unchanged centre and suffix. No inverse of final Hermite or scan claimed.",
        witness_interfaces=14, witness_basis_columns_each_way=14*16,
        local_V_ranks=witness, local_U4_rank=pre, prefix=prefix,
        packet_certificate_b3=floor, packet_certificate_b4=four, reference=old)
    receipt = {"VERIFIED": confirmed, "PROJECTED": projected}
    handoff = dict(build=False, net_saving=None, name="max_pencil", scope="leading blocks of 2 to 7 frames, focus 3 and 4",
        accepted=ntot, before_S3_failures=103078-passed, S3_failures=passed-ntot,
        checked="Word transfer, inverse to D,N, public multiplier and regular local rank witness",
        barrier_Q_for_unsplit_public_V={s:witness[s]["Q_with_free_trace"] for s in ("3","4")},
        barrier_Q_for_unsplit_public_U4=pre["min_Q"], spare_Q=24,
        projected_b4_ceiling_T=projected["four_frame_packet_tariff"]["upper_difference_two_rows_both_ways_before_HMR"],
        projected_narrow_floor_T_per_row_direction=projected["narrow_reduction_model"]["floor_per_row_direction"],
        old_T_per_row_direction=old["one_row_one_direction_old"], masks_verified=False,
        omitted_carry_detected=sum(v["omitted_carry_detected"] for v in groups.values()),
        note="No build. Gross 672 and 828 T assume wider storage and free cleanup. B4 ceiling only in the separate packet and preconditioning model.")
    for name, obj in (("receipt.json", receipt), ("handoff.json", handoff)):
        (here/name).write_text(json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True,
                                          allow_nan=False)+"\n", encoding="utf-8")
    print(handoff, flush=True)
    print("stats", {k:(v["degree_and_quotient_zeros"]["zero_lc_any_admitted"],v["omitted_carry_detected"]) for k,v in groups.items()})
    print("hashes", sha(here/"receipt.json"), sha(here/"handoff.json"))
    print("blocks", projected["all_blocks_per_row_direction"])
    print("packet extrema", four["envelope"])


if __name__ == "__main__":
    main()
