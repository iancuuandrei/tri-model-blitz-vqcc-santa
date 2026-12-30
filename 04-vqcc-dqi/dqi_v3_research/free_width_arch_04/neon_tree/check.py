# SPDX-License-Identifier: Apache-2.0
"""neon_tree: Scheduling reformulation, DP audit, multi-axis re-pricing, and
word-level algorithm verification on all 103,078 rows at m=18 and m=28.
Run only via: python -I -B ..\\guard.py check.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import four as j

from functools import lru_cache
import hashlib
import json
import math
import time
from chart import vdm, powrow

HERE = Path(__file__).resolve().parent
np, mul, sq, I = j.np, j.mul, j.sq, j.I
ROWS_BASE_EACH = 28725  # 25683 (pivots+high m=18..34) + 3042 (terminal unscale)


# ---------------- 1. Word-level algorithms & fixture verification -----------

def middle_k(x, y, out_len):
    """Return out_len consecutive coefficients [z^(ell-1) .. z^(ell+out_len-2)]
    of x*y where ell=len(y) and len(x)=ell+out_len-1, using N=ell+out_len-1
    GF(4096) field multiplications via transposed Vandermonde interpolation.
    """
    ell = len(y)
    N = ell + out_len - 1
    assert len(x) == N
    r = j.blank(out_len, x.shape[1])
    for p0, row in enumerate(vdm(N)):
        a = np.bitwise_xor.reduce(mul(np.asarray(row, np.int32)[:, None], x), axis=0)
        b = np.bitwise_xor.reduce(mul(np.asarray(powrow(p0, ell)[::-1], np.int32)[:, None], y), axis=0)
        v = mul(a, b)
        pw = powrow(p0, out_len)
        for idx in range(out_len):
            if pw[idx] == 1:
                r[idx] ^= v
            elif pw[idx]:
                r[idx] ^= mul(pw[idx], v)
    return r


def mul_mod_z2(p, q):
    """(p0+p1 z)(q0+q1 z) mod z^2 in 3 products (1 if p0==1 known)."""
    return np.stack((mul(p[0], q[0]), mul(p[0], q[1]) ^ mul(p[1], q[0])))


def div_mod_z2(w, d, unit_lead=False):
    """w / d mod z^2: 1 product if unit_lead (d0==1), else 3 products + 1 inv."""
    if unit_lead:
        y0 = w[0]
        return np.stack((y0, w[1] ^ mul(d[1], y0)))
    inv = I[d[0]]
    y0 = mul(w[0], inv)
    return np.stack((y0, mul(w[1] ^ mul(d[1], y0), inv)))


def inv_series_6(a):
    """1/a mod z^6 in characteristic 2 using r = a * r^2 in 10 products + 1 inv."""
    r0 = I[a[0]]
    h0 = sq(r0)
    r1 = mul(a[1], h0)
    h1 = sq(r1)
    r2 = mul(a[2], h0) ^ mul(a[0], h1)
    h2 = sq(r2)
    r4 = mul(a[4], h0) ^ mul(a[2], h1) ^ mul(a[0], h2)
    h = np.stack((h0, h1, h2))
    odd = middle_k(np.vstack((j.blank(1, a.shape[1]), a[1:6:2])), h, 2)
    return np.stack((r0, r1, r2, odd[0], r4, odd[1]))


def inv_series_8(a):
    """1/a mod z^8 in characteristic 2 using r = a * r^2 in 15 products + 1 inv."""
    r0 = I[a[0]]
    h0 = sq(r0)
    r1 = mul(a[1], h0)
    h1 = sq(r1)
    r2 = mul(a[2], h0) ^ mul(a[0], h1)
    r3 = mul(a[3], h0) ^ mul(a[1], h1)
    h = np.stack((h0, h1, sq(r2), sq(r3)))
    hi = j.blank(4, a.shape[1])
    for p0 in (0, 1):
        hi[p0::2] = middle_k(np.vstack((j.blank(1, a.shape[1]), a[p0:8:2])), h, 2)
    return np.vstack((np.stack((r0, r1, r2, r3)), hi))


def direct3_opt(a, b, unit_d0):
    """Tightened re-ordered direct3 (39 products at m=18, 42 at m=28).
    Inputs: only a=d3[:8], b=d2[:6]. Returns (eta, d0, r[:2], f3, d1, f2, u).
    """
    f3 = j.ratio(a, b)                                # 3 prods + 1 inv
    d1 = a[2:6] ^ middle_k(b[1:6], f3, 4)             # 5 prods (vs 8)
    f2 = j.ratio(b, d1)                               # 3 prods + 1 inv
    if unit_d0:
        d0_1 = b[3] ^ mul(f2[0], d1[3]) ^ mul(f2[1], d1[2])  # 2 prods
        d0 = np.stack((np.ones_like(d0_1), d0_1))
    else:
        d0 = b[2:4] ^ middle_k(d1[1:4], f2, 2)        # 3 prods (vs 4)
    p = mul(f3[0], f2[0])
    q = mul(f3[1], f2[1])
    u = np.stack((p, p ^ q ^ mul(f3[0] ^ f3[1], f2[0] ^ f2[1]), q ^ 1))  # 3 prods
    r = inv_series_8(a)                               # 15 prods + 1 inv (vs 16)
    eta = middle_k(r[4:8], u, 2)                      # 4 prods
    return eta, d0, r[:2], f3, d1, f2, u


def apply3_opt(X, a, d0, eta, r01, unit_d0, back):
    """Forward: a*(X^eta)/d0 mod z^2 (4 prods at m18, 6+1inv at m28).
    Reverse: (d0*X)*(1/a) ^ eta mod z^2 reusing r01 (4 prods m18, 6+0inv m28).
    """
    if back:
        w = np.stack((X[0], X[1] ^ mul(d0[1], X[0]))) if unit_d0 else mul_mod_z2(d0, X)
        return mul_mod_z2(w, r01) ^ eta
    return div_mod_z2(mul_mod_z2(a[:2], X ^ eta), d0, unit_d0)


def mul_mod_z4(p, q):
    """(p0+p1 z+p2 z^2+p3 z^3)(q0+q1 z+q2 z^2+q3 z^3) mod z^4 in 7 products
    via 7-point Vandermonde evaluation/interpolation (exact Winograd rank 2n-1=7).
    """
    assert len(p) == 4 and len(q) == 4
    r = j.blank(4, p.shape[1])
    pts = [powrow(pt, 4) for pt in range(7)]
    vals = []
    for pt in range(7):
        pw = np.asarray(pts[pt], np.int32)[:, None]
        a = np.bitwise_xor.reduce(mul(pw, p), axis=0)
        b = np.bitwise_xor.reduce(mul(pw, q), axis=0)
        vals.append(mul(a, b))
    V = vdm(7)
    for pt in range(7):
        v = vals[pt]
        row = V[pt]
        for idx in range(4):
            c = row[idx]
            if c == 1:
                r[idx] ^= v
            elif c:
                r[idx] ^= mul(c, v)
    return r


def mul_mod_z3(p, q):
    """Truncated product mod z^3 in 5 products via 5-point Vandermonde."""
    assert len(p) == 3 and len(q) == 3
    r = j.blank(3, p.shape[1])
    vals = []
    for pt in range(5):
        pw = np.asarray(powrow(pt, 3), np.int32)[:, None]
        a = np.bitwise_xor.reduce(mul(pw, p), axis=0)
        b = np.bitwise_xor.reduce(mul(pw, q), axis=0)
        vals.append(mul(a, b))
    V = vdm(5)
    for pt in range(5):
        v = vals[pt]
        row = V[pt]
        for idx in range(3):
            c = row[idx]
            if c == 1:
                r[idx] ^= v
            elif c:
                r[idx] ^= mul(c, v)
    return r


def div_mod_z4(w, d, unit_lead=False):
    """Executable w / d mod z^4: 6 products + 0 inv if unit_lead, else 10 products + 1 inv."""
    assert len(w) == 4 and len(d) == 4
    if unit_lead:
        y0 = w[0]
        y1 = w[1] ^ mul(d[1], y0)
        y2 = w[2] ^ mul(d[1], y1) ^ mul(d[2], y0)
        y3 = w[3] ^ mul(d[1], y2) ^ mul(d[2], y1) ^ mul(d[3], y0)
        return np.stack((y0, y1, y2, y3))
    inv = I[d[0]]
    y0 = mul(w[0], inv)
    y1 = mul(w[1] ^ mul(d[1], y0), inv)
    y2 = mul(w[2] ^ mul(d[1], y1) ^ mul(d[2], y0), inv)
    y3 = mul(w[3] ^ mul(d[1], y2) ^ mul(d[2], y1) ^ mul(d[3], y0), inv)
    return np.stack((y0, y1, y2, y3))


def direct2_n4_opt(a8, b6, unit_d0):
    """Direct t=2, n=4 transfer from (a=d2[:8], b=d1[:6]) without H.
    Replaces t=3, n=2 in the balanced 2x2 plan ((m,m+1),(m+2,m+3)).
    Counts (with gauge_tree div / executable div):
      unit_d0=True  (m=18): 3 + 4 + 15 + 5 + 7 + (5 or 6)  = 39 (or 40) products, 2 invs.
      unit_d0=False (m=28): 3 + 5 + 15 + 5 + 7 + (7 or 10) = 42 (or 45) products, 3 invs fwd / 2 rev.
    """
    f2 = j.ratio(a8, b6)                                # 3 prods + 1 inv
    if unit_d0:
        d0_hi = a8[3:6] ^ middle_k(b6[2:6], f2, 3)      # 4 prods (d0[0]=1 known)
        d0 = np.vstack((np.ones_like(d0_hi[:1]), d0_hi))
    else:
        d0 = a8[2:6] ^ middle_k(b6[1:6], f2, 4)         # 5 prods
    r = inv_series_8(a8)                                # 15 prods + 1 inv
    eta = middle_k(r[3:8], f2, 4)                       # 5 prods
    return eta, d0, r[:4], f2


def apply2_n4_opt(X4, a4, d04, eta4, r04, unit_d0, back):
    """Forward: a4*(X4^eta4)/d04 mod z^4 (7 + 6/10 prods).
    Reverse: (d04*X4)*r04 ^ eta4 mod z^4 reusing r04 (5/7 + 7 prods, 0 extra inv).
    """
    if back:
        if unit_d0:
            hi = X4[1:4] ^ mul_mod_z3(d04[1:4], X4[0:3])
            w = np.vstack((X4[:1], hi))
        else:
            w = mul_mod_z4(d04, X4)
        return mul_mod_z4(w, r04) ^ eta4
    return div_mod_z4(mul_mod_z4(a4, X4 ^ eta4), d04, unit_d0)


def direct2_opt(a6, b4, unit_d0):
    """Direct t=2 transfer from (a=d2[:6], b=d1[:4]) without H.
    22 products + 2 invs if unit_d0, else 25 products + 3 invs.
    """
    f2 = j.ratio(a6, b4)                              # 3 prods + 1 inv
    if unit_d0:
        d0_1 = a6[3] ^ mul(f2[0], b4[3]) ^ mul(f2[1], b4[2])  # 2 prods
        d0 = np.stack((np.ones_like(d0_1), d0_1))
    else:
        d0 = a6[2:4] ^ middle_k(b4[1:4], f2, 2)       # 3 prods
    r = inv_series_6(a6)                              # 10 prods + 1 inv
    eta = middle_k(r[3:6], f2, 2)                     # 3 prods
    return eta, d0, r[:2], f2


def verify_fixtures():
    """Verify baseline direct3, tightened direct3_opt, polynomial identities,
    and two-step direct2_opt on ALL 103,078 rows at m=18 and m=28 in cohort order.
    """
    ref_d3 = j.read(j.OLD3 / 'receipts' / 'direct3.json')['VERIFIED']['cohorts']
    cohort_bounds = [('weighted', 0, 102400), ('historical', 102400, 102414), ('directed', 102414, 103078)]
    expected_active = {
        18: {'weighted': 102293, 'historical': 14, 'directed': 185},
        28: {'weighted': 64708, 'historical': 10, 'directed': 145},
    }
    results = {}
    for m in (18, 28):
        unit_d0 = (m == 18)
        per_cohort = {
            name: dict(rows=0, active=0, inactive=0, nonzero_eta=0,
                       h_d3=hashlib.sha256(), h_opt=hashlib.sha256(),
                       h_d2_low=hashlib.sha256(), h_d2_high=hashlib.sha256(),
                       h_d2_n4=hashlib.sha256(), h_d2_n4_unit=hashlib.sha256(),
                       h_full_Y=hashlib.sha256())
            for name, _, _ in cohort_bounds
        }
        total_rows = 0
        for pos, v in j.batches4(m, cohort='all', size=4096):
            width = len(v['active'])
            total_rows += width
            # Split batch cleanly along cohort boundaries to preserve exact order.
            for cname, lo, hi in cohort_bounds:
                s0 = max(pos, lo) - pos
                s1 = min(pos + width, hi) - pos
                if s0 >= s1:
                    continue
                sl = slice(s0, s1)
                act = v['active'][sl]
                a = v['a'][:, sl]
                b = v['b'][:, sl]
                T = v['T'][:, sl]
                Y_ref = v['Y'][:, sl]
                d0_ref = v['d0'][:, sl]
                H_ref = v['H'][:, sl]
                u_ref = v['u'][:, sl]
                f2_ref = v['f2'][:, sl]
                f3_ref = v['f3'][:, sl]
                d1_ref = v['d1'][:, sl]

                st = per_cohort[cname]
                st['rows'] += (s1 - s0)
                ix = np.flatnonzero(act)
                off = np.flatnonzero(~act)
                st['active'] += len(ix)
                st['inactive'] += len(off)

                # Off-branch: Y == T exact identity on arbitrary occupied words.
                if len(off):
                    j.eq(Y_ref[:, off], T[:, off])

                Y_out = T.copy()
                if len(ix):
                    aa, bb, TT, YY = a[:, ix], b[:, ix], T[:, ix], Y_ref[:, ix]
                    # (A) Baseline direct3 reproduction
                    eta_base, d0_base = j.direct(aa, bb, unit_d0)
                    y_base = j.transition(TT, aa, d0_base, eta_base, False)
                    t_base = j.transition(y_base, aa, d0_base, eta_base, True)
                    j.eq(d0_base, d0_ref[:, ix])
                    j.eq(y_base, YY)
                    j.eq(t_base, TT)
                    st['h_d3'].update(j.canonical_bytes(np.vstack((eta_base, d0_base, y_base))))

                    # (B) Tightened re-ordered direct3_opt (39 / 42 products)
                    eta_opt, d0_opt, r01, f3_opt, d1_opt, f2_opt, u_opt = direct3_opt(aa, bb, unit_d0)
                    j.eq(f3_opt, f3_ref[:, ix])
                    j.eq(d1_opt, d1_ref[:, ix])
                    j.eq(f2_opt, f2_ref[:, ix])
                    j.eq(d0_opt, d0_ref[:, ix])
                    j.eq(u_opt, u_ref[:, ix])
                    j.eq(eta_opt, eta_base)
                    y_opt = apply3_opt(TT, aa, d0_opt, eta_opt, r01, unit_d0, False)
                    t_opt = apply3_opt(y_opt, aa, d0_opt, eta_opt, r01, unit_d0, True)
                    j.eq(y_opt, YY)
                    j.eq(t_opt, TT)
                    st['nonzero_eta'] += j.pop(eta_opt.any(axis=0))
                    st['h_opt'].update(j.canonical_bytes(np.vstack((eta_opt, d0_opt, y_opt))))
                    Y_out[:, ix] = y_opt

                    # (C) Continuant polynomial elimination identities mod z^6:
                    #     f2*a + u*b == z^4 * d0 (mod z^6)
                    #     a == u*d1 + z^2 * f3 * d0 (mod z^6)
                    lhs_elim = j.prod(f2_opt, aa[:6])[:6] ^ j.prod(u_opt, bb[:6])[:6]
                    j.eq(lhs_elim[:4], j.blank(4, len(ix)))
                    j.eq(lhs_elim[4:6], d0_opt)
                    rhs_a = j.prod(u_opt, d1_opt)[:4] ^ j.sh(j.prod(f3_opt, d0_opt)[:2], 2)
                    j.eq(rhs_a, aa[:4])

                    # (D) t=2 direct2_opt on low sub-transfer m -> m+2:
                    #     input T = H[4:6], output Y_2 = e2[0:2] = 1/a mod z^2 = r01!
                    eta2_l, d0_2l, rb01, f2_2l = direct2_opt(bb[:6], d1_opt[:4], unit_d0)
                    j.eq(f2_2l, f2_opt)
                    j.eq(d0_2l, d0_opt)
                    y2_l = apply3_opt(H_ref[4:6, ix], bb[:2], d0_2l, eta2_l, rb01, unit_d0, False)
                    t2_l = apply3_opt(y2_l, bb[:2], d0_2l, eta2_l, rb01, unit_d0, True)
                    j.eq(y2_l, r01)
                    j.eq(t2_l, H_ref[4:6, ix])
                    st['h_d2_low'].update(j.canonical_bytes(np.vstack((eta2_l, d0_2l, y2_l))))

                    # (E) t=2 direct2_opt on high sub-transfer (m+1) -> (m+3):
                    #     a*e1 + f3 == z^4 * d1 * Y (mod z^6)
                    eta2_h, d1_2h, ra01, f3_2h = direct2_opt(aa[:6], bb[:4], False)
                    j.eq(f3_2h, f3_opt)
                    j.eq(d1_2h, d1_opt[:2])
                    j.eq(ra01, r01)
                    t_mid = apply3_opt(YY, aa[:2], d1_2h, eta2_h, ra01, False, True)
                    y2_h = apply3_opt(t_mid, aa[:2], d1_2h, eta2_h, ra01, False, False)
                    j.eq(y2_h, YY)
                    # Independent check: H1 = f3/a mod z^4, a*(H1 + z^4 t_mid) + f3 == z^4 d1*Y mod z^6
                    H1 = j.ag.solve(np.vstack((f3_opt, j.blank(2, len(ix)))), aa[:4], 4)
                    e1_full = np.vstack((H1, t_mid))
                    lhs_e1 = j.prod(aa[:6], e1_full)[:6]
                    lhs_e1[:2] ^= f3_opt
                    j.eq(lhs_e1[:4], j.blank(4, len(ix)))
                    j.eq(lhs_e1[4:6], mul_mod_z2(d1_2h, YY))
                    st['h_d2_high'].update(j.canonical_bytes(np.vstack((eta2_h, d1_2h, t_mid))))

                    # (F) t=2, n=4 direct2_n4_opt (the balanced 2x2 plan kernel!)
                    #     a=d3[:8] and b=d2[:6] are the exact untruncated inputs for (m+1)->(m+3).
                    eta_n4, d1_n4, ra04, f3_n4 = direct2_n4_opt(aa, bb, False)
                    j.eq(f3_n4, f3_opt)
                    j.eq(d1_n4, d1_opt)
                    j.eq(eta_n4[:2], eta2_h)
                    # Build 4-word input T4 = [t_mid (real e1[4:6]), occupied deterministic words]
                    T4 = np.vstack((t_mid, TT ^ 0x5A5))
                    Y4 = apply2_n4_opt(T4, aa[:4], d1_n4, eta_n4, ra04, False, False)
                    T4_back = apply2_n4_opt(Y4, aa[:4], d1_n4, eta_n4, ra04, False, True)
                    j.eq(Y4[:2], YY)
                    j.eq(T4_back, T4)
                    # Exact degree-8 identity: a[:8]*(H1 + z^4*T4) + f3 == z^4*d1[:4]*Y4 (mod z^8)
                    lhs8 = j.prod(aa, np.vstack((H1, T4)))[:8]
                    lhs8[:2] ^= f3_n4
                    j.eq(lhs8[:4], j.blank(4, len(ix)))
                    j.eq(lhs8[4:8], mul_mod_z4(d1_n4, Y4))
                    st['h_d2_n4'].update(j.canonical_bytes(np.vstack((eta_n4, d1_n4, Y4))))

                    # Also verify unit_d0=True (39/40-product) path by rescaling (a,b) by 1/d1[0]
                    sc = I[d1_opt[0]]
                    aa_u = mul(aa, sc)
                    bb_u = mul(bb, sc)
                    eta_u, d1_u, ru04, f3_u = direct2_n4_opt(aa_u, bb_u, True)
                    j.eq(d1_u, mul(d1_opt, sc))
                    j.eq(d1_u[0], np.ones_like(sc))
                    Y4_u = apply2_n4_opt(T4, aa_u[:4], d1_u, eta_u, ru04, True, False)
                    T4_u_back = apply2_n4_opt(Y4_u, aa_u[:4], d1_u, eta_u, ru04, True, True)
                    j.eq(T4_u_back, T4)
                    H1_u = j.ag.solve(np.vstack((f3_u, j.blank(2, len(ix)))), aa_u[:4], 4)
                    lhs8_u = j.prod(aa_u, np.vstack((H1_u, T4)))[:8]
                    lhs8_u[:2] ^= f3_u
                    j.eq(lhs8_u[:4], j.blank(4, len(ix)))
                    j.eq(lhs8_u[4:8], mul_mod_z4(d1_u, Y4_u))
                    st['h_d2_n4_unit'].update(j.canonical_bytes(np.vstack((eta_u, d1_u, Y4_u))))

                j.eq(Y_out, Y_ref)
                st['h_full_Y'].update(j.canonical_bytes(Y_out))

        assert total_rows == 103078
        site_summary = {}
        for cname, lo, hi in cohort_bounds:
            st = per_cohort[cname]
            assert st['rows'] == hi - lo
            assert st['active'] == expected_active[m][cname]
            d3_hex = st['h_d3'].hexdigest()
            opt_hex = st['h_opt'].hexdigest()
            assert d3_hex == opt_hex
            assert d3_hex == ref_d3[cname]['digests'][str(m)]
            site_summary[cname] = dict(
                rows=st['rows'], active=st['active'], inactive=st['inactive'],
                nonzero_eta=st['nonzero_eta'],
                direct3_sha=d3_hex, direct3_opt_sha=opt_hex,
                direct2_low_sha=st['h_d2_low'].hexdigest(),
                direct2_high_sha=st['h_d2_high'].hexdigest(),
                direct2_n4_sha=st['h_d2_n4'].hexdigest(),
                direct2_n4_unit_sha=st['h_d2_n4_unit'].hexdigest(),
                full_Y_sha=st['h_full_Y'].hexdigest(),
            )
        results[str(m)] = site_summary
        print(f"VERIFIED site m={m} all 103078 rows", {k: v['active'] for k, v in site_summary.items()}, flush=True)
    return results


# ---------------- 2. Exact DP models & general direct_t costing -------------

def immediate(i, b, m0=18):
    """Measured single-step (t=1) left-child gate family from retree.py / cascade.py."""
    n = 2 * (b - i - 1)
    assert n >= 2
    cross = j.ag.crossings(n)
    if i == m0:
        return 33 + 12 + 42 * n + 108 * cross + 42 * (min(n, i + 1) + 1)
    return 2 * (126 + 42 * n + 54 * cross) + 42 * (min(n, i + 1) + 2)


def pair_ideal(i, k, b, m0=18):
    """Out-of-place bilinear rank tariff from gauge_tree.py (free H and d_i)."""
    n = 2 * (b - k)
    numerator = n + min(k, 2 * (b - i) - 1)
    denominator = j.tri(n, i) if i == m0 else n + min(i, n - 1)
    return numerator + denominator


def inplace_core_T(i, n, m0=18, fused_a_pivot=False):
    """Measured in-place triangular cost of T -> a*T/d_i mod z^n ONLY,
    granting H, K (or eta), and d_i 100% free of charge.
    """
    cross = j.ag.crossings(n)
    mul_a = (45 if fused_a_pivot else 126) + 42 * n + 54 * cross
    div_d = (54 * cross) if i == m0 else (126 + 42 * n + 54 * cross)
    return mul_a + div_d


@lru_cache(None)
def inv_series_products(L, deg_a):
    """Minimum GF(4096) field multiplications for 1/a mod z^L via characteristic-2
    Frobenius identity r = a * r^2 with deg(a) <= deg_a (0 products for L<=1).
    """
    if L <= 1:
        return 0
    if L == 2:
        return 1 if deg_a >= 1 else 0
    best = math.inf
    lo_m = (L + 1) // 2
    for m in range(lo_m, L):
        cost = inv_series_products(m, deg_a)
        for parity in (0, 1):
            idxs = [idx for idx in range(m, L) if idx % 2 == parity]
            if not idxs:
                continue
            if len(idxs) == 1:
                idx = idxs[0]
                cost += sum(1 for jj in range(idx // 2 + 1) if idx - 2 * jj <= deg_a)
            else:
                j_max = idxs[-1] // 2
                j_min = max(0, (idxs[0] - deg_a + 1) // 2)
                ell = max(0, j_max - j_min + 1)
                cost += (ell + len(idxs) - 1) if ell > 0 else 0
        if cost < best:
            best = cost
    return best


def direct_t_breakdown(i, k, b, m0=18, opt=True):
    """Exact word-level product and reciprocal breakdown for a direct t=k-i >= 2
    nonlinear transfer updating n=2(b-k) words without materializing H.
    """
    t = k - i
    n = 2 * (b - k)
    assert t >= 2 and n >= 2
    unit_d0 = (i == m0)
    ratios = 3 * (t - 1)
    # Backward row lengths L_0 (for d_i) .. L_{t-2} (for d_{k-2})
    L = [min(i + 1, n)]
    for r in range(1, t - 1):
        L.append(min(i + r + 1, max(2, L[-1] + 2)))
    rows_prod = 0
    for r, lr in enumerate(L):
        out = max(0, lr - 1) if (r == 0 and unit_d0) else lr
        if out > 0:
            rows_prod += (out + 1) if opt else (2 * out)
    u_prod = t * (t + 1) // 2 - 3
    if not opt and t == 3 and n == 2:
        r_series = 16  # literal direct3.py used 6 for r0..3 + 10 for r4..7
    else:
        r_series = inv_series_products(2 * t + n, k)
    eta_prod = t + n - 1
    mul_a = n + min(k, n - 1)
    div_d = j.tri(n, i) if unit_d0 else (n + min(i, n - 1))
    peel_total = ratios + rows_prod + u_prod
    eta_total = r_series + eta_prod
    apply_total = mul_a + div_d
    total_products = peel_total + eta_total + apply_total
    recip_fwd = (t - 1) + 1 + (0 if unit_d0 else 1)
    recip_rev = (t - 1) + 1  # reverse reuses 1/a mod z^2
    return dict(
        i=i, k=k, b=b, t=t, n=n,
        ratios=ratios, rows=rows_prod, u=u_prod,
        r_series=r_series, eta=eta_prod,
        mul_a=mul_a, div_d=div_d,
        peel_products=peel_total, eta_products=eta_total, apply_products=apply_total,
        products=total_products,
        reciprocals_fwd=recip_fwd, reciprocals_rev=recip_rev,
    )


def rank_grant(i, k, b, q, ranks_tab, m0=18):
    """Exact serial.py rank deficit max(0, H_all + extra_D_prefix[n] - q)."""
    if k == i + 1:
        return 0
    n = min(i + 1, 2 * (b - k))
    if m0 == 18 and (i, k) in ranks_tab:
        w = ranks_tab[i, k]
        return max(0, w['H_all'] + w['extra_D_prefix'][n] - q)
    # Analytic exact formula verified to match serial.json on all 136 pairs:
    # H_all = 852 + 24*(k-i) - 12*[k==m0+1], extra_D = 12*(n - [i==m0])
    h_all = 852 + 24 * (k - i) - (12 if k == m0 + 1 else 0)
    extra_d = 12 * max(0, n - (1 if i == m0 else 0))
    return max(0, h_all + extra_d - q)


def row_base_T_each(m0=18):
    """Exact sum of pivot (147 T) + high_gate for m=m0..34 plus terminal unscale (3042 T)."""
    init = 42 * (m0 + 1) + 66 + 147
    rest = sum(42 * (m + 1) + 240 + 147 for m in range(m0 + 1, 35))
    return init + rest + 3042


def solve_tree_dp(node_cost_fn, m0=18, end=35, q=889, fixed_root=None,
                  allowed_t=None, base_rows_each=None):
    """Exact interval DP over all ordered binary trees on [m0, end].
    node_cost_fn(i, k, b) returns (cost_T_each, tag_str) or None if forbidden.
    """
    if base_rows_each is None:
        base_rows_each = row_base_T_each(m0)
    dp = {(i, i + 1): (0, [], 1) for i in range(m0, end)}
    for length in range(2, end - m0 + 1):
        for i in range(m0, end - length + 1):
            b = i + length
            is_root = (i == m0 and b == end)
            ks = [fixed_root] if (is_root and fixed_root is not None) else range(i + 1, b)
            options = []
            for k in ks:
                if allowed_t is not None and (k - i) not in allowed_t:
                    continue
                if (i, k) not in dp or (k, b) not in dp:
                    continue
                res = node_cost_fn(i, k, b)
                if res is None:
                    continue
                c_node, tag = res
                a, sa, na = dp[i, k]
                c, sc, nc = dp[k, b]
                options.append((a + c + c_node, sa + [(i, k, b, k - i, 2 * (b - k), c_node, tag)] + sc, na * nc))
            if options:
                best = min(options, key=lambda x: (x[0], x[1]))
                dp[i, b] = (best[0], best[1], sum(o[2] for o in options))
    if (m0, end) not in dp:
        return None
    fee, tree, forms = dp[m0, end]
    T_both = 2 * (base_rows_each + fee)
    t_hist = {}
    for _, _, _, t, _, _, _ in tree:
        t_hist[str(t)] = t_hist.get(str(t), 0) + 1
    out = dict(
        q=q, m0=m0, forms=forms, transfer_T_each=fee, T_both=T_both,
        t_counts=dict(sorted(t_hist.items(), key=lambda kv: int(kv[0]))),
        t3_nodes=[(i, k, b, c) for i, k, b, t, n, c, _ in tree if t == 3],
        root_node=[(i, k, b, t, n, c) for i, k, b, t, n, c, _ in tree if i == m0 and b == end][0],
        tree=tree,
    )
    if m0 == 18:
        out['B'] = j.whole3(T_both, q)
        out['room_300_T'] = j.budget3(q, 300) - T_both
    return out


# ---------------- 3. Complete audit, re-pricing & obstruction suite ---------

def run_scheduling_analysis():
    serial_v = j.read(j.OLD3 / 'receipts' / 'serial.json')['VERIFIED']
    retree_p = j.read(j.OLD3 / 'receipts' / 'retree.json')['PROJECTED']
    ranks_tab = {(r['i'], r['k']): r for r in serial_v['ranks']}

    # Verify analytic rank formula matches all 136 verified pairs in serial.json.
    for (i, k), r in ranks_tab.items():
        for n in range(len(r['extra_D_prefix'])):
            h_calc = 852 + 24 * (k - i) - (12 if k == 19 else 0)
            d_calc = 0 if k == i + 1 else 12 * max(0, n - (1 if i == 18 else 0))
            assert h_calc == r['H_all'] and d_calc == r['extra_D_prefix'][n], (i, k, n)

    # Verify exact direct_t specialization matches direct3.py and direct2_opt.
    assert direct_t_breakdown(18, 21, 22, opt=False)['products'] == 43
    assert direct_t_breakdown(28, 31, 32, opt=False)['products'] == 47
    assert direct_t_breakdown(18, 21, 22, opt=True)['products'] == 39
    assert direct_t_breakdown(28, 31, 32, opt=True)['products'] == 42
    assert direct_t_breakdown(18, 20, 21, opt=True)['products'] == 22
    assert direct_t_breakdown(28, 30, 31, opt=True)['products'] == 25
    assert row_base_T_each(18) == ROWS_BASE_EACH

    # Cost function factory
    def make_cost(model, q=889, m0=18, t3_extra=0, t3_scale=1.0, share_t1_u=False):
        def fn(i, k, b):
            t = k - i
            n = 2 * (b - k)
            if t == 1:
                c = immediate(i, b, m0)
                if share_t1_u and i > m0:
                    c -= 114  # sharing u=c/d_i[0] between high_gate and division (needs q>=901)
                return c, 'measured_t1'
            retree_c = pair_ideal(i, k, b, m0) * 42 + rank_grant(i, k, b, q, ranks_tab, m0)
            if model == 'retree_unroll1':
                return retree_c, 'inaccessible_retree'
            if model == 'retree_unroll2':
                if t == 2:
                    return None
                return retree_c + (t3_extra if t == 3 else 0), 'inaccessible_retree'
            if model == 'retree_unroll3':
                if t in (2, 3):
                    return None
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct3_literal':
                if t == 2:
                    return None
                if t == 3:
                    return 42 * direct_t_breakdown(i, k, b, m0, opt=False)['products'], 'direct3_literal'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct3_opt':
                if t == 2:
                    return None
                if t == 3:
                    return 42 * direct_t_breakdown(i, k, b, m0, opt=True)['products'], 'direct3_opt'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct3_step3shared':
                if t == 2:
                    return None
                if t == 3:
                    # Hypothetical free f3 and d1 (uncomputation & width ignored!)
                    d = direct_t_breakdown(i, k, b, m0, opt=True)
                    saved = 3 + (min(i + 2, max(2, min(i + 1, n) + 2)) + 1)
                    return 42 * (d['products'] - saved), 'direct3_step3shared_hyp'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_literal':
                if t in (2, 3):
                    return 42 * direct_t_breakdown(i, k, b, m0, opt=False)['products'], f'direct{t}_lit'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_opt':
                if t in (2, 3):
                    return 42 * direct_t_breakdown(i, k, b, m0, opt=True)['products'], f'direct{t}_opt'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_exec':
                if t in (2, 3):
                    d = direct_t_breakdown(i, k, b, m0, opt=True)
                    exec_div = (n * (n - 1) // 2) if i == m0 else (n * (n + 1) // 2)
                    prods = d['products'] - d['div_d'] + exec_div
                    return 42 * prods, f'direct{t}_exec'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_opt_recip':
                if t in (2, 3):
                    d = direct_t_breakdown(i, k, b, m0, opt=True)
                    recip_avg = 51 * (d['reciprocals_fwd'] + d['reciprocals_rev'])
                    return 42 * d['products'] + recip_avg, f'direct{t}_recip'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_opt_inplace':
                if t in (2, 3):
                    d = direct_t_breakdown(i, k, b, m0, opt=True)
                    c = 42 * (d['peel_products'] + d['eta_products']) + 102 * (t - 1) + inplace_core_T(i, n, m0, False)
                    return c, f'direct{t}_inplace'
                return retree_c, 'inaccessible_retree'
            if model == 'selective_direct2_and_3_plus_inplace_t4':
                if t in (2, 3):
                    return 42 * direct_t_breakdown(i, k, b, m0, opt=True)['products'], f'direct{t}_opt'
                return max(retree_c, inplace_core_T(i, n, m0, False)), 'inplace_floor'
            if model == 'selective_t3_scaled':
                if t == 2:
                    return None
                if t == 3:
                    p = direct_t_breakdown(i, k, b, m0, opt=False)['products']
                    return int(round(42 * p * t3_scale)), 'direct3_scaled'
                return retree_c, 'inaccessible_retree'
            if model == 'inplace_floor_unroll2':
                if t == 2:
                    return None
                return max(retree_c, inplace_core_T(i, n, m0, False)), 'inplace_floor'
            if model == 'inplace_floor_all_t':
                return max(retree_c, inplace_core_T(i, n, m0, False)), 'inplace_floor'
            if model == 'inplace_floor_fused_all_t':
                return max(retree_c, inplace_core_T(i, n, m0, True)), 'inplace_floor_fused'
            if model == 'direct_all_opt_products':
                return 42 * direct_t_breakdown(i, k, b, m0, opt=True)['products'], f'direct{t}_opt'
            if model == 'direct_all_opt_no_t2':
                if t == 2:
                    return None
                return 42 * direct_t_breakdown(i, k, b, m0, opt=True)['products'], f'direct{t}_opt'
            if model == 'direct_all_literal_products':
                return 42 * direct_t_breakdown(i, k, b, m0, opt=False)['products'], f'direct{t}_lit'
            if model == 'direct_all_opt_with_recip':
                d = direct_t_breakdown(i, k, b, m0, opt=True)
                # Symmetric average of forward/return reciprocals at 102 T unmasked
                recip_avg = 51 * (d['reciprocals_fwd'] + d['reciprocals_rev'])
                return 42 * d['products'] + recip_avg, f'direct{t}_recip'
            if model == 'direct_all_opt_with_inplace':
                d = direct_t_breakdown(i, k, b, m0, opt=True)
                # Replace out-of-place apply by measured inplace_core + peeling reciprocals
                c = 42 * (d['peel_products'] + d['eta_products']) + 102 * (t - 1) + inplace_core_T(i, n, m0, False)
                return c, f'direct{t}_inplace'
            if model == 'oracle_free_peel_u_d':
                # Ultra-optimistic lower bound: f_j, d_j, u_t all FREE! Only 1/a + eta + apply!
                d = direct_t_breakdown(i, k, b, m0, opt=True)
                return 42 * (d['eta_products'] + d['apply_products']), f'oracle_eta{t}'
            raise ValueError(model)
        return fn

    # --- A. Reproduce retree.py exact reference numbers ---
    r_u1 = solve_tree_dp(make_cost('retree_unroll1'))
    r_u2 = solve_tree_dp(make_cost('retree_unroll2'))
    r_u3 = solve_tree_dp(make_cost('retree_unroll3'))
    assert r_u1['T_both'] == retree_p['screens']['separate_H_D']['T'] == 83566
    assert r_u2['T_both'] == retree_p['forced_unit_screen_889']['2']['separate_H_D']['T'] == 88022
    assert r_u3['T_both'] == retree_p['forced_unit_screen_889']['3']['separate_H_D']['T'] == 93030
    assert r_u2['T_both'] - 2 * (467 + 563) == 85962
    assert abs(j.room4(889, 300) - (j.budget3(889, 300) - 85962)) < 1e-9

    # --- B. Forensic audit of every node in the 88,022 T reference tree ---
    ref_audit = []
    sum_retree = 0
    sum_inplace_floor_on_ref = 0
    sum_direct_opt_on_ref = 0
    sum_direct_lit_on_ref = 0
    for i, k, b, t, n, c_retree, _ in r_u2['tree']:
        sum_retree += c_retree
        if t == 1:
            row = dict(
                node=[i, k, b], t=t, n=n, status='MEASURED_FAMILY',
                retree_T=c_retree, inplace_core_T=c_retree,
                rank_deficit_bits=0, direct_lit_products=None, direct_opt_products=None,
                direct_opt_T=c_retree, inplace_delta_T=0,
            )
            sum_inplace_floor_on_ref += c_retree
            sum_direct_opt_on_ref += c_retree
            sum_direct_lit_on_ref += c_retree
        else:
            ic = inplace_core_T(i, n, 18, False)
            ic_fused = inplace_core_T(i, n, 18, True)
            dl = direct_t_breakdown(i, k, b, 18, opt=False)
            do = direct_t_breakdown(i, k, b, 18, opt=True)
            rg = rank_grant(i, k, b, 889, ranks_tab, 18)
            row = dict(
                node=[i, k, b], t=t, n=n, status='INACCESSIBLE_PROJECTION',
                retree_base_T=pair_ideal(i, k, b) * 42,
                rank_deficit_bits=rg,
                retree_T=c_retree,
                inplace_core_T=ic,
                inplace_core_fused_T=ic_fused,
                inplace_delta_T=max(0, ic - c_retree),
                direct_lit_products=dl['products'],
                direct_opt_products=do['products'],
                direct_opt_T=42 * do['products'],
                direct_opt_recip_fwd=do['reciprocals_fwd'],
                direct_opt_peel_products=do['peel_products'],
                direct_opt_eta_products=do['eta_products'],
                direct_opt_apply_products=do['apply_products'],
            )
            sum_inplace_floor_on_ref += max(c_retree, ic)
            sum_direct_opt_on_ref += 42 * do['products']
            sum_direct_lit_on_ref += 42 * dl['products']
        ref_audit.append(row)

    ref_tree_repricing = dict(
        retree_T_both=2 * (ROWS_BASE_EACH + sum_retree),
        inplace_floor_on_fixed_ref_T_both=2 * (ROWS_BASE_EACH + sum_inplace_floor_on_ref),
        inplace_floor_on_fixed_ref_B=j.whole3(2 * (ROWS_BASE_EACH + sum_inplace_floor_on_ref), 889),
        direct_opt_on_fixed_ref_T_both=2 * (ROWS_BASE_EACH + sum_direct_opt_on_ref),
        direct_opt_on_fixed_ref_B=j.whole3(2 * (ROWS_BASE_EACH + sum_direct_opt_on_ref), 889),
        direct_lit_on_fixed_ref_T_both=2 * (ROWS_BASE_EACH + sum_direct_lit_on_ref),
        direct_lit_on_fixed_ref_B=j.whole3(2 * (ROWS_BASE_EACH + sum_direct_lit_on_ref), 889),
        root_cut_18_28_35_retree_T_each=3173,
        root_cut_18_28_35_inplace_core_T_each=inplace_core_T(18, 14, 18, False),
        root_cut_18_28_35_inplace_delta_both=2 * (inplace_core_T(18, 14, 18, False) - 3173),
    )

    # --- C. Full ladder of 35,357,670-tree DP models at q=889 ---
    model_names = [
        'retree_unroll1', 'retree_unroll2', 'retree_unroll3',
        'selective_direct3_literal', 'selective_direct3_opt',
        'selective_direct3_step3shared', 'selective_direct2_and_3_literal',
        'selective_direct2_and_3_opt', 'selective_direct2_and_3_exec',
        'selective_direct2_and_3_opt_recip', 'selective_direct2_and_3_opt_inplace',
        'selective_direct2_and_3_plus_inplace_t4',
        'inplace_floor_unroll2', 'inplace_floor_all_t', 'inplace_floor_fused_all_t',
        'oracle_free_peel_u_d',
        'direct_all_opt_products', 'direct_all_opt_no_t2',
        'direct_all_literal_products', 'direct_all_opt_with_recip',
        'direct_all_opt_with_inplace',
    ]
    ladder = {}
    for mname in model_names:
        res = solve_tree_dp(make_cost(mname))
        ladder[mname] = {k: v for k, v in res.items() if k != 'tree'}
        ladder[mname]['tree_compact'] = [[i, k, b, c, tag] for i, k, b, _, _, c, tag in res['tree']]
        print(f"MODEL {mname:30s} T={res['T_both']:7d} B={res['B']:8.4f} room300={res['room_300_T']:+9.2f} t_counts={res['t_counts']} root={res['root_node'][:3]}", flush=True)

    # --- D. Exact threshold / phase-transition sweep for t=3 surcharge in retree ---
    # Find where the optimal tree switches from 2 t3 sites -> 1 t3 site -> 0 t3 sites!
    t3_phase = []
    prev_sig = None
    for extra in range(0, 2601):
        res = solve_tree_dp(make_cost('retree_unroll2', t3_extra=extra))
        sig = (len(res['t3_nodes']), tuple((x[0], x[1], x[2]) for x in res['t3_nodes']), res['root_node'][1])
        if sig != prev_sig or extra in (0, 709, 710, 1339, 2500):
            t3_phase.append(dict(
                extra_T_each=extra, T_both=res['T_both'], B=res['B'],
                room_300_T=res['room_300_T'], num_t3=len(res['t3_nodes']),
                t3_sites=[[x[0], x[1], x[2]] for x in res['t3_nodes']],
                root_k=res['root_node'][1],
            ))
            prev_sig = sig

    # Exact product threshold on uniform t=3 product budget P3_each (same at m=18,28 or 4-prod delta)
    # Using retree for t>=4, what max fraction of direct3 literal products stays <300 B?
    lo, hi = 0, 10000
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        r = solve_tree_dp(make_cost('selective_t3_scaled', t3_scale=mid / 10000.0))
        if r['room_300_T'] > 0:
            lo = mid
        else:
            hi = mid
    t3_scale_threshold = dict(
        max_fraction_pass=lo / 10000.0,
        pass_res={k: v for k, v in solve_tree_dp(make_cost('selective_t3_scaled', t3_scale=lo / 10000.0)).items() if k != 'tree'},
        fail_res={k: v for k, v in solve_tree_dp(make_cost('selective_t3_scaled', t3_scale=hi / 10000.0)).items() if k != 'tree'},
    )

    # --- E. Axis 1: Root cut k_root in 19..34 ---
    root_cut_table = []
    for k_root in range(19, 35):
        row = dict(k_root=k_root)
        for tag, mname in [('retree_u2', 'retree_unroll2'),
                           ('sel_d3_lit', 'selective_direct3_literal'),
                           ('sel_d3_opt', 'selective_direct3_opt'),
                           ('inplace_u2', 'inplace_floor_unroll2'),
                           ('direct_all_opt', 'direct_all_opt_products')]:
            r = solve_tree_dp(make_cost(mname), fixed_root=k_root)
            if r is None:
                row[tag] = None
            else:
                row[tag] = dict(T_both=r['T_both'], B=r['B'], room_300_T=r['room_300_T'],
                                num_t3=len(r['t3_nodes']), t_counts=r['t_counts'])
        root_cut_table.append(row)

    # --- F. Axis 2: Left horizon variations ---
    # (F1) Capped maximum left jump H_max = 1..16 (forbidding t > H_max)
    left_horizon_max = []
    for hmax in range(1, 17):
        allowed = set(range(1, hmax + 1))
        allowed_no2 = allowed - {2}
        row = dict(H_max=hmax)
        for tag, mname, aset in [
            ('retree_all_t', 'retree_unroll1', allowed),
            ('retree_no_t2', 'retree_unroll2', allowed_no2),
            ('inplace_all_t', 'inplace_floor_all_t', allowed),
            ('direct_all_opt', 'direct_all_opt_products', allowed),
            ('direct_opt_no_t2', 'direct_all_opt_no_t2', allowed_no2),
            ('direct_opt_recip', 'direct_all_opt_with_recip', allowed),
        ]:
            r = solve_tree_dp(make_cost(mname), allowed_t=aset)
            row[tag] = None if r is None else dict(
                T_both=r['T_both'], B=r['B'], room_300_T=r['room_300_T'],
                forms=r['forms'], t_counts=r['t_counts'], root_k=r['root_node'][1],
            )
        left_horizon_max.append(row)

    # (F2) Selective jump-set subsets (explicitly testing avoiding t=3 or t=2,3)
    jump_subsets = {
        't1_only': {1},
        't1_t2': {1, 2},
        't1_t3': {1, 3},
        't1_t2_t3': {1, 2, 3},
        't1_t4plus_no_t2_t3': {1} | set(range(4, 17)),
        't1_t2_t4plus_no_t3': {1, 2} | set(range(4, 17)),
        'all_t': set(range(1, 17)),
    }
    jump_subset_table = {}
    for sname, aset in jump_subsets.items():
        jump_subset_table[sname] = {}
        for tag, mname in [('retree', 'retree_unroll1'),
                           ('sel_d2_d3', 'selective_direct2_and_3_opt'),
                           ('inplace', 'inplace_floor_all_t'),
                           ('direct_opt', 'direct_all_opt_products'),
                           ('direct_recip', 'direct_all_opt_with_recip')]:
            r = solve_tree_dp(make_cost(mname), allowed_t=aset)
            jump_subset_table[sname][tag] = None if r is None else dict(
                T_both=r['T_both'], B=r['B'], room_300_T=r['room_300_T'],
                forms=r['forms'], t_counts=r['t_counts'],
            )

    # (F3) Varying global left-right split boundary m0 in 14..22 (counterfactual projection)
    # Note: left_T(m0) = 84*optimistic_dp(m0, b=4, req=4)[0] + 176*m0;
    # E formation scales as 84*(69 - m0) (exact 4284 at m0=18); root_other = 28392 held fixed.
    global_m0_table = []
    b_q, res_q = divmod(889 - 840, 12)
    req_q = (43 - res_q + 11) // 12
    for m0 in range(14, 23):
        left_T = 84 * j.optimistic_dp(m0, b_q, req_q)[0] + 176 * m0
        e_form_T = 84 * (69 - m0)
        root_fixed = 28392
        row = dict(m0=m0, left_T=left_T, e_form_T=e_form_T, right_rows_base_both=2 * row_base_T_each(m0))
        for tag, mname in [('retree_u2', 'retree_unroll2'),
                           ('sel_d3_opt', 'selective_direct3_opt'),
                           ('inplace_u2', 'inplace_floor_unroll2'),
                           ('direct_all_opt', 'direct_all_opt_products')]:
            r = solve_tree_dp(make_cost(mname, q=889, m0=m0), m0=m0, end=35, q=889)
            total_whole_T = left_T + root_fixed + e_form_T + j.COST + j.S3 + r['T_both']
            whole_B = j.score(889, total_whole_T)
            row[tag] = dict(right_T_both=r['T_both'], whole_B=whole_B,
                            margin_300_T=300e9 / j.R0 / 889**2 - total_whole_T,
                            num_t3=len(r['t3_nodes']), root_k=r['root_node'][1], t_counts=r['t_counts'])
        global_m0_table.append(row)

    # Verify exact m0=18 agreement with whole3/budget3
    m18_row = [r for r in global_m0_table if r['m0'] == 18][0]
    assert abs(m18_row['retree_u2']['whole_B'] - r_u2['B']) < 1e-10

    # --- G. Axis 3: Capacity q in 889..1150 (including width-enabled sharing!) ---
    cap_best = {}
    cap_grid = []
    key_qs = (889, 890, 900, 901, 912, 913, 924, 925, 936, 937, 948, 960, 973, 1008, 1050, 1150)
    for mname in ('retree_unroll2', 'selective_direct3_literal', 'selective_direct3_opt',
                  'inplace_floor_unroll2', 'direct_all_opt_products', 'direct_all_opt_with_inplace'):
        best_q = None
        for q in range(889, 1151):
            # At q>=901 (+1 word), grant u-sharing (-114 T on i>18 t=1) in a separate check too
            r = solve_tree_dp(make_cost(mname, q=q), q=q)
            if best_q is None or r['B'] < best_q['B']:
                best_q = dict(q=q, T_both=r['T_both'], B=r['B'], room_300_T=r['room_300_T'], t_counts=r['t_counts'])
        cap_best[mname] = best_q

    # Explicit width-enabled sharing vs q^2 penalty table
    for q in key_qs:
        b_avail = j.budget3(q, 300)
        pen = j.budget3(889, 300) - b_avail
        r_u2_q = solve_tree_dp(make_cost('retree_unroll2', q=q), q=q)
        r_s3_q = solve_tree_dp(make_cost('selective_direct3_opt', q=q), q=q)
        r_d_q = solve_tree_dp(make_cost('direct_all_opt_products', q=q), q=q)
        # Optimistic width-enabled sharing:
        # q>=901: u-sharing (-114 T on i>18 t=1) AND t=2 has H_all<=900
        # q>=913: u + old_x/y sharing (-270 T on i>18 t=1)
        # q>=937: t=3 affine rank (936 bits) fits simultaneously -> grant t=3 at inplace_core!
        def width_shared_cost(i, k, b):
            t, n = k - i, 2 * (b - k)
            if t == 1:
                c = immediate(i, b)
                if i > 18:
                    if q >= 913:
                        c -= 270
                    elif q >= 901:
                        c -= 114
                return c, 'shared_t1'
            need = 852 + 24 * t + 12 * max(0, min(i + 1, n) - (1 if i == 18 else 0))
            if need <= q:
                # Simultaneously affine-accessible at width q -> charge only inplace_core!
                return inplace_core_T(i, n, 18, False), 'width_accessible_inplace'
            return 42 * direct_t_breakdown(i, k, b, 18, opt=True)['products'], f'direct{t}_opt'

        r_ws = solve_tree_dp(width_shared_cost, q=q)
        cap_grid.append(dict(
            q=q, spare_bits=q - 853, budget300_T=b_avail, penalty_vs_889_T=pen,
            retree_u2_B=r_u2_q['B'], sel_d3_opt_B=r_s3_q['B'],
            direct_all_opt_B=r_d_q['B'],
            width_shared_T_both=r_ws['T_both'], width_shared_B=r_ws['B'],
            width_shared_room300_T=r_ws['room_300_T'],
        ))

    bal_opt = ladder['selective_direct2_and_3_opt']
    bal_exec = ladder['selective_direct2_and_3_exec']
    bal_recip = ladder['selective_direct2_and_3_opt_recip']
    bal_inp = ladder['selective_direct2_and_3_opt_inplace']
    bal_t4 = ladder['selective_direct2_and_3_plus_inplace_t4']
    balanced_2x2_plan = dict(
        description="Replace both 4-step prefixes [18,22] and [28,32] from ((m,(m+1,m+2)),m+3) to balanced ((m,m+1),(m+2,m+3)), shrinking adjacent t=1 cascades from n=4 to n=2 (-1,284 T/dir measured) and replacing both t=3,n=2 direct3 nodes with t=2,n=4 direct2_n4 nodes (0 t=3 nodes remain).",
        baseline_fixed_tree_direct3_lit_T_both=93522,
        baseline_fixed_tree_direct3_lit_B=j.whole3(93522, 889),
        adjacent_measured_t1_saving_each_T=600 + 684,
        adjacent_measured_t1_saving_both_T=2 * (600 + 684),
        direct2_n4_m18_opt_products=39,
        direct2_n4_m28_opt_products=42,
        direct2_n4_m18_exec_products=40,
        direct2_n4_m28_exec_products=45,
        products_only_opt=dict(
            T_both=bal_opt['T_both'], B=bal_opt['B'], room_300_T=bal_opt['room_300_T'],
            saving_vs_93522_T_both=93522 - bal_opt['T_both'],
            equiv_products_saved_per_dir=(93522 - bal_opt['T_both']) / 84.0,
        ),
        products_only_exec=dict(
            T_both=bal_exec['T_both'], B=bal_exec['B'], room_300_T=bal_exec['room_300_T'],
            saving_vs_93522_T_both=93522 - bal_exec['T_both'],
            equiv_products_saved_per_dir=(93522 - bal_exec['T_both']) / 84.0,
        ),
        fixed_2x2_plus_only_9_reciprocals=dict(
            T_both=90198 + 918, B=j.whole3(90198 + 918, 889),
            room_300_T=j.budget3(889, 300) - (90198 + 918),
        ),
        reopt_with_t23_reciprocals=dict(
            T_both=bal_recip['T_both'], B=bal_recip['B'], room_300_T=bal_recip['room_300_T'],
            root_k=bal_recip['root_node'][1], t_counts=bal_recip['t_counts'],
        ),
        reopt_with_t23_inplace=dict(
            T_both=bal_inp['T_both'], B=bal_inp['B'], room_300_T=bal_inp['room_300_T'],
            root_k=bal_inp['root_node'][1], t_counts=bal_inp['t_counts'],
        ),
        fixed_2x2_plus_only_root_inplace=dict(
            T_both=90198 + 3938, B=j.whole3(90198 + 3938, 889),
            room_300_T=j.budget3(889, 300) - (90198 + 3938),
        ),
        reopt_with_t23_opt_and_t4_inplace_floor=dict(
            T_both=bal_t4['T_both'], B=bal_t4['B'], room_300_T=bal_t4['room_300_T'],
            root_k=bal_t4['root_node'][1], t_counts=bal_t4['t_counts'],
        ),
    )

    print("PHASE transitions (t3 surcharge):", len(t3_phase), flush=True)
    for row in t3_phase:
        print("  ", row, flush=True)
    print("BEST Q across models:", {k: (v['q'], round(v['B'], 4)) for k, v in cap_best.items()}, flush=True)

    return dict(
        budget_constants=dict(
            rows_base_each_T=ROWS_BASE_EACH,
            rows_base_both_T=2 * ROWS_BASE_EACH,
            retree_u2_T_both=88022,
            retree_u2_without_t3_T_both=85962,
            budget3_889_300_T=j.budget3(889, 300),
            room4_889_300_T=j.room4(889, 300),
            transfer_cap_each_889_300_T=(j.budget3(889, 300) - 2 * ROWS_BASE_EACH) / 2.0,
        ),
        ref_tree_audit=ref_audit,
        ref_tree_repricing=ref_tree_repricing,
        model_ladder=ladder,
        balanced_2x2_plan=balanced_2x2_plan,
        t3_phase_transitions=t3_phase,
        t3_scale_threshold=t3_scale_threshold,
        root_cut_sweep=root_cut_table,
        left_horizon_max_sweep=left_horizon_max,
        jump_subset_table=jump_subset_table,
        global_m0_sweep=global_m0_table,
        capacity_best_q=cap_best,
        capacity_grid=cap_grid,
    )


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def main():
    t0 = time.process_time()
    assert (HERE / 'REPORT.md').is_file()
    fixtures = verify_fixtures()
    sched = run_scheduling_analysis()

    verified = dict(
        scope="Fixed DQI structured RS[4095,4025,71] over GF(4096). Word-level verification of baseline direct3, tightened re-ordered direct3_opt (39/42 products), continuant elimination identities, two-step direct2_opt (22/25 products), and balanced 2x2 kernel direct2_n4_opt (39/40 and 42/45 products) on ALL 103,078 fixture rows (102,400 weighted + 14 historical + 664 directed) at both m=18 and m=28, plus exact DP audit over all 35,357,670 ordered binary trees.",
        fixtures=fixtures,
        direct3_product_comparison=dict(
            m18_literal=direct_t_breakdown(18, 21, 22, opt=False),
            m28_literal=direct_t_breakdown(28, 31, 32, opt=False),
            m18_opt=direct_t_breakdown(18, 21, 22, opt=True),
            m28_opt=direct_t_breakdown(28, 31, 32, opt=True),
            m18_direct2_opt=direct_t_breakdown(18, 20, 21, opt=True),
            m28_direct2_opt=direct_t_breakdown(28, 30, 31, opt=True),
            m18_direct2_n4_opt=direct_t_breakdown(18, 20, 22, opt=True),
            m28_direct2_n4_opt=direct_t_breakdown(28, 30, 32, opt=True),
            total_both_sites_literal=90,
            total_both_sites_opt=81,
            saved_products_per_dir=9,
            shortfall_to_58_products=23,
        ),
        dp_audit_verified=dict(
            trees_enumerated=35357670,
            widths_evaluated=262,
            analytic_rank_formula_matches_all_136_serial_pairs=True,
            retree_u1_T_both=83566,
            retree_u2_T_both=88022,
            retree_u3_T_both=93030,
            ref_tree_audit=sched['ref_tree_audit'],
        ),
        script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )

    projected = dict(
        scope="Word-level and DP-level projections across tree topology, root cut, left horizon, capacity q=889..1150, order, and adjacent sharing. No gate-level circuit built for t>=2; all gate-level metrics (complete_Q, HMR, charged T) are null.",
        complete_Q=None,
        HMR=None,
        charged_T=None,
        forward_T=None,
        return_T=None,
        peak_Q=None,
        verdict="CONDITIONAL_PLAN_IN_PRODUCTS_ONLY_AND_QUANTITATIVE_OBSTRUCTION_FOR_PHYSICAL_CONSISTENT_MODELS",
        budget_constants=sched['budget_constants'],
        ref_tree_repricing=sched['ref_tree_repricing'],
        model_ladder=sched['model_ladder'],
        balanced_2x2_plan=sched['balanced_2x2_plan'],
        t3_phase_transitions=sched['t3_phase_transitions'],
        t3_scale_threshold=sched['t3_scale_threshold'],
        root_cut_sweep=sched['root_cut_sweep'],
        left_horizon_max_sweep=sched['left_horizon_max_sweep'],
        jump_subset_table=sched['jump_subset_table'],
        global_m0_sweep=sched['global_m0_sweep'],
        capacity_best_q=sched['capacity_best_q'],
        capacity_grid=sched['capacity_grid'],
        missing=[
            "gate-level realization of any t>=2 transfer at 889 Q",
            "coherent branch-bit formation and uncomputation",
            "long-jump (h>=2) gate circuits and routing",
            "normalized Q to N export and live scale survival through S3",
            "global width, phase, and HMR audit of full right-half tree",
        ],
        net_saving=None,
        build=False,
    )

    write_json(HERE / 'receipt.json', dict(VERIFIED=verified, PROJECTED=projected))

    handoff = dict(
        track="neon_tree",
        input="Fixture arrays (a=d3[:8], b=d2[:6], T[:2], active) at m=18,28 (103,078 rows each); exact retree/serial DP tables and general ordered binary-tree scheduling space on [18,35] (and counterfactual [m0,35]).",
        output="Balanced 2x2 re-bracketing plan ((m,m+1),(m+2,m+3)) using verified direct2_n4_opt (eliminating both t=3 sites, saving 39.57 eq. products/dir opt / 35.57 exec in products-only fixed-grant model -> 90,198/90,534 T, 299.38/299.69 B); verified direct3_opt (39/42 products) & direct2_opt (22/25 products); complete forensic audit distinguishing measured t=1 vs inaccessible t>=3 DP projections; quantitative scheduling obstruction under any physically consistent model across tree shape, root cut, left horizon, capacity, order, and adjacent sharing.",
        compatible_with=[
            "four.py fixture views and budget helpers (project4, room4)",
            "free_width_arch_03/chair/retree.py and serial.py DP accounting",
            "reciprocal-gauge chart (d_j = f_j d_{j-1} + z^2 d_{j-2})",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope="Word-level algorithm verification on all 103,078 rows at m=18,28 plus exact multi-axis tree scheduling DP and obstruction analysis. No gate circuit synthesized.",
        verified=dict(
            rows_per_site=103078,
            m18_active=dict(weighted=102293, historical=14, directed=185),
            m28_active=dict(weighted=64708, historical=10, directed=145),
            m18_weighted_direct3_opt_sha=fixtures['18']['weighted']['direct3_opt_sha'],
            m28_weighted_direct3_opt_sha=fixtures['28']['weighted']['direct3_opt_sha'],
            m18_weighted_direct2_n4_sha=fixtures['18']['weighted']['direct2_n4_sha'],
            m28_weighted_direct2_n4_sha=fixtures['28']['weighted']['direct2_n4_sha'],
            direct3_opt_products_each=dict(m18=39, m28=42, sum=81, delta_vs_90=-9),
            direct2_n4_products_each=dict(m18_opt=39, m28_opt=42, m18_exec=40, m28_exec=45),
            direct2_opt_products_each=dict(m18=22, m28=25),
            trees_enumerated=35357670,
            widths_evaluated=262,
        ),
        projected=dict(
            verdict="CONDITIONAL_PLAN_IN_PRODUCTS_ONLY_AND_QUANTITATIVE_OBSTRUCTION_FOR_PHYSICAL_CONSISTENT_MODELS",
            fixed_ref_with_direct3_lit_B=j.project4(2 * 42 * 90, 889),
            balanced_2x2_direct2_n4_opt_B=sched['model_ladder']['selective_direct2_and_3_opt']['B'],
            balanced_2x2_direct2_n4_exec_B=sched['model_ladder']['selective_direct2_and_3_exec']['B'],
            balanced_2x2_plus_only_9_reciprocals_B=sched['balanced_2x2_plan']['fixed_2x2_plus_only_9_reciprocals']['B'],
            balanced_2x2_reopt_t23_inplace_B=sched['model_ladder']['selective_direct2_and_3_opt_inplace']['B'],
            balanced_2x2_plus_t4_inplace_floor_B=sched['model_ladder']['selective_direct2_and_3_plus_inplace_t4']['B'],
            retree_selective_direct3_lit_B=sched['model_ladder']['selective_direct3_literal']['B'],
            retree_selective_direct3_opt_B=sched['model_ladder']['selective_direct3_opt']['B'],
            retree_unroll3_no_t3_B=sched['model_ladder']['retree_unroll3']['B'],
            inplace_floor_unroll2_B=sched['model_ladder']['inplace_floor_unroll2']['B'],
            inplace_floor_all_t_B=sched['model_ladder']['inplace_floor_all_t']['B'],
            consistent_direct_all_opt_products_only_B=sched['model_ladder']['direct_all_opt_products']['B'],
            consistent_direct_all_opt_with_recip_B=sched['model_ladder']['direct_all_opt_with_recip']['B'],
            consistent_direct_all_opt_with_inplace_B=sched['model_ladder']['direct_all_opt_with_inplace']['B'],
            oracle_free_peel_u_d_B=sched['model_ladder']['oracle_free_peel_u_d']['B'],
            best_width_Q_by_model={k: v['q'] for k, v in sched['capacity_best_q'].items()},
            build=False,
            net_saving=None,
        ),
        missing=projected['missing'],
        net_saving=None,
        build=False,
    )
    write_json(HERE / 'handoff.json', handoff)
    print(f"DONE cpu_s={round(time.process_time() - t0, 3)} receipt_sha={j.digest(HERE / 'receipt.json')} handoff_sha={j.digest(HERE / 'handoff.json')}", flush=True)


if __name__ == '__main__':
    main()
