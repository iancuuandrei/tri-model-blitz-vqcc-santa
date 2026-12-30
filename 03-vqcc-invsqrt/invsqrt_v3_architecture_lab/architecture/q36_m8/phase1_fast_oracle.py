# SPDX-License-Identifier: Apache-2.0
"""Fast, exact full-3,133,452-input Phase 1 oracle for m=8 and m=9 at Q=36."""
from __future__ import annotations

import sys
import time
import json
from pathlib import Path
from math import isqrt, log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from router import observable

MAX_X = 3133452
REF_CACHE = SKIP / "tmp" / "reference.npz"


LOCAL_REF_CACHE = HERE / "ref_cache.npz"


def load_reference():
    for p in (LOCAL_REF_CACHE, REF_CACHE):
        if p.exists():
            d = np.load(p)
            if "target" in d and "tol" in d:
                return d["target"], d["tol"]
            keys = list(d.keys())
            return d[keys[0]], d[keys[1]]
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.int64)
    for i in range(MAX_X):
        r = isqrt((1 << 130) // (i + 1))
        target[i] = ((r + 1) >> 1) & ((1 << 64) - 1)
        tol[i] = r >> 25
    np.savez(LOCAL_REF_CACHE, target=target, tol=tol)
    return target, tol


def _wrap(v, bits):
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_m(x, m):
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    sh_r = 2 * (10 - m)
    npr = n >> sh_r
    rem = ((npr >> (2 * m)) & 3) - 1
    q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    c0 = (q << (10 - m)) + (1 << (9 - m))
    delta = n - c0 * c0
    return k, n, q, delta


def div1_fast(Q, delta, m, F1=5, adapt_upto=None, rows=None):
    """Vectorized exact continued square root DIV1 for m in {7, 8, 9}."""
    if rows is None:
        rows = 24 - m
    d_bits = 22 - m
    sh7 = m - 7
    if adapt_upto is None:
        adapt_upto = rows - 2

    U = _wrap(delta.astype(np.int64) << F1, d_bits + F1)
    s = {1: (U < 0).astype(np.int64)}
    b_word = np.zeros_like(Q)  # accumulates b_1..b_j as integer: b_i at bit (j - i)?
    # Even simpler: maintain full root B = (Q << j) + b_acc (shifted)!
    # At row j, digits of 2*B_j are:
    #   leading 1 at 13-j7, Q[i] at 20-2m+i-j, b[i] (1<=i<=j) at 20-2m-i-j.
    # Let R_j = (Q << j) | sum_{i=1}^j (b_i << (j - i))  (note Q has leading 1 at bit m!).
    # Wait: bit m of Q is 1 -> in R_j it is at bit (m + j), whose position is:
    #   (20 - 2m - 2j) + (m + j) = 20 - m - j = 13 - j7!!
    # Bit i of Q (0..m-1) is at bit (i + j) of R_j -> position (20 - 2m - 2j) + i + j = 20 - 2m + i - j!!
    # Bit b_k (1..j) is at bit (j - k) of R_j -> position (20 - 2m - 2j) + (j - k) = 20 - 2m - k - j!!
    # SO ALL DIGITS OF T_j ARE JUST A SINGLE SHIFT OF R_j!! (20x faster!)
    R = Q.copy()
    low7 = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    j_ref = 6 - sh7
    wraps = 0

    for j in range(1, rows + 1):
        j7 = j + sh7
        bj = 1 - s[j]
        R = (R << 1) | bj
        # R bit 0 sits at absolute position pos0 = 20 - 2m - 2j
        pos0 = 20 - 2 * m - 2 * j
        p = min(low7.get(j7, -F1), 100)
        if p < -F1:
            p = -F1
        # Extract bits of R at positions >= p, shifted into U units (scale 2^F1)
        shift_r = p - pos0  # >= 0? Note for j7<=2, pos0 = 4-2j7: j7=1->2(p=2), j7=2->0(p=0)
        if shift_r >= 0:
            T = (R >> shift_r) << (p + F1)
        else:
            T = R << (pos0 + F1)

        def dig_at(pos):
            idx = pos - pos0
            if idx < 0:
                return 0
            return (R >> idx) & 1

        if j7 <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j7) + F1))
            cin = 0
        elif j7 <= 5:
            cin = dig_at(p - 1)
        elif j7 == 6:
            cin = s[j]
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[j_ref], dig_at(-F1 - 2), dig_at(-F1 - 1))
        else:
            cin = dig_at(-F1 - 1)

        ext = 0
        if j7 == 5 and F1 >= 2:
            j4, j3 = 4 - sh7, 3 - sh7
            ext = ((1 ^ s[j4] ^ s[j3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j7 == 6 and F1 >= 3:
            j5, j4 = 5 - sh7, 4 - sh7
            ext = (1 ^ s[j5] ^ s[j4]) << (F1 - 3)
        elif j7 == 7 and F1 >= 4:
            j6, j5, j4 = 6 - sh7, 5 - sh7, 4 - sh7
            ext = (s[j6] ^ s[j4]) << (F1 - 4)
            if F1 >= 5:
                ext = ext + ((s[j6] ^ s[j5]) << (F1 - 5))

        U_next = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = d_bits - j + F1
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((U_next < -lim) | (U_next >= lim)))
        U = _wrap(U_next, wbits)
        s[j + 1] = (U < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return s, D, wraps


def div2_fast(Q, D, m, F2=1, mux_upto=None, rows=None):
    """Vectorized exact DIV2 for m in {7, 8, 9}."""
    if rows is None:
        rows = 25 - m
    D_bits = 25 - m
    t0 = 23 - 2 * m
    d = 2 * Q + 1
    if mux_upto is None:
        mux_upto = rows

    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0

    for j in range(1, rows + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if j <= t0 + 2 else -1)
        # digit(pos, j) is bit (pos - t) of d!
        shift_d = p - t  # >= 0
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            if j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2))
            else:
                cin = dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)

        ext = (z[t0 + 2] ^ (Q & 1)) if (F2 == 1 and j == t0 + 3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (D_bits if j == 1 else (D_bits + 1 - j)) + F2
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((V_next < -lim) | (V_next >= lim)))
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    P_bits = rows + 1
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps


def main_m(q, u, m, mux_stop=3):
    d = 2 * q + 1
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    wraps = 0
    for i in range(1, m + 1):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        c = (
            s if i == 1
            else 1 - s if i == 2
            else np.where(s == ref, b, a) if i <= mux_stop
            else a if i <= m - 1
            else (d >> m) & 1
        )
        p = int(i == m)
        v_next = v - (1 - 2 * s) * (((d >> (i + p)) + c) << p)
        wbits = (m + 3) - i
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((v_next < -lim) | (v_next >= lim)))
        v = _wrap(v_next, wbits)
        y = y * 2 + (v >= 0)
    return y, v, wraps


def h_spec_m(m, L, depth_u, shift=0, cubic_mode="none"):
    P_bits = 26 - m
    B = P_bits - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    top_exp = 2 * P_bits - 27
    w = np.full_like(t, 1 << top_exp)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            exp = (top_exp + 2) - i - j
            if exp >= (top_exp + 2 - depth_u) and exp >= 0:
                w = w - ((z(i) ^ z(j)) << exp)

    if cubic_mode == "exact":
        p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
        cub = np.rint(p_mid**3 / (2.0**51)).astype(np.int64)
    elif cubic_mode == "1bit":
        mag = np.where(t < 0, ~t, t)
        top2 = mag >> (B - 3)
        cub = np.where(top2 >= 3, 2 * (1 - 2 * (t < 0).astype(np.int64)), 0)
    else:
        cub = np.zeros_like(t)

    h = w + cub + shift
    h ^= (h ^ t) & 1
    return h


def solve_lp_margin(w, target, tol, n_rot=33, skip_low_x=4):
    sl = slice(skip_low_x - 1, None)
    w_s = w[sl]
    t_s = target[sl]
    tol_s = tol[sl]
    err_s = ((w_s.astype(np.uint64) << 28) - t_s).view(np.int64)

    bits = list(range(33 - n_rot, 33))
    d_dim = len(bits) + 1
    rng = np.random.default_rng(123)
    idx = np.unique(np.concatenate([
        np.arange(0, min(500, len(w_s))),
        rng.integers(0, len(w_s), 2000),
    ]))

    c_obj = np.zeros(d_dim + 1)
    c_obj[-1] = -1.0
    bounds = [(-1e13, 1e13)] * (d_dim + 1)

    def make_A(ii):
        ww = w_s[ii]
        cols = [((ww >> b) & 1).astype(np.float64) for b in bits]
        cols.append(np.ones(len(ii), dtype=np.float64))
        return np.column_stack(cols)

    min_slack = -1
    min_i = -1
    for _ in range(25):
        A_sub = make_A(idx)
        e_sub = err_s[idx].astype(np.float64)
        tl_sub = tol_s[idx].astype(np.float64)
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([tl_sub - e_sub, tl_sub + e_sub])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return -10**18, 999.0, -1
        sol = res.x
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        pred = np.full(len(w_s), bias_int, dtype=np.int64)
        for k_b, b in enumerate(bits):
            pred += ((w_s >> b) & 1).astype(np.int64) * d_int[k_b]
        slack = tol_s - np.abs(err_s + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        lp_M = float(sol[-1])
        if lp_M - min_slack < 2000.0:
            break
        worst_idx = np.argpartition(slack, 200)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + skip_low_x
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3)
    return min_slack, charge, min_i + skip_low_x


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # Sanity check: verify div1_fast & div2_fast match council58/skip imodel on m=7!
    from vendor import imodel as M
    xs = x[:10000]
    k7, n7, q7, dl7 = M.norm_root(xs)
    s7_ref, _ = M.div1(q7, dl7)
    D7_ref = M.div2_dividend(s7_ref, np.zeros_like(k7))
    z7_ref, _ = M.div2(q7, D7_ref)
    _, P7_ref = M.quotient(z7_ref)

    k7f, n7f, q7f, dl7f = norm_root_m(xs, 7)
    _, D7f, w1_7 = div1_fast(q7f, dl7f, 7, F1=5, adapt_upto=15)
    _, P7f, w2_7 = div2_fast(q7f, D7f, 7, F2=1, mux_upto=18)
    assert np.array_equal(q7, q7f) and np.array_equal(dl7, dl7f), "norm_root mismatch"
    assert np.array_equal(D7_ref, D7f), f"div1_fast mismatch! max diff={np.max(np.abs(D7_ref-D7f))}"
    assert np.array_equal(P7_ref, P7f), f"div2_fast mismatch! max diff={np.max(np.abs(P7_ref-P7f))}"
    print(f"Verified div1_fast & div2_fast BIT-EXACT against council58/skip imodel on m=7! ({time.time()-t0:.2f}s)", flush=True)

    # Now run m=8 across ALL 3,133,452 inputs!
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    c0_8 = (q8 << 2) + 2
    P_ex8 = -((np.sqrt(n8.astype(np.float64)) - c0_8) / c0_8) * (2**26)
    mask_k6 = k8 <= 6  # x >= 256 (no CODE perturbation)

    print("\n=== m=8 DIV1 + DIV2 ACCURACY (x>=256 vs x>=4 with CODE=(0,1,2)) ===", flush=True)
    frontends = [
        ("F1=5_au14 + F2=1_mux17", 5, 14, 1, 17),
        ("F1=5_au14 + F2=1_mux16", 5, 14, 1, 16),
        ("F1=5_au14 + F2=1_dm1",   5, 14, 1, 0),
        ("F1=5_au14 + F2=0_mux17", 5, 14, 0, 17),
        ("F1=5_au14 + F2=0_dm1",   5, 14, 0, 0),
        ("F1=5_au12 + F2=1_dm1",   5, 12, 1, 0),
        ("F1=5_au0  + F2=1_mux17", 5, 0,  1, 17),
        ("F1=5_au0  + F2=1_dm1",   5, 0,  1, 0),
        ("F1=4_au14 + F2=1_mux17", 4, 14, 1, 17),
        ("F1=4_au14 + F2=1_dm1",   4, 14, 1, 0),
        ("F1=4_au12 + F2=1_dm1",   4, 12, 1, 0),
        ("F1=4_au0  + F2=1_mux17", 4, 0,  1, 17),
        ("F1=4_au0  + F2=1_dm1",   4, 0,  1, 0),
        ("F1=4_au14 + F2=0_mux17", 4, 14, 0, 17),
        ("F1=4_au14 + F2=0_dm1",   4, 14, 0, 0),
        ("F1=3_au14 + F2=1_mux17", 3, 14, 1, 17),
    ]
    d1_cache = {}
    P_map = {}
    for name, F1, au, F2, mu in frontends:
        if (F1, au) not in d1_cache:
            _, D, w1 = div1_fast(q8, dl8, 8, F1=F1, adapt_upto=au)
            d1_cache[(F1, au)] = (D, w1)
        D, w1 = d1_cache[(F1, au)]
        D_code = D ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k8 - 7, 0, 2)]
        _, P, w2 = div2_fast(q8, D_code, 8, F2=F2, mux_upto=mu)
        e_all = 2.0 * (P[3:] - P_ex8[3:])
        e_k6 = 2.0 * (P[mask_k6] - P_ex8[mask_k6])
        print(
            f"  {name:24s}: w1={w1} w2={w2} | k<=6 span={e_k6.max()-e_k6.min():5.2f} [{e_k6.min():+5.2f},{e_k6.max():+5.2f}] | all4 span={e_all.max()-e_all.min():5.2f}",
            flush=True,
        )
        if w1 == 0 and w2 == 0:
            P_map[name] = P

    print("\n=== m=8 FULL 3.13M LP (33 rot & 32 rot!) ACROSS L, depth_u, cubic, mux_stop ===", flush=True)
    # Test representative L/depth/cubic on all good frontends!
    results = []
    d8 = 2 * q8 + 1
    combos = [
        # (L, depth_u, shift, cubic_mode, mux_stop)
        (8, 11, -1, "none", 3),
        (8, 11, -1, "none", 2),
        (8, 10,  0, "none", 3),
        (8, 11, -1, "1bit", 3),
        (8, 12, -1, "none", 3),
        (7, 11, -1, "none", 3),
        (9, 11, -1, "none", 3),
    ]
    for f_name, P in P_map.items():
        # Filter obvious losers first: test (8, 11, -1, "none", 3) on every frontend
        for L, depth_u, shift, cub, ms in combos:
            if f_name not in ("F1=5_au14 + F2=1_mux17", "F1=5_au14 + F2=1_dm1", "F1=4_au14 + F2=1_mux17", "F1=4_au14 + F2=1_dm1", "F1=5_au14 + F2=0_mux17", "F1=5_au14 + F2=0_dm1") and (L, depth_u, shift, cub, ms) != (8, 11, -1, "none", 3):
                continue
            B = 18 - L
            h = h_spec_m(8, L, depth_u, shift=shift, cubic_mode=cub)
            T = P >> L
            h_val = h[T + (1 << (B - 1))]
            u = 2 * P + h_val
            u_ok = (u[3:].min() >= -(1 << 18)) and (u[3:].max() < (1 << 18))
            sgn_bad = int(np.sum((u[3:] ^ P[3:]) < 0))
            P_low = P & ((1 << L) - 1)
            h_P = h_val >> 1
            C_val = (P_low + h_P) >> L
            rem0 = (1 << 27) + u[3:] - 3 * d8[3:] * (1 << 16)
            init_bad = int(np.sum(np.abs(rem0) >= (d8[3:] << 16)))
            y, _, w_bm = main_m(q8, u, 8, mux_stop=ms)
            y_bad = int(np.sum((y[3:] < (1 << 25)) | (y[3:] >= (1 << 26))))
            w_obs = observable(y, k8)
            m33, ch33, wx33 = solve_lp_margin(w_obs, target, tol, n_rot=33, skip_low_x=4)
            m32, ch32, wx32 = solve_lp_margin(w_obs, target, tol, n_rot=32, skip_low_x=4) if m33 > 5_000_000 else (-1, 999.0, -1)
            rec = dict(
                front=f_name, L=L, depth_u=depth_u, shift=shift, cub=cub, mux_stop=ms,
                u_ok=u_ok, sgn_bad=sgn_bad, init_bad=init_bad, w_bm=w_bm, y_bad=y_bad,
                hP=[int(h_P[3:].min()), int(h_P[3:].max())],
                C=[int(C_val[3:].min()), int(C_val[3:].max())],
                m33=int(m33), ch33=round(ch33, 3), wx33=int(wx33),
                m32=int(m32), ch32=round(ch32, 3), wx32=int(wx32),
            )
            results.append(rec)
            flag = "PASS" if (m33 > 0 and u_ok and sgn_bad == 0 and init_bad == 0 and w_bm == 0 and y_bad == 0) else "FAIL"
            print(
                f"  {flag} {f_name:24s} L={L} d={depth_u:2d} c={cub:4s} ms={ms} "
                f"hP={rec['hP']} C={rec['C']} bad=(s{sgn_bad},i{init_bad},b{w_bm},y{y_bad}) "
                f"M33={m33/1e6:+7.2f}M({ch33:6.2f}T) | M32={m32/1e6:+7.2f}M({ch32:6.2f}T)",
                flush=True,
            )

    # Quick screen for m=9!
    print("\n=== QUICK SCREEN FOR m = 9 (ALL 3,133,452 INPUTS) ===", flush=True)
    k9, n9, q9, dl9 = norm_root_m(x, 9)
    for F1, au, F2, mu in [(5, 13, 1, 16), (4, 13, 1, 0), (4, 0, 1, 0), (4, 13, 0, 0)]:
        _, D9, w1_9 = div1_fast(q9, dl9, 9, F1=F1, adapt_upto=au)
        D9c = D9 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k9 - 7, 0, 2)]
        _, P9, w2_9 = div2_fast(q9, D9c, 9, F2=F2, mux_upto=mu)
        for L in (7, 8):
            B = 17 - L
            h9 = h_spec_m(9, L, depth_u=9, shift=-1, cubic_mode="none")
            T9 = P9 >> L
            hv9 = h9[T9 + (1 << (B - 1))]
            u9 = 2 * P9 + hv9
            P_low9 = P9 & ((1 << L) - 1)
            C9 = (P_low9 + (hv9 >> 1)) >> L
            y9, _, w_bm9 = main_m(q9, u9, 9, mux_stop=3)
            w_obs9 = observable(y9, k9)
            m33, ch33, _ = solve_lp_margin(w_obs9, target, tol, n_rot=33, skip_low_x=4)
            m32, ch32, _ = solve_lp_margin(w_obs9, target, tol, n_rot=32, skip_low_x=4) if m33 > 5_000_000 else (-1, 999.0, -1)
            print(
                f"  m=9 F1={F1} au={au:2d} F2={F2} mu={mu:2d} L={L} w=({w1_9},{w2_9},{w_bm9}) "
                f"hP=[{int((hv9[3:]>>1).min())},{int((hv9[3:]>>1).max())}] C=[{int(C9[3:].min())},{int(C9[3:].max())}] "
                f"M33={m33/1e6:+7.2f}M({ch33:6.2f}T) | M32={m32/1e6:+7.2f}M({ch32:6.2f}T)",
                flush=True,
            )

    (HERE / "phase1_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
