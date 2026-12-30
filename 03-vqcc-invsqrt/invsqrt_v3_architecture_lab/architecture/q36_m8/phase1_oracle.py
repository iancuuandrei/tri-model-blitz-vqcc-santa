# SPDX-License-Identifier: Apache-2.0
"""Phase 1 exact full-3,133,452-input feasibility & accuracy oracle for m=8 and m=9 at Q=36."""
from __future__ import annotations

import os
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


def load_reference():
    if REF_CACHE.exists():
        d = np.load(REF_CACHE)
        # Check keys
        keys = list(d.keys())
        if "target" in d and "tol" in d:
            return d["target"], d["tol"]
        if len(keys) == 2:
            return d[keys[0]], d[keys[1]]
    # Compute reference for 1..MAX_X
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.int64)
    for i in range(MAX_X):
        r = isqrt((1 << 130) // (i + 1))
        target[i] = ((r + 1) >> 1) & ((1 << 64) - 1)
        tol[i] = r >> 25
    return target, tol


def _wrap(v, bits):
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_m(x, m):
    """Exact norm + st_root(m) + st_centre(m) recurrence for any m in {7, 8, 9}."""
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


def div1_m(Q, delta, m, F1=5, adapt_upto=None, rows=None):
    """Exact continued square root DIV1 for m in {7, 8, 9}.
    w_j = 2^(9 - m - j).
    For m=7: w_1=2, 17 rows -> 18-bit D (22-7=15 bit delta).
    For m=8: w_1=1, 16 rows -> 17-bit D (22-8=14 bit delta).
    For m=9: w_1=1/2, 15 rows -> 16-bit D (22-9=13 bit delta).
    """
    if rows is None:
        rows = 24 - m  # m=7->17, m=8->16, m=9->15
    d_bits = 22 - m    # delta width: m=7->15, m=8->14, m=9->13
    # Map row j to equivalent m=7 row j7 = j + (m - 7)
    # w_j = 2^(2 - j7), w_j^2 = 2^(4 - 2*j7).
    # Top bit of U after row j is (d_bits - j) = 15 - j7 (always same for same j7!).
    U = _wrap(delta.astype(np.int64) << F1, d_bits + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    sh7 = m - 7  # 0 for m=7, 1 for m=8, 2 for m=9

    # Equivalent m=7 low window: j7=1:2, 2:0, 3:1, 4:0, 5:-2, 6:-3, >=7:-F1
    # Note for F1=4: j7=6 has low=-3, j7>=7 has low=-4 (only 1 wire at -4 instead of -4,-5!)
    low7 = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    if F1 < 3:
        low7[6] = -F1
    if F1 < 2:
        low7[5] = -F1

    if adapt_upto is None:
        adapt_upto = rows - 2  # same as m=7 (15 out of 17)

    def digit(pos, j):
        j7 = j + sh7
        if pos == 13 - j7:
            return 1
        i = pos - (20 - 2 * m) + j
        if 0 <= i < m:
            return (Q >> i) & 1
        i = (20 - 2 * m) - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    # Reference sign for adaptive rounding: s at j7 = 6 (i.e. j = 6 - sh7)
    j_ref = 6 - sh7
    wraps = 0
    for j in range(1, rows + 1):
        j7 = j + sh7
        b[j] = 1 - s[j]
        p = low7.get(j7, -F1)
        if p < -F1:
            p = -F1
        T = np.zeros_like(U)
        for pos in range(p, 14 - j7):
            T = T + (digit(pos, j) << (pos + F1))
        if j7 <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j7) + F1))
            cin = 0
        elif j7 <= 5:
            cin = digit(p - 1, j)
        elif j7 == 6:
            cin = s[j]
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[j_ref], digit(-F1 - 2, j), digit(-F1 - 1, j))
        else:
            cin = digit(-F1 - 1, j)

        # Exact fractional remainder bits entering the window from below
        ext = 0
        if j7 == 5 and F1 >= 2:
            # exact bits at -1 and -2: bit(-1) = 1 ^ s(j7=4) ^ s(j7=3), bit(-2) = 1
            j4, j3 = 4 - sh7, 3 - sh7
            b_m1 = 1 ^ s[j4] ^ s[j3]
            ext = (b_m1 << (F1 - 1)) + (1 << (F1 - 2))
        elif j7 == 6 and F1 >= 3:
            # exact bit at -3: 1 ^ s(j7=5) ^ s(j7=4)
            j5, j4 = 5 - sh7, 4 - sh7
            ext = (1 ^ s[j5] ^ s[j4]) << (F1 - 3)
        elif j7 == 7 and F1 >= 4:
            # exact bit at -4: s(j7=6) ^ s(j7=4); bit at -5: s(j7=6) ^ s(j7=5)
            j6, j5, j4 = 6 - sh7, 5 - sh7, 4 - sh7
            ext = (s[j6] ^ s[j4]) << (F1 - 4)
            if F1 >= 5:
                ext = ext + ((s[j6] ^ s[j5]) << (F1 - 5))

        U_next = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = d_bits - j + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((U_next < -lim) | (U_next >= lim)))
        wraps += w
        U = _wrap(U_next, wbits)
        s[j + 1] = (U < 0).astype(np.int64)

    # Assemble D (rows + 1 bits, two's complement)
    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return s, D, wraps


def div2_m(Q, D, m, F2=1, mux_upto=None, rows=None):
    """Exact DIV2 for m in {7, 8, 9}.
    d = 2*Q + 1 has m+2 bits.
    D has (25 - m) bits: m=7->18, m=8->17, m=9->16.
    Row j subtracts/adds d * 2^(t_0 - j), where t_0 = 16 - m:
      m=7: t_0=9 (row 1: d*2^8), rows=18 -> 19-bit P
      m=8: t_0=8 (row 1: d*2^7? WAIT! Check!)
    Let's verify t_0 carefully!
      |D| <= 2^(24 - m). d >= 2^(m+1) + 1.
      |D/d| < 2^(24 - m) / 2^(m+1) = 2^(23 - 2m)!
      m=7: |D/d| < 2^9 -> row 1 tests d*2^8 -> t_0 = 9!
      m=8: |D/d| < 2^7 -> row 1 tests d*2^6 -> t_0 = 7!
      m=9: |D/d| < 2^5 -> row 1 tests d*2^4 -> t_0 = 5!
      General formula: t_0 = 23 - 2*m!!
      And rows = 25 - m (m=7->18, m=8->17, m=9->16) -> P has (26 - m) bits (m=7->19, m=8->18, m=9->17)!
      Check LSB of P: row `rows` tests d * 2^(t_0 - rows) = d * 2^((23-2m)-(25-m)) = d * 2^(-m-2)!
      Check P scaling:
        P ~ (D / d) * 2^(m+2) = (-Delta_c * 2^15 / d) * 2^(m+2) = (-Delta_c / (2^(9-m)*d)) * 2^(26) = -r * 2^26!!
      EXACTLY -r * 2^26 FOR EVERY m IN {7, 8, 9}!!
    """
    if rows is None:
        rows = 25 - m  # m=7->18, m=8->17, m=9->16
    D_bits = 25 - m    # m=7->18, m=8->17, m=9->16
    t0 = 23 - 2 * m    # m=7->9,  m=8->7,  m=9->5
    d_w = m + 2        # bit width of d: m=7->9, m=8->10, m=9->11
    if mux_upto is None:
        mux_upto = rows

    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos, j):
        i = pos - (t0 - j)
        if i == 0 or i == d_w - 1:
            return 1
        if 1 <= i <= m:
            return (Q >> (i - 1)) & 1
        return 0

    wraps = 0
    for j in range(1, rows + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if j <= t0 + 2 else -1)
        T = np.zeros_like(V)
        for pos in range(p, D_bits + 1):
            T = T + (digit(pos, j) << (pos + F2))
        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            # All rows after t=-1 use p=0, cin = digit(-1) or mux
            if j <= mux_upto:
                cin = np.where(z[j] == 1, digit(-1, j), digit(-2, j))
            else:
                cin = digit(-1, j)
        else:
            # F2 == 1
            if t == -2:
                cin = digit(-1, j)
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
            else:
                cin = digit(p - 1, j)

        ext = 0
        if F2 == 1 and j == t0 + 3:
            # exact bit at -1 when entering p=-1: z[t0+2] ^ Q_0
            ext = z[t0 + 2] ^ (Q & 1)

        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (D_bits if j == 1 else (D_bits + 1 - j)) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        wraps += w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    P_bits = rows + 1  # 26 - m
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps


def main_m(q, u, m, mux_stop=3):
    """Exact BM_HEAD + BM + BM_TAIL for m in {7, 8, 9}.
    y ~ 2^(36) / (2^(9-m) * d) * (1 + u / 2^27) = 2^(27+m) / d * (1 + u / 2^27)
      = 2^m * (2^27 + u) / d!
    So BM_TAIL has `m` steps (m=7 -> 7 steps, m=8 -> 8 steps, m=9 -> 9 steps)!
    """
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
            s
            if i == 1
            else 1 - s
            if i == 2
            else np.where(s == ref, b, a)
            if i <= mux_stop
            else a
            if i <= m - 1
            else (d >> m) & 1
        )
        p = int(i == m)
        v_next = v - (1 - 2 * s) * (((d >> (i + p)) + c) << p)
        wbits = (m + 3) - i  # m=7: 10-i (9..3); m=8: 11-i (10..3); m=9: 12-i (11..3)
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((v_next < -lim) | (v_next >= lim)))
        v = _wrap(v_next, wbits)
        y = y * 2 + (v >= 0)
    return y, v, wraps


def h_spec_m(m, L, depth_u, shift=0, cubic_mode="none"):
    """Compute lookup table h_U(T) in U-units for P of width P_bits = 26 - m,
    split into L low bits (P[0..L-1]) and B = P_bits - L high bits (T = P >> L).
    Returns h_U indexed by T + 2^(B-1).
    """
    P_bits = 26 - m
    B = P_bits - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)

    def z(i):
        # z(1) = sign bit (t < 0); z(k) = ~t bit (B - k) for k = 2..B
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # In m=7 (P_bits=19): w_max = 2^11 = 2048, weight(i,j) = 2^(13 - i - j)
    # General P_bits: |P| < 2^(P_bits - 1), P^2 / 2^25 < 2^(2*P_bits - 27)
    #   m=7 (19): 2^11 = 2048, weight(i,j) = 2^(13 - i - j)
    #   m=8 (18): 2^9  = 512,  weight(i,j) = 2^(11 - i - j)
    #   m=9 (17): 2^7  = 128,  weight(i,j) = 2^(9  - i - j)
    top_exp = 2 * P_bits - 27
    w = np.full_like(t, 1 << top_exp)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            exp = (top_exp + 2) - i - j
            if exp >= (top_exp + 2 - depth_u) and exp >= 0:
                w = w - ((z(i) ^ z(j)) << exp)

    if cubic_mode == "exact":
        # exact midpoint P_mid = (t + 0.5) * 2^L
        p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
        cub = np.rint(p_mid**3 / (2.0**51)).astype(np.int64)
    elif cubic_mode == "1bit":
        # 1-bit signed cubic: +/- 1 U-unit? Wait: H is even (bit 0 forced by parity),
        # so +/- 2 U-units when |t| > 0.8 * 2^(B-1), or exact 0!
        mag = np.where(t < 0, ~t, t)
        top2 = mag >> (B - 3)
        cub = np.where(top2 >= 3, 2 * (1 - 2 * (t < 0).astype(np.int64)), 0)
    else:
        cub = np.zeros_like(t)

    h = w + cub + shift
    # Force parity h & 1 == t & 1 (zero-T via slot = c0 ^ T[0]!)
    h ^= (h ^ t) & 1
    return h


def solve_lp_margin(w, target, tol, n_rot=33, mask_int=None, skip_low_x=4):
    """Exact full-3.13M relaxed LP (cutting-plane over all x >= skip_low_x)
    returning (margin, charge_T, delta_vec, worst_x).
    n_rot=33 uses bits 0..32; n_rot=32 drops bit 0 (uses bits 1..32!).
    """
    sl = slice(skip_low_x - 1, None)
    w_s = w[sl]
    t_s = target[sl]
    tol_s = tol[sl]
    err_s = ((w_s.astype(np.uint64) << 28) - t_s).view(np.int64)

    bits = list(range(33 - n_rot, 33))  # [0..32] for 33, [1..32] for 32
    d_dim = len(bits) + 1  # deltas + bias (constant offset)

    # Cutting plane LP: maximize M subject to |err_i + A_i @ d + bias| <= tol_i - M
    # Equivalent: A_i @ d + bias + M <= tol_i - err_i
    #            -A_i @ d - bias + M <= tol_i + err_i
    rng = np.random.default_rng(123)
    idx = np.unique(np.concatenate([
        np.arange(0, min(500, len(w_s))),
        rng.integers(0, len(w_s), 2000),
    ]))

    c_obj = np.zeros(d_dim + 1)
    c_obj[-1] = -1.0  # maximize M
    bounds = [(-1e13, 1e13)] * d_dim + [(-1e13, 1e13)]

    def make_A(ii):
        ww = w_s[ii]
        cols = [((ww >> b) & 1).astype(np.float64) for b in bits]
        cols.append(np.ones(len(ii), dtype=np.float64))
        return np.column_stack(cols)

    for it in range(25):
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
            return -1e18, 999.0, None, -1
        sol = res.x
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        # Evaluate exact full-domain slack!
        pred = np.full(len(w_s), bias_int, dtype=np.int64)
        for k_b, b in enumerate(bits):
            pred += ((w_s >> b) & 1).astype(np.int64) * d_int[k_b]
        slack = tol_s - np.abs(err_s + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        lp_M = float(sol[-1])
        if lp_M - min_slack < 2000.0:
            break
        # Add worst 200 violations
        worst_idx = np.argpartition(slack, 200)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, (d_int, bias_int), min_i + skip_low_x
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3)
    return min_slack, charge, (d_int, bias_int), min_i + skip_low_x


def main():
    t0 = time.time()
    print("Loading reference table (3,133,452 inputs)...", flush=True)
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    print(f"Loaded in {time.time()-t0:.2f}s.", flush=True)

    # First verify m=7 reproduces known ranges
    for m in (7, 8, 9):
        k, n, q, delta = norm_root_m(x, m)
        d_bits = 22 - m
        lim = 1 << (d_bits - 1)
        ok_d = (delta.min() >= -lim) and (delta.max() < lim)
        print(f"\n=== m={m} NORM+ROOT+CENTRE ===", flush=True)
        print(f"  q in [{q.min()}, {q.max()}] (v={m} bits), delta in [{delta.min()}, {delta.max()}] (fits {d_bits}b: {ok_d})", flush=True)
        r_ex = (np.sqrt(n.astype(np.float64)) - ((q << (10 - m)) + (1 << (9 - m)))) / ((q << (10 - m)) + (1 << (9 - m)))
        print(f"  |r_ex| max = {np.max(np.abs(r_ex)):.6e} (1/{1.0/np.max(np.abs(r_ex)):.2f})", flush=True)
        print(f"  max quad U-units = {np.max(r_ex**2) * (2**27):.2f}, max cubic U-units = {np.max(np.abs(r_ex)**3) * (2**27):.4f}", flush=True)

    # Detailed sweep for m=8!
    print("\n" + "="*70, flush=True)
    print("DETAILED PHASE 1 SWEEP FOR m = 8 (ALL 3,133,452 INPUTS)", flush=True)
    print("="*70, flush=True)
    k8, n8, q8, delta8 = norm_root_m(x, 8)

    # 1. Test DIV1 configs for m=8
    print("\n--- DIV1 (m=8, 16 rows -> 17-bit D) ---", flush=True)
    div1_configs = [
        ("F1=5 adapt14 (skip-equiv)", 5, 14),
        ("F1=5 adapt13", 5, 13),
        ("F1=5 adapt12", 5, 12),
        ("F1=5 adapt0 (all dm1)", 5, 0),
        ("F1=4 adapt14", 4, 14),
        ("F1=4 adapt12", 4, 12),
        ("F1=4 adapt0 (all dm1)", 4, 0),
        ("F1=3 adapt14", 3, 14),
        ("F1=3 adapt0 (all dm1)", 3, 0),
    ]
    c0_8 = (q8 << 2) + 2
    r_true_8 = (np.sqrt(n8.astype(np.float64)) - c0_8) / c0_8
    P_exact_8 = -r_true_8 * (2**26)

    good_d1 = {}
    for name, F1, au in div1_configs:
        _, D, w1 = div1_m(q8, delta8, 8, F1=F1, adapt_upto=au)
        D_ex = -(np.sqrt(n8.astype(np.float64)) - c0_8) * (2**15)
        err_D = D - D_ex
        print(f"  {name:28s}: wraps={w1:7d}, D in [{D.min():7d},{D.max():7d}], D-D_ex in [{err_D.min():+6.2f},{err_D.max():+6.2f}] (span {err_D.max()-err_D.min():.2f})", flush=True)
        if w1 == 0:
            good_d1[name] = (F1, au, D)

    # 2. Test DIV2 configs on best zero-wrap DIV1s
    print("\n--- DIV2 (m=8, 17 rows -> 18-bit P) ---", flush=True)
    div2_variants = [
        ("F2=1 mux17 (full)", 1, 17),
        ("F2=1 mux16", 1, 16),
        ("F2=1 mux15", 1, 15),
        ("F2=1 dm1 (telescoping!)", 1, 0),
        ("F2=0 mux17", 0, 17),
        ("F2=0 dm1 (NO u[-1]!)", 0, 0),
    ]
    good_P = {}
    for d1_name in ("F1=5 adapt14 (skip-equiv)", "F1=5 adapt13", "F1=5 adapt12", "F1=4 adapt14", "F1=4 adapt0 (all dm1)"):
        if d1_name not in good_d1:
            continue
        F1, au, D = good_d1[d1_name]
        # Apply CODE=(0,1,2) for k>=7 just like skip! (Wait: check k>=7 for x>=4)
        D_code = D ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k8 - 7, 0, 2)]
        for d2_name, F2, mu in div2_variants:
            _, P, w2 = div2_m(q8, D_code, 8, F2=F2, mux_upto=mu)
            err_P = 2.0 * (P - P_exact_8)
            tag = f"{d1_name.split()[0]}_{d1_name.split()[1]} + {d2_name}"
            print(f"  {tag:44s}: w2={w2:7d}, P in [{P.min():8d},{P.max():8d}], 2*(P-P_ex) in [{err_P.min():+6.2f},{err_P.max():+6.2f}] (span {err_P.max()-err_P.min():.2f})", flush=True)
            if w2 == 0 and (err_P.max() - err_P.min()) < 14.0:
                good_P[tag] = P

    # 3. Test FIVE + LIFT + BM_TAIL + Full-3.13M LP (33 rot AND 32 rot!)
    print("\n--- P->U + BM + FULL 3.13M RELAXED LP (33 rot & 32 rot) ---", flush=True)
    results = []
    # Check BM_HEAD init range first
    for p_tag, P in good_P.items():
        for L in (7, 8, 9):
            B = 18 - L
            for depth_u in (10, 11, 12):
                for cub in ("none", "1bit"):
                    for shift in (-2, -1, 0):
                        if cub == "1bit" and shift != -1:
                            continue
                        if depth_u == 10 and shift != 0:
                            continue
                        h = h_spec_m(8, L, depth_u, shift=shift, cubic_mode=cub)
                        T = P >> L
                        u = 2 * P + h[T + (1 << (B - 1))]
                        # Check U bounds and sign preservation!
                        if u.min() < -(1 << 18) or u.max() >= (1 << 18):
                            continue
                        if np.any((u ^ P) < 0):
                            continue
                        # Check carry C = (P_low + h_P) >> L
                        P_low = P & ((1 << L) - 1)
                        h_P = h[T + (1 << (B - 1))] >> 1
                        C_val = (P_low + h_P) >> L
                        C_min, C_max = int(C_val.min()), int(C_val.max())
                        # Check BM_HEAD init: |2^27 + u - 3*d*2^16| < d*2^16
                        d8 = 2 * q8 + 1
                        rem0 = (1 << 27) + u - 3 * d8 * (1 << 16)
                        init_ok = bool(np.all(np.abs(rem0) < (d8 << 16)))
                        # Run main_m8 (test mux_stop=3 first)
                        y, _, w_bm = main_m(q8, u, 8, mux_stop=3)
                        if w_bm > 0 or not init_ok:
                            continue
                        # Check y bounds (26 bits: [2^25, 2^26))
                        y_min, y_max = int(y.min()), int(y.max())
                        w_obs = observable(y, k8)
                        m33, ch33, _, wx33 = solve_lp_margin(w_obs, target, tol, n_rot=33, skip_low_x=4)
                        m32, ch32, _, wx32 = solve_lp_margin(w_obs, target, tol, n_rot=32, skip_low_x=4) if m33 > 20_000_000 else (-1, 999.0, None, -1)
                        row = dict(
                            front=p_tag, L=L, B=B, depth_u=depth_u, cub=cub, shift=shift,
                            hP_range=[int(h_P.min()), int(h_P.max())],
                            C_range=[C_min, C_max],
                            y_bits_ok=(y_min >= (1 << 25) and y_max < (1 << 26)),
                            m33=int(m33), ch33=round(ch33, 3), wx33=int(wx33),
                            m32=int(m32), ch32=round(ch32, 3), wx32=int(wx32),
                        )
                        results.append(row)
                        if m33 > 0:
                            print(
                                f"  PASS {p_tag:38s} L={L} d={depth_u} c={cub:4s} sh={shift:+d} "
                                f"hP=[{h_P.min():3d},{h_P.max():3d}] C=[{C_min},{C_max}] "
                                f"M33={m33/1e6:7.2f}M ({ch33:6.2f}T) | M32={m32/1e6:7.2f}M ({ch32:6.2f}T)",
                                flush=True,
                            )

    # Also test mux_stop in BM_TAIL on top winner!
    passing = [r for r in results if r["m33"] > 0]
    print(f"\nTotal passing m=8 configs: {len(passing)} / {len(results)}", flush=True)

    # Quick screen for m=9!
    print("\n" + "="*70, flush=True)
    print("QUICK SCREEN FOR m = 9 (ALL 3,133,452 INPUTS)", flush=True)
    print("="*70, flush=True)
    k9, n9, q9, delta9 = norm_root_m(x, 9)
    for F1, au in [(5, 13), (4, 13), (4, 0)]:
        _, D9, w1_9 = div1_m(q9, delta9, 9, F1=F1, adapt_upto=au)
        D9c = D9 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k9 - 7, 0, 2)]
        for F2, mu in [(1, 16), (1, 0), (0, 0)]:
            _, P9, w2_9 = div2_m(q9, D9c, 9, F2=F2, mux_upto=mu)
            if w1_9 > 0 or w2_9 > 0:
                print(f"  m=9 F1={F1} au={au} F2={F2} mu={mu}: w1={w1_9} w2={w2_9}", flush=True)
                continue
            for L in (7, 8, 9):
                B = 17 - L
                h9 = h_spec_m(9, L, depth_u=9, shift=-1, cubic_mode="none")
                T9 = P9 >> L
                u9 = 2 * P9 + h9[T9 + (1 << (B - 1))]
                if u9.min() < -(1 << 17) or u9.max() >= (1 << 17) or np.any((u9 ^ P9) < 0):
                    continue
                P_low9 = P9 & ((1 << L) - 1)
                hP9 = h9[T9 + (1 << (B - 1))] >> 1
                C9 = (P_low9 + hP9) >> L
                y9, _, w_bm9 = main_m(q9, u9, 9, mux_stop=3)
                if w_bm9 > 0:
                    continue
                w_obs9 = observable(y9, k9)
                m33, ch33, _, _ = solve_lp_margin(w_obs9, target, tol, n_rot=33, skip_low_x=4)
                m32, ch32, _, _ = solve_lp_margin(w_obs9, target, tol, n_rot=32, skip_low_x=4) if m33 > 20_000_000 else (-1, 999.0, None, -1)
                print(
                    f"  m=9 F1={F1} au={au:2d} F2={F2} mu={mu:2d} L={L} hP=[{hP9.min():3d},{hP9.max():3d}] C=[{C9.min()},{C9.max()}] "
                    f"M33={m33/1e6:7.2f}M ({ch33:6.2f}T) | M32={m32/1e6:7.2f}M ({ch32:6.2f}T)",
                    flush=True,
                )

    (HERE / "phase1_oracle_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
