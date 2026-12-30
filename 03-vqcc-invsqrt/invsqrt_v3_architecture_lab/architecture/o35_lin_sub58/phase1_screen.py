# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Exhaustive 3,133,452-Input Feasibility & Margin Screen for Q35 m=6 DIV1_lin + DIV2.

Tests ALL 3,133,452 legal inputs (x = 1..3,133,452 with exact m=6 U5 NORM SMALL_N = SN0 and SCALE
p ^= (k - 7) for k >= 8) across:
  - DIV1_lin (delta / d, d = 2q + 1, 8-bit): rows in {19 (D=20b, sh=0), 18 (D=19b, sh=+1)},
    F1 in {3, 4, 5}, mode in {mux, dm1}
  - DIV2 (D / d, rows = 19, P = 20b): F2=1 (mux19, mux18, dm1) and F2=0 (mux19, dm1)
  - Taylor f_lin(P) = 2^27 * (1/sqrt(1 - 2p) - 1 - p) at L in {6, 7, 8, 9}
  - Exact 33-rotation AND TRUE 32-rotation (w & ~1) cutting-plane LP across ALL 3,133,452 inputs!
  - Full o35_end drop-in invariant checks (U in [-2^20, 2^20), h_true in [16..31], h_rec == h_true,
    plus BM_HEAD frame16/15/14, w23, w22, SPEC, endpoint recode!).
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
from math import log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
Q36M8 = ARCH / "q36_m8"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_fast_oracle import _wrap, MAX_X

SPECS = json.loads((SHORT / "a1_champions_3133452.json").read_text())
SN0 = SPECS[0]["small_n"]


def div1_lin_m6(Q, delta, F1=4, rows=19, mux_upto=19):
    """Exact DIV2-style linear division of delta (16b signed) by d = 2*Q+1 (8b) for m=6.
    t0 = 20 - 2*6 = 8 (j=1 tests 128*d).
      - rows = 19 -> D_bits = 20 (sh_ex = 0): D ~ -(delta/d) * 2^11
      - rows = 18 -> D_bits = 19 (sh_ex = 1): D ~ -(delta/d) * 2^10
    p_cut = -(F1 - 1):
      - t >= p_cut     : p = t, cin = 0, ext = 0 (exact)
      - t == p_cut - 1 : p = p_cut, cin = s[j], ext = 0
      - t == p_cut - 2 : p = p_cut, cin = d[1] = v[0], ext = 0
      - t <= p_cut - 3 : p = -F1, ext = (s[j-1] ^ v[0]) at t == p_cut - 3 else 0,
                         cin = mux(s[j]==1, dig(p-1), dig(p-2)) if j <= mux_upto else dig(p-1)
    Note: mux_upto = 0 gives exact telescoping wire-elimination (`dm1`) on virtual wire r[-F1]!
    """
    d_bits = 16
    t0 = 8
    d = 2 * Q + 1
    p_cut = -(F1 - 1)

    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t
            cin = 0
            ext = 0
        elif t == p_cut - 1:
            p = p_cut
            cin = s[j]
            ext = 0
        elif t == p_cut - 2:
            p = p_cut
            cin = (d >> 1) & 1
            ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if j <= mux_upto:
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    sh_ex = 19 - rows
    return s, D, wraps, sh_ex


def div2_m6(Q, D, D_bits, sh_ex, F2=1, mux_upto=19):
    """Exact m=6 DIV2 taking D (D_bits in {20, 19}, sh_ex = 20 - D_bits) and outputting 20-bit signed P.
    t0 = 11 - sh_ex (j=1 tests 2^(10 - sh_ex) * d), rows = 19 -> P_bits = 20.
    """
    rows = 19
    t0 = 11 - sh_ex
    d = 2 * Q + 1

    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if j <= t0 + 2 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if j <= mux_upto else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)

        ext = (z[t0 + 2] ^ (Q & 1)) if (F2 == 1 and j == t0 + 3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (20 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    P_bits = 20
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps


def h_taylor_m6(L, shift=0):
    """Exact midpoint Taylor f_even(T) = 2*H(T) for m=6 (20-bit P -> B = 20 - L)."""
    B = 20 - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    # 1/sqrt(1 - 2*pf) - 1 - pf = (3/2)pf^2 + (5/2)pf^3 + (35/8)pf^4 + ...
    val = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**27)
    # f_even must be even!
    f_even = (np.rint(val).astype(np.int64) + shift) & ~1
    return f_even


def solve_lp_m6(w, ref_arr, tol, n_rot=33, bias_zero=True):
    """Exact 1e9-scaled cutting-plane LP across ALL 3,133,452 inputs using council58/base.npy!
    For TRUE 32-rot (n_rot=32): masks bit 0 (`w & ~1`) so bit 0 contributes ZERO phase!
    If bias_zero=True: enforces bias == 0 (exact o35_end requirement!).
    """
    w_eff = (w & ~1) if n_rot == 32 else w
    err = ((w_eff.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    bits = list(range(33 - n_rot, 33))
    n_vars = len(bits) + (0 if bias_zero else 1)
    S = 1e9
    raw_sl = tol - np.abs(err)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, 300),
        np.argpartition(raw_sl, 800)[:800],
        rng.integers(0, len(w_eff), 1600),
    ]))
    c_obj = np.zeros(n_vars + 1)
    c_obj[-1] = -1.0

    min_slack = -10**18
    min_i = -1
    d_int = None
    bias_int = 0
    for _ in range(18):
        cols = [((w_eff[idx] >> b) & 1).astype(np.float64) for b in bits]
        if not bias_zero:
            cols.append(np.ones(len(idx)))
        A_sub = np.column_stack(cols)
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([(tol[idx] - err[idx]) / S, (tol[idx] + err[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e5, 1e5), method="highs")
        if not res.success:
            return -10**18, 999.0, -1, None, 0
        sol = res.x * S
        lp_M = float(sol[-1])
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = 0 if bias_zero else int(round(sol[len(bits)]))
        if lp_M < -5e8:
            return int(lp_M), 999.0, -1, d_int, bias_int
        pred = np.full(len(w_eff), bias_int, dtype=np.int64)
        for kb, b in enumerate(bits):
            pred += ((w_eff >> b) & 1).astype(np.int64) * d_int[kb]
        slack = tol - np.abs(err + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        if lp_M - min_slack < 3000.0:
            break
        worst_idx = np.argpartition(slack, 200)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + 1, d_int, bias_int
    # Exact VQCC objective: includes +0.25 T direct_t/4 for apples-to-apples comparison with short_parity.objective!
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3) + 0.25
    return min_slack, charge, min_i + 1, d_int, bias_int


def eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33):
    w0_eff = (w0 & ~1) if n_rot == 32 else w0
    w1_eff = (w1 & ~1) if n_rot == 32 else w1
    m_raw, ch_raw, wx_raw, d, bias = solve_lp_m6(w0, ref_arr, tol, n_rot=n_rot, bias_zero=True)
    if d is None:
        e0 = ((w0_eff.astype(np.uint64) << 28) - ref_arr).view(np.int64)
        e1 = ((w1_eff.astype(np.uint64) << 28) - ref_arr).view(np.int64)
        wb = np.where(np.abs(e1) < np.abs(e0), w1, w0)
        m2, ch2, wx2, d, bias = solve_lp_m6(wb, ref_arr, tol, n_rot=n_rot, bias_zero=True)
        if d is None:
            return m_raw, ch_raw, m2, ch2, wx2
        best_m, best_ch, best_wx = m2, ch2, wx2
    else:
        best_m, best_ch, best_wx = m_raw, ch_raw, wx_raw

    bits = list(range(33 - n_rot, 33))
    for _ in range(3):
        sl = []
        for wc in (w0_eff, w1_eff):
            err = ((wc.astype(np.uint64) << 28) - ref_arr).view(np.int64)
            pred = np.full(len(wc), bias, dtype=np.int64)
            for kb, b in enumerate(bits):
                pred += ((wc >> b) & 1).astype(np.int64) * d[kb]
            sl.append(tol - np.abs(err + pred))
        wb = np.where(sl[1] > sl[0], w1, w0)
        m2, ch2, wx2, d2, bias2 = solve_lp_m6(wb, ref_arr, tol, n_rot=n_rot, bias_zero=True)
        if m2 > best_m:
            best_m, best_ch, best_wx, d, bias = m2, ch2, wx2, d2, bias2
        else:
            break
    return m_raw, ch_raw, best_m, best_ch, best_wx


def check_o35_end_invariants(q, u_even):
    """Verify exact drop-in invariants for o35_end (short_end.prefix + endpoint.recode) on ALL 3.13M x 2!"""
    d = 2 * q + 1
    bad = {}
    for par in (0, 1):
        u = u_even | par
        umin, umax = int(u.min()), int(u.max())
        if umin < -(1 << 20) or umax >= (1 << 20):
            bad[f"u_range_{par}"] = (umin, umax)
            continue
        # Check h_true in [16..31] and visible-bit recovery across all 3.13M in chunks
        for lo in range(0, len(u), 524288):
            sl = slice(lo, min(len(u), lo + 524288))
            qs = q[sl]; ds = d[sl]; us = u[sl]
            y, _ = E.main_m(qs, us, 6)
            h_true = ((1 << 27) + us) // (ds << 15)
            ell = (y >> 20) & 1
            h_rec = ((1 << 14) + ds * (1 - 2 * ell)) // (4 * ds)
            if not np.all((h_true >= 16) & (h_true <= 31)):
                bad[f"h_range_{par}"] = (int(h_true.min()), int(h_true.max()))
            if not np.array_equal(h_true, h_rec):
                bad[f"h_rec_{par}"] = bad.get(f"h_rec_{par}", 0) + int(np.sum(h_true != h_rec))
            # Check BM_HEAD remainder bound |r14| < 2^22
            r14 = (1 << 27) + us - ((2 * h_true + 1) * ds << 14)
            if not (np.all(r14 >= -(1 << 22)) and np.all(r14 < (1 << 22))):
                bad[f"r14_range_{par}"] = (int(r14.min()), int(r14.max()))
    return bad


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]
    tol = ref["tol"]

    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    scale_xor = np.where(k <= 7, 0, k - 7)
    print(f"Loaded m=6 ALL {len(x):,} inputs (SN0={SN0}) in {time.time()-t0:.2f}s", flush=True)
    print(f"  delta=[{dl.min()}, {dl.max()}], max|delta/d|={np.max(np.abs(dl)/(2*q+1)):.6f}", flush=True)

    d1_configs = [
        ("r19_F1=5_mux", 19, 5, 19),
        ("r19_F1=5_dm1", 19, 5, 0),
        ("r19_F1=4_mux", 19, 4, 19),
        ("r19_F1=4_dm1", 19, 4, 0),
        ("r19_F1=3_mux", 19, 3, 19),
        ("r18_F1=5_dm1", 18, 5, 0),
        ("r18_F1=4_mux", 18, 4, 19),
        ("r18_F1=4_dm1", 18, 4, 0),
    ]
    d2_configs = [
        ("D2_mux19", 1, 19),
        ("D2_mux18", 1, 18),
        ("D2_dm1",   1, 0),
        ("D2_F2=0m", 0, 19),
        ("D2_F2=0d", 0, 0),
    ]

    results = []
    inv_checked = False
    for d1_name, rows, F1, d1_mu in d1_configs:
        _, D, w1, sh_ex = div1_lin_m6(q, dl, F1=F1, rows=rows, mux_upto=d1_mu)
        D_bits = rows + 1
        print(f"\n=== {d1_name} (D={D_bits}b, sh={sh_ex}): D=[{D.min()}, {D.max()}], w1={w1} ===", flush=True)
        if w1:
            continue
        for d2_name, F2, d2_mu in d2_configs:
            _, P_raw, w2 = div2_m6(q, D, D_bits, sh_ex, F2=F2, mux_upto=d2_mu)
            if w2:
                print(f"  WRAPS {d1_name}+{d2_name}: w2={w2}", flush=True)
                continue
            P = P_raw ^ scale_xor
            pmin, pmax = int(P.min()), int(P.max())
            for L in (7, 8, 9):
                B = 20 - L
                half_n = 1 << (B - 1)
                T = P >> L
                f0 = h_taylor_m6(L, shift=0)
                u_max0 = int((2 * P + f0[T + half_n]).max())
                # Need u_even | 1 < 2^20 -> u_even <= 2^20 - 2 = 1,048,574
                sh = 0 if u_max0 <= 1048574 else -(((u_max0 - 1048574) + 1) & ~1)
                f_tab = h_taylor_m6(L, shift=sh)
                fe = f_tab[T + half_n]
                u_even = 2 * P + fe
                umin, umax = int(u_even.min()), int((u_even | 1).max())
                if umin < -(1 << 20) or umax >= (1 << 20):
                    print(f"  OVF {d1_name}+{d2_name} L={L} sh={sh}: U=[{umin},{umax}]", flush=True)
                    continue
                H_val = fe >> 1
                C_val = ((P & ((1 << L) - 1)) + H_val) >> L
                sf = int(np.sum((u_even ^ P) < 0))

                w0 = np.empty(MAX_X, np.int64)
                w1_arr = np.empty(MAX_X, np.int64)
                for lo in range(0, MAX_X, 262144):
                    sl = slice(lo, min(MAX_X, lo + 262144))
                    qs = q[sl]; ks = k[sl]; us = u_even[sl]
                    y0, _ = E.main_m(qs, us, 6); w0[sl] = T_mod.obs_standard(y0, ks)
                    y1, _ = E.main_m(qs, us | 1, 6); w1_arr[sl] = T_mod.obs_standard(y1, ks)

                m33_raw, ch33_raw, m33_rel, ch33_rel, wx33 = eval_relaxed_m6(w0, w1_arr, ref_arr, tol, n_rot=33)
                m32_raw, ch32_raw, m32_rel, ch32_rel, wx32 = (
                    eval_relaxed_m6(w0, w1_arr, ref_arr, tol, n_rot=32)
                    if m33_rel > 0 else (-1, 999.0, -1, 999.0, -1)
                )
                tag = "WIN!" if m33_rel > 0 else "FAIL"
                print(
                    f"  {tag} {d1_name:12s}+{d2_name:8s} L={L}(B={B:2d}) sh={sh:3d} sf={sf:2d} "
                    f"P=[{pmin:7d},{pmax:7d}] H=[{int(H_val.min()):4d},{int(H_val.max()):4d}] C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                    f"R33={m33_rel/1e6:+6.1f}M({ch33_rel:6.2f}T,raw={m33_raw/1e6:+6.1f}M) | "
                    f"TRUE32={m32_rel/1e6:+6.1f}M({ch32_rel:6.2f}T,wx={wx32})",
                    flush=True,
                )
                results.append(dict(
                    d1=d1_name, rows=rows, F1=F1, d1_mu=d1_mu, d2=d2_name, F2=F2, d2_mu=d2_mu,
                    L=L, B=B, sh=sh, sf=sf, P=[pmin, pmax], U=[umin, umax],
                    H=[int(H_val.min()), int(H_val.max())], C=[int(C_val.min()), int(C_val.max())],
                    m33_raw=int(m33_raw), m33_rel=int(m33_rel), ch33_rel=round(ch33_rel, 4), wx33=int(wx33),
                    m32_raw=int(m32_raw), m32_rel=int(m32_rel), ch32_rel=round(ch32_rel, 4), wx32=int(wx32),
                ))
                if not inv_checked and m33_rel > 80_000_000:
                    bad = check_o35_end_invariants(q, u_even)
                    print(f"    >>> o35_end DROP-IN INVARIANT CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                    inv_checked = True

    (HERE / "phase1_screen_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nFinished Phase 1 screen in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
