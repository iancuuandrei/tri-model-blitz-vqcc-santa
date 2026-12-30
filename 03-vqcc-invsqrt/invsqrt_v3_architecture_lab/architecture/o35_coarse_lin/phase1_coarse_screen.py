# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Exhaustive 3,133,452-Input Screen for Q = 35, m = 6 Coarse-U (P_20 / P_19 / P_18)
+ grid/late.py + DIV1_lin & j6_1 Continued-Root + Quick m = 5 Precision & Budget Check.
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
from math import log2, pi
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_screen import _wrap, eval_relaxed_m6, solve_lp_m6, check_o35_end_invariants, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param


def div2_m6_rows(Q, D, rows=19, F2=1, mux_upto=19, j12_mode="s"):
    """Exact m=6 DIV2 taking 20-bit signed D and running `rows` in {19, 18, 17} steps -> (rows+1)-bit signed P.
    - rows = 19 -> 20-bit P_20 (unit = 2 in U)
    - rows = 18 -> 19-bit P_19 (unit = 4 in U)
    - rows = 17 -> 18-bit P_18 (unit = 8 in U)
    Note: when rows <= 18 and F2 = 0, u[0] is ALREADY a fractional guard bit relative to P_19 (no u[-1] alloc!).
    """
    t0 = 11
    d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        p = (t if t >= 0 else 0) if F2 == 0 else (t if t >= 0 else (0 if j <= t0 + 2 else -1))
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j] if j12_mode == "s" else (1 - z[j])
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

    P_bits = rows + 1
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps


def h_taylor_coarse_m6(step_bits, L_eff, mode="lin", shift_h=0):
    """Exact midpoint Taylor H_step(T) for m=6 at U-step = 2^step_bits (step_bits in {1, 2, 3}):
      - step_bits = 1: P_20 (20b), U_base = 2*(P_20 + H_20)
      - step_bits = 2: P_19 (19b), U_base = 4*(P_19 + H_19) + off
      - step_bits = 3: P_18 (18b), U_base = 8*(P_18 + H_18) + off
    `L_eff` is the shift on P_bits (so B = P_bits - L_eff = 21 - step_bits - L_eff).
    Note: T = P >> L_eff covers the SAME cell width in p as L_20 = L_eff + (step_bits - 1)!
    For `mode == 'lin'` (DIV1_lin): 1/sqrt(1 - 2p) - 1 - p = (3/2)p^2 + (5/2)p^3 + (35/8)p^4 + ...
    For `mode == 'cr'`  (j6_1 CR):  1/(1 - t) - 1 - t = t^2 / (1 - t) = t^2 + t^3 + t^4 + ...
    Returns H_tab (int64, in units of 2^step_bits in U!).
    """
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    t = np.arange(-hn, hn, dtype=np.int64)
    # P_mid = (t + 0.5) * 2^L_eff; in P_20 units that's P_mid * 2^(step_bits - 1).
    # p_frac = P_20_mid / 2^26 = (t + 0.5) * 2^(L_eff + step_bits - 1 - 26)
    pf = (t.astype(np.float64) + 0.5) * (2.0 ** (L_eff + step_bits - 27))
    if mode == "lin":
        # U_ho = 2^27 * (1/sqrt(1 - 2*pf) - 1 - pf)
        u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
    else:
        # U_ho = 2^27 * pf^2 / (1 - pf)
        u_ho = (pf * pf / (1.0 - pf)) * (2.0 ** 27)
    # Convert U_ho to units of 2^step_bits:
    h_tab = np.rint(u_ho / (2.0 ** step_bits)).astype(np.int64) + shift_h
    return h_tab


def eval_u_full_3m(q, k, u_even, ref_arr, tol, u_alt=None):
    """Evaluate exact 3,133,452-input RAW (`u_even`) and RELAXED (`u_even` vs `u_alt` = `u_even ^ 1`) 33-rot LP!"""
    if u_alt is None:
        u_alt = u_even ^ 1
    w0 = np.empty(MAX_X, np.int64)
    w1 = np.empty(MAX_X, np.int64)
    for lo in range(0, MAX_X, 262144):
        sl = slice(lo, min(MAX_X, lo + 262144))
        y0, _ = E.main_m(q[sl], u_even[sl], 6)
        w0[sl] = T_mod.obs_standard(y0, k[sl])
        y1, _ = E.main_m(q[sl], u_alt[sl], 6)
        w1[sl] = T_mod.obs_standard(y1, k[sl])
    m_raw, ch_raw, m_rel, ch_rel, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
    return m_raw, ch_raw, m_rel, ch_rel, wx


def eval_u_probe(q, k, u_even, ref_arr, tol, p_idx, u_alt=None):
    if u_alt is None:
        u_alt = u_even ^ 1
    y0, _ = E.main_m(q[p_idx], u_even[p_idx], 6)
    w0 = T_mod.obs_standard(y0, k[p_idx])
    y1, _ = E.main_m(q[p_idx], u_alt[p_idx], 6)
    w1 = T_mod.obs_standard(y1, k[p_idx])
    return eval_relaxed_m6(w0, w1, ref_arr[p_idx], tol[p_idx], n_rot=33)


def screen_coarse_case(label, q, k, P_raw, step_bits, L_eff, mode, scale_mode, ref_arr, tol, p_idx):
    """Test a candidate (P_raw, step_bits, L_eff, mode, scale_mode) with optimal offset on probe -> full 3.13M!
    scale_mode:
      - 'p_xor'  : P = P_raw ^ (0, 1, 2), U = (P + H) << step_bits | off_even (standard SCALE on P)
      - 'u_tag'  : P = P_raw (unperturbed!), U = ((P + H) << step_bits) ^ tag_k ^ off (SCALE in U[0..1]!)
                   where tag_k = 0 (k<=7), 1 (k=8), 3 (k=9).
      - 'u0_p0'  : P = P_raw ^ [k==9], U = ((P + H) << step_bits) ^ [k>=8] ^ off (U[0]=h, U[1]=const delayed!)
    """
    step = 1 << step_bits
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    if scale_mode == "p_xor":
        P = P_raw ^ np.where(k <= 7, 0, k - 7)
        tag = np.zeros_like(k)
    elif scale_mode == "u_tag":
        P = P_raw
        tag = np.where(k <= 7, 0, np.where(k == 8, 1, 3))
    elif scale_mode == "u0_p0":
        P = P_raw ^ (k == 9).astype(np.int64)
        tag = (k >= 8).astype(np.int64)
    else:
        raise ValueError(scale_mode)

    T = P >> L_eff
    H0 = h_taylor_coarse_m6(step_bits, L_eff, mode=mode, shift_h=0)
    # Center offset in U-units: for step=4, off_even in {0, 2} + shift_h in {-1, 0, 1};
    # for step=8, off_even in {0, 2, 4, 6} + shift_h in {-1, 0, 1}.
    best = None
    off_list = [0] if step_bits == 1 else ([0, 2] if step_bits == 2 else [0, 2, 4, 6])
    sh_list = [-1, 0, 1] if step_bits >= 2 else [-1, 0, 1]
    for sh_h in sh_list:
        H_tab = H0 + sh_h
        Hv = H_tab[T + hn]
        base = (P + Hv) << step_bits
        for off in off_list:
            u0 = (base + off) ^ tag
            u_alt = u0 ^ 1
            if int(np.minimum(u0, u_alt).min()) < -(1 << 20) or int(np.maximum(u0, u_alt).max()) >= (1 << 20):
                continue
            mr, cr, mrel, crel, _ = eval_u_probe(q, k, u0, ref_arr, tol, p_idx, u_alt=u_alt)
            if best is None or mrel > best[0]:
                best = (mrel, mr, sh_h, off, H_tab, u0, u_alt, Hv)

    if best is None:
        print(f"  [OVF ] {label:48s}", flush=True)
        return None

    pm_rel, pm_raw, sh_h, off, H_tab, u0, u_alt, Hv = best
    C_v = ((P & ((1 << L_eff) - 1)) + Hv) >> L_eff
    if pm_rel <= -80_000_000:
        print(
            f"  [FAIL] {label:48s} sh={sh_h:+d} off={off} H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] "
            f"C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | probe_R33={pm_rel/1e6:+7.1f}M (raw={pm_raw/1e6:+7.1f}M)",
            flush=True,
        )
        return dict(label=label, status="probe_fail", probe_rel=int(pm_rel), probe_raw=int(pm_raw),
                    H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())], sh_h=sh_h, off=off)

    # Full 3,133,452-input exact LP!
    mr, cr, mrel, crel, wx = eval_u_full_3m(q, k, u0, ref_arr, tol, u_alt=u_alt)
    # Also check raw with u_alt (const bit 0 = 1 vs 0)
    mr1, cr1, _, _, _ = solve_lp_m6(
        T_mod.obs_standard(E.main_m(q[p_idx], u_alt[p_idx], 6)[0], k[p_idx]),
        ref_arr[p_idx], tol[p_idx], n_rot=33, bias_zero=True
    )
    # Check x>=4 only if fails on x=1..3
    x4_note = ""
    if mrel <= 0 and wx <= 3:
        m4_raw, _, m4_rel, _, wx4 = eval_u_probe(q[3:], k[3:], u0[3:], ref_arr[3:], tol[3:],
                                                  np.arange(0, len(q) - 3, 29), u_alt=u_alt[3:])
        x4_note = f" [x>=4 probe={m4_rel/1e6:+.1f}M]"
    inv_bad = check_o35_end_invariants(q, u0 & ~1) if mrel > 0 else {}
    status = "WIN!" if mrel > 0 else "FAIL"
    print(
        f"  [{status}] {label:48s} sh={sh_h:+d} off={off} H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] "
        f"C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | "
        f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW0={mr/1e6:+6.1f}M({cr:6.2f}T) wx={wx} bad={inv_bad}{x4_note}",
        flush=True,
    )
    return dict(
        label=label, status=status, step_bits=step_bits, L_eff=L_eff, mode=mode, scale_mode=scale_mode,
        sh_h=sh_h, off=off, H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())],
        m33_rel=int(mrel), ch33_rel=round(crel, 4), m33_raw=int(mr), ch33_raw=round(cr, 4),
        wx=int(wx), inv_bad=inv_bad,
    )


def screen_m5_quick(ref_arr, tol):
    """Quick exact precision & budget screen for m = 5 (q in [32..63], d in [65..127], c = 16*d) on Q = 35!"""
    print("\n================ TRACK C: QUICK m = 5 PRECISION & BUDGET SCREEN ================", flush=True)
    # Stratified 80k probe set covering ALL x <= 4096 + boundaries + random
    xs = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(4097, MAX_X + 1, 39, dtype=np.int64),
    ]))
    # Use reciprocal's or SN0 small_n? For m=5 check x >= 4 first so small_n doesn't distort!
    xs4 = xs[xs >= 4]
    k, n, q, dl = E.norm_root_m(xs4, 5)
    d = 2 * q + 1
    c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    # Exact U for m = 5: y = (2^27 + U) * 2^5 / d -> 1/sqrt(1 + eps) = 1 + U / 2^27
    # Wait: check max |U|! |eps| <= 1/32 -> |1/sqrt(1+eps) - 1| <= 1/64 -> |U| <= 2^21 (22-bit signed U!)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)
    U_lin = -0.5 * eps * (2.0 ** 27)
    U_ho_lin = U_exact - U_lin
    # For continued-root alpha=1: t = 1 - sqrt(1 + eps) approx -eps/2 + eps^2/8, U_ho_cr = 2^27 * t^2 / (1 - t)
    t_cr = 1.0 - np.sqrt(1.0 + eps)
    U_ho_cr = (2.0 ** 27) * (t_cr ** 2) / (1.0 - t_cr)
    print(f"  m=5 (x>=4, N={len(xs4):,}): q=[{q.min()},{q.max()}], d=[{d.min()},{d.max()}], delta=[{dl.min()},{dl.max()}]", flush=True)
    print(f"  U_exact=[{U_exact.min():.1f}, {U_exact.max():.1f}] (22b limit: +/-{1<<21:,})", flush=True)
    print(f"  DIV1_lin HO: U_ho_lin=[{U_ho_lin.min():.1f}, {U_ho_lin.max():.1f}] (H_21 = U_ho/2 up to {U_ho_lin.max()/2:.1f}, cubic ~ +/-{2.5*(1/65)**3*(1<<26):.1f} H!)", flush=True)
    print(f"  CR (a=1) HO: U_ho_cr =[{U_ho_cr.min():.1f}, {U_ho_cr.max():.1f}] (H_21 = U_ho/2 up to {U_ho_cr.max()/2:.1f}, cubic ~ +/-{(1/65)**3*(1<<26):.1f} H!)", flush=True)

    # Check exact U_exact quantized to step 2, 4, 8 in E.main_m(q, u, 5) vs tol!
    ref4 = ref_arr[xs4 - 1]
    tol4 = tol[xs4 - 1]
    for step_bits in (1, 2, 3):
        step = 1 << step_bits
        u_q = (np.rint(U_exact / step).astype(np.int64)) * step
        y0, _ = E.main_m(q, u_q, 5)
        w0 = T_mod.obs_standard(y0, k)
        y1, _ = E.main_m(q, u_q ^ 1, 5)
        w1 = T_mod.obs_standard(y1, k)
        mr, cr, mrel, crel, wx = eval_relaxed_m6(w0, w1, ref4, tol4, n_rot=33)
        print(f"  m=5 IDEAL U_exact step={step} (U={22-step_bits}b+low): RAW={mr/1e6:+6.1f}M({cr:6.2f}T) | REL33={mrel/1e6:+6.1f}M({crel:6.2f}T)", flush=True)

    # Check actual DIV1_lin (delta / d) + DIV2 (D / d) for m = 5!
    # Wait: |delta| <= 2*c*w0 + w0^2 = 2^9 * d + 2^8 -> |delta/d| <= 516 -> needs K=10 (2^10=1024), rows1 = 20 -> D is 21b!
    # Check wraps & P accuracy for DIV1_lin (rows1=20, D=21b, F1=4,5) + DIV2 (rows2=20 -> P=21b, or rows2=19 -> P=20b)!
    for F1 in (5, 4):
        s, D, K_top, rows1, w1 = E.div1_alpha0_linear(q, dl, 5, F1=F1, delta_shift=0)
        p_base = rows1 - 5 - 1  # = 14
        for rows2 in (20, 19, 18):
            _, P_r, w2 = E.div2_general(q, D, 5, p_base=p_base, rows2=rows2, F2=1)
            step_bits = 21 - rows2  # rows2=20 -> P=21b (step=2, sb=1); rows2=19 -> P=20b (step=4, sb=2); rows2=18 -> P=19b (step=8, sb=3)
            # Exact Taylor HO from P_r (exact float to test precision wall first!)
            pf = P_r.astype(np.float64) * (2.0 ** (step_bits - 27))
            u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
            step = 1 << step_bits
            H_ex = np.rint(u_ho / step).astype(np.int64)
            u_test = ((P_r + H_ex) << step_bits)
            ovf = int(np.sum((u_test < -(1 << 21)) | (u_test >= (1 << 21))))
            y0, _ = E.main_m(q, u_test, 5); w0 = T_mod.obs_standard(y0, k)
            y1, _ = E.main_m(q, u_test ^ 1, 5); w1_a = T_mod.obs_standard(y1, k)
            mr, cr, mrel, crel, _ = eval_relaxed_m6(w0, w1_a, ref4, tol4, n_rot=33)
            print(
                f"  m=5 DIV1_lin F1={F1} r1={rows1}(D={rows1+1}b,w1={w1}) + D2 r2={rows2}(P={rows2+1}b,step={step},w2={w2}) "
                f"ovf={ovf} H=[{H_ex.min()},{H_ex.max()}] | RAW={mr/1e6:+6.1f}M | REL33={mrel/1e6:+6.1f}M({crel:6.2f}T)",
                flush=True,
            )

    # Also check m = 5 alpha=1 continued-root DIV1 (rows1 = 19 -> D = 20b) + DIV2 (rows2 = 20, 19, 18)!
    for F1 in (5, 4):
        s, _, w1 = E.div1_alpha1_fixed(q, dl, 5, F1=F1, rows=19)
        D = E.div2_dividend_m(s, 19)
        for rows2 in (20, 19, 18):
            _, P_r, w2 = E.div2_general(q, D, 5, p_base=13, rows2=rows2, F2=1)
            step_bits = 21 - rows2
            step = 1 << step_bits
            pf = P_r.astype(np.float64) * (2.0 ** (step_bits - 27))
            u_ho = (2.0 ** 27) * (pf * pf / (1.0 - pf))
            H_ex = np.rint(u_ho / step).astype(np.int64)
            u_test = ((P_r + H_ex) << step_bits)
            ovf = int(np.sum((u_test < -(1 << 21)) | (u_test >= (1 << 21))))
            y0, _ = E.main_m(q, u_test, 5); w0 = T_mod.obs_standard(y0, k)
            y1, _ = E.main_m(q, u_test ^ 1, 5); w1_a = T_mod.obs_standard(y1, k)
            mr, cr, mrel, crel, _ = eval_relaxed_m6(w0, w1_a, ref4, tol4, n_rot=33)
            print(
                f"  m=5 CR(a=1)  F1={F1} r1=19(D=20b,w1={w1}) + D2 r2={rows2}(P={rows2+1}b,step={step},w2={w2}) "
                f"ovf={ovf} H=[{H_ex.min()},{H_ex.max()}] | RAW={mr/1e6:+6.1f}M | REL33={mrel/1e6:+6.1f}M({crel:6.2f}T)",
                flush=True,
            )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]
    tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, MAX_X, 37)])
    print(f"Loaded ALL {len(x):,} m=6 inputs in {time.time()-t0:.2f}s.", flush=True)

    all_res = []

    # =========================================================================
    # TRACK A: m = 6 DIV1_lin with P_20 (step 2), P_19 (step 4), P_18 (step 8)
    # =========================================================================
    print("\n================ TRACK A: m = 6 DIV1_lin (P_20 / P_19 / P_18) ================", flush=True)
    d1_configs = [
        ("F1=5_mux_s",   5, 19, "s"),
        ("F1=5_dm1_1ms", 5, 0,  "1ms"),
    ]
    D_map = {}
    for nm, F1, mu, jp1 in d1_configs:
        _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=mu, jpre1_mode=jp1)
        assert not w1
        D_map[nm] = D

    # Test P_19 (rows=18) and P_18 (rows=17) across D2 modes: mux18/mux17/dm1 AND F2=0!
    lin_tests = [
        # (d1_nm, d2_lbl, rows2, F2, d2_mu, step_bits, L_eff, scale_mode)
        # First check P_20 raw/rel baseline for comparison (630T & 646T & 664T):
        ("F1=5_mux_s",   "D2_r19_m19", 19, 1, 19, 1, 7, "p_xor"),
        ("F1=5_dm1_1ms", "D2_r19_m19", 19, 1, 19, 1, 7, "p_xor"),
        ("F1=5_dm1_1ms", "D2_r19_dm1", 19, 1, 0,  1, 6, "p_xor"),
        # P_19 (step 4, 18-row DIV2!):
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 6, "u_tag"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_dm1", 18, 1, 0,  2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_f20m",18, 0, 18, 2, 6, "u0_p0"),
        ("F1=5_mux_s",   "D2_r18_f20m",18, 0, 18, 2, 5, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_m18", 18, 1, 18, 2, 6, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_m18", 18, 1, 18, 2, 5, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_dm1", 18, 1, 0,  2, 5, "u0_p0"),
        ("F1=5_dm1_1ms", "D2_r18_f20m",18, 0, 18, 2, 5, "u0_p0"),
        # P_18 (step 8, 17-row DIV2!):
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 5, "u_tag"),
        ("F1=5_mux_s",   "D2_r17_m17", 17, 1, 17, 3, 4, "u_tag"),
        ("F1=5_dm1_1ms", "D2_r17_m17", 17, 1, 17, 3, 4, "u_tag"),
    ]
    P_cache = {}
    for d1_nm, d2_lbl, r2, F2, mu2, sb, Le, sm in lin_tests:
        key = (d1_nm, d2_lbl)
        if key not in P_cache:
            _, P_r, w2 = div2_m6_rows(q, D_map[d1_nm], rows=r2, F2=F2, mux_upto=mu2)
            assert not w2, (key, w2)
            P_cache[key] = P_r
        lbl = f"LIN {d1_nm}+{d2_lbl} P{21-sb} L={Le} {sm}"
        r = screen_coarse_case(lbl, q, k, P_cache[key], sb, Le, "lin", sm, ref_arr, tol, p_idx)
        if r:
            all_res.append(r)

    # =========================================================================
    # TRACK B: m = 6 j6_1 CONTINUED-ROOT with P_20 (step 2), P_19 (step 4), P_18 (step 8)
    # =========================================================================
    print("\n================ TRACK B: m = 6 j6_1 CONTINUED-ROOT (P_20 / P_19 / P_18) ================", flush=True)
    db_j61 = np.load(CURVE / "p_j6_1.npy")
    assert np.array_equal(db_j61["q"], q) and np.array_equal(db_j61["k"], k)
    P20_j61_scaled = db_j61["p"].astype(np.int64)
    # Undo scale_xor to get raw P20_j61 before SCALE!
    P20_j61_raw = P20_j61_scaled ^ np.where(k <= 7, 0, k - 7)
    # Note: truncating 19-row DIV2 to 18 rows produces P_19 = P_20 >> 1 (for same F2=1, mux19!),
    # because row j=19 ONLY modifies u[0] (bit 0 of P_20) and never touches u[1..19]!
    # Similarly, truncating to 17 rows produces P_18 = P_20 >> 2 (for same F2=1)!
    # Wait: let's verify that! Yes: in non-restoring DIV2, row j=19 reads u[1] (already fixed at j=18)
    # and writes u[0] (bit 0 of P_20)! So P_19 = P_20 >> 1 is EXACTLY the output of 18-row DIV2!!
    # AND P_18 = P_20 >> 2 is EXACTLY the output of 17-row DIV2!!
    P19_j61_raw = P20_j61_raw >> 1
    P18_j61_raw = P20_j61_raw >> 2

    cr_tests = [
        ("j61_P20 L=6 p_xor", P20_j61_raw, 1, 6, "p_xor"),
        ("j61_P20 L=7 p_xor", P20_j61_raw, 1, 7, "p_xor"),
        # P_19 (step 4):
        ("j61_P19 L=5 u_tag", P19_j61_raw, 2, 5, "u_tag"),
        ("j61_P19 L=5 u0_p0", P19_j61_raw, 2, 5, "u0_p0"),
        ("j61_P19 L=5 p_xor", P19_j61_raw, 2, 5, "p_xor"),
        ("j61_P19 L=6 u_tag", P19_j61_raw, 2, 6, "u_tag"),
        ("j61_P19 L=6 u0_p0", P19_j61_raw, 2, 6, "u0_p0"),
        ("j61_P19 L=6 p_xor", P19_j61_raw, 2, 6, "p_xor"),
        ("j61_P19 L=7 u0_p0", P19_j61_raw, 2, 7, "u0_p0"),
        # P_18 (step 8):
        ("j61_P18 L=4 u_tag", P18_j61_raw, 3, 4, "u_tag"),
        ("j61_P18 L=5 u_tag", P18_j61_raw, 3, 5, "u_tag"),
        ("j61_P18 L=5 p_xor", P18_j61_raw, 3, 5, "p_xor"),
    ]
    for lbl, Pr, sb, Le, sm in cr_tests:
        r = screen_coarse_case(lbl, q, k, Pr, sb, Le, "cr", sm, ref_arr, tol, p_idx)
        if r:
            all_res.append(r)

    # Also test rounding-centered P_19 = (P20 + 1) >> 1? No, DIV2 doesn't add +1 for free,
    # EXCEPT we can check 0-T j12_mode='1ms' in j6_1 DIV2 if needed!

    # =========================================================================
    # TRACK C: Quick m = 5 Precision & Budget Check
    # =========================================================================
    screen_m5_quick(ref_arr, tol)

    (HERE / "phase1_coarse_results.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nPhase 1 complete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
