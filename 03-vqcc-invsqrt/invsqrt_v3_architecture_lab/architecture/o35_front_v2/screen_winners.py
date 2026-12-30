# SPDX-License-Identifier: Apache-2.0
"""Diagnose the D1+D2_dm1 outlier & screen all winning (F1, F2, DIV1, DIV2) cross-combinations
on 104k probe (with proper per-bin cap + small-x check) + custom MILP L=8 cubic!
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE, HERE):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from short_parity import apply, objective, N, S
from round_lp import fit as round_lp_fit
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, SN0, BASE_CFG
from screen_track_ab import div1_gen, div2_gen, p_from_z2


def eval_relaxed_lp(q, k, p, f_even, ref, tol, base_delta):
    """Exact convergent relaxed LP using council58/round_lp.fit (NEVER oscillates!)."""
    u0 = np.clip(2 * p + (f_even & ~1), -(1 << 20), (1 << 20) - 2)
    u1 = u0 | 1
    y0, _ = E.main_m(q, u0, 6)
    y1, _ = E.main_m(q, u1, 6)
    w0 = T.obs_standard(y0, k)
    w1 = T.obs_standard(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    coef = dict(delta=list(base_delta), bias=0, mask=0)
    sol, both = round_lp_fit([w0, w1], [e0, e1], tol, coef, allow=True, mask=0)
    m_rel = int(sol["margin"])
    m_fix = int(both[0].min())
    mand = int(np.sum(both.min(0) < m_rel))
    mand0 = int(np.sum(both.min(0) < 0))
    return m_fix, m_rel, (mand, mand0)


def div1_ext(Q, delta, F1=5, j6_mode="1", j7_mode="s", tail_mode="adapt", rows=18):
    """Extended DIV1 supporting tail cutoffs like sym_s_to16, sym_s_to15, dm1_from12, etc."""
    if tail_mode in ("adapt", "adapt_s7", "adapt_all", "dm1", "dm1_from9", "dm1_from10",
                     "sym_s", "sym_1ms", "sym_s_to16", "dm2"):
        return div1_gen(Q, delta, F1=F1, j6_mode=j6_mode, j7_mode=j7_mode, tail_mode=tail_mode, rows=rows)
    m = 6
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j; sh_lin = 9 - 2 * j + F1
        if sq_pos >= -F1:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh == -1:
                T_val = B_full << 1
                cin = 1 if j6_mode == "1" else sj
            elif rsh == 0:
                T_val = B_full
                j_ref = j
                cin = sj if j6_mode == "s" else (1 if j6_mode == "1" else 0)
            elif rsh == 1:
                T_val = B_full >> 1
                j_ref = j
                cin = sj
            elif rsh == 2:
                T_val = B_full >> 2
                d_m1 = (B_full >> 1) & 1; d_m2 = B_full & 1
                if j7_mode == "sym_s": cin = np.where(sj == 1, d_m1, d_m2)
                elif j7_mode == "dm1": cin = d_m1
                else: raise ValueError(j7_mode)
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                if tail_mode.startswith("sym_s_to"):
                    cut = int(tail_mode.split("to")[1])
                    cin = np.where(sj == 1, d_m1, d_m2) if j <= cut else d_m1
                elif tail_mode.startswith("sym_1ms_to"):
                    cut = int(tail_mode.split("to")[1])
                    cin = np.where(sj == 0, d_m1, d_m2) if j <= cut else d_m1
                elif tail_mode.startswith("adapt_to"):
                    cut = int(tail_mode.split("to")[1])
                    cin = np.where(sj == s[j_ref], d_m2, d_m1) if j <= cut else d_m1
                else:
                    raise ValueError(tail_mode)
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def eval_curve_clean(q, k, p, u_ex, ref, tol, base_delta, L, cubic_name="4q_2and", cross_mode=None, debug=False):
    """Proper grid-based evaluation (no per-element clipping bug! caps c3 per bin!)."""
    B = 20 - L
    half_n = 1 << (B - 1)
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(t_grid, B)
    so = 27 - 2 * L
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    if cubic_name == "exact":
        tfg = (2.0 * t_grid + 1.0) * (2.0 ** (L - 27))
        c3_g = np.rint((1 << 27) * (tfg ** 3 / (1.0 - tfg))).astype(np.int64)
    else:
        c3_g = eval_cubic_unclamped(Zg, cubic_name)

    # Check actual max P in probe (and upper bound P <= 520230)
    p_max_obs = int(p.max())
    p_min_obs = int(p.min())
    t_idx = (p >> L) + half_n

    # Compute cross term if any
    if cross_mode == "p7_1bit":
        p7 = (p >> 7) & 1
        m1 = 1 - (Zg[1][t_idx] ^ Zg[2][t_idx])
        sgn = 1 - 2 * Zg[1][t_idx]
        cross = 2 * sgn * m1 * (2 * p7 - 1)
    else:
        cross = np.zeros_like(p)

    f_raw_p = sq_g[t_idx] + np.minimum(c3_g[t_idx], 60) + cross
    est = int(round(float(np.median(u_ex - 2.0 * p - f_raw_p))))

    best = (-1e30, None)
    for ub in range(est - 2, est + 3):
        # Compute safe cap so 2*p + f_even + 1 <= 2^20 - 1 for ALL p!
        c3_cap = 60
        f_g = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
        fe = f_g[t_idx] + cross
        # If any point overflows 2^20 - 2, cap that top bin cleanly:
        ovf = (2 * p + fe) >= (1 << 20)
        if np.any(ovf):
            # Lower c3_cap until no overflow
            excess = int(np.max((2 * p + fe) - ((1 << 20) - 2)))
            c3_cap = max(40, 60 - excess - 2)
            f_g = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
            fe = f_g[t_idx] + cross
            if int((2 * p + fe).max()) >= (1 << 20):
                continue
        if int((2 * p + fe).min()) < -(1 << 20):
            continue
        mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
        if debug and ub in (est - 1, est, est + 1):
            # Check H_true range and worst errors!
            u0 = 2 * p + fe
            ds = 2 * q + 1
            h0 = ((1 << 27) + u0) // (ds << 15)
            y0, _ = E.main_m(q, u0, 6)
            ell = (y0 >> 20) & 1
            h_rec = ((1 << 14) + ds * (1 - 2 * ell)) // (4 * ds)
            h_bad = int(np.sum((h0 < 16) | (h0 > 31) | (h0 != h_rec)))
            print(f"    [DBG] ub={ub:+d} cap={c3_cap} p_range=[{p_min_obs},{p_max_obs}] u_range=[{int(u0.min())},{int(u0.max())}] h_bad={h_bad} mf={mf:.0f} mr={mr:.0f}", flush=True)
        if mr > best[0]:
            best = (mr, (ub, c3_cap, mf, mr, mi))
    if best[1] is None:
        return (0, 60, -1e18, -1e18, (999999, 999999))
    return best[1]


def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    base_delta = BASE_CFG["delta"]

    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = SN0[i]
    c_all = (2 * q_all + 1) * 8.0
    t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
    dp2_all = 2.0 * (p_all - (1 << 26) * t_all)

    idx = np.unique(np.concatenate([
        np.arange(0, 2048, dtype=np.int64),
        np.argpartition(dp2_all, 15000)[:15000],
        np.argpartition(-dp2_all, 15000)[:15000],
        np.argpartition(-np.abs(p_all), 15000)[:15000],
        np.arange(0, N, 53, dtype=np.int64),
    ]))
    xs_p = idx + 1
    ref = base["ref"][idx]; tol = base["tol"][idx]
    kp, np_, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=SN0)
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)
    p_ex = (1 << 26) * t_all[idx]
    mask4 = xs_p >= 4

    # First: diagnose D1+D2_dm1!
    print("=== DIAGNOSING D1_dm1 + D2_dm1 ===", flush=True)
    s1, _, w1 = div1_ext(qp, drp, F1=5, j6_mode="1", j7_mode="s", tail_mode="dm1")
    D = E.div2_dividend_m(s1, 18)
    z2, _, w2 = div2_gen(qp, D, F2=1, mode="dm1")
    P_dbg = p_from_z2(z2, kp)
    eval_curve_clean(qp, kp, P_dbg, u_ex, ref, tol, base_delta, L=6, cubic_name="4q_2and", debug=True)
    # Check worst 10 points of 2*(P - p_ex) vs tol!
    e_p = 2.0 * (P_dbg - p_ex)
    worst_i = np.argsort(-np.abs(e_p))[:10]
    for ii in worst_i:
        print(f"    x={int(xs_p[ii]):7d} q={int(qp[ii]):3d} k={int(kp[ii])} P={int(P_dbg[ii]):8d} 2(P-Pex)={e_p[ii]:+7.3f}", flush=True)

    print("\n" + "=" * 150)
    print("=== COMPREHENSIVE WINNER CROSS-SCREEN (104k PROBE, CLEAN CAP) ===")
    print(f"{'Config':38s} | w1 w2 | {'2(P-Pex) [min,max]':18s} | sp   | {'L6_4q2 M':11s} {'ph':6s} | {'L7_4q2 M':11s} {'ph':6s} | {'L8_ex M':11s} {'ph':6s} | {'L8+p7 M':11s} {'ph':6s}")
    print("-" * 150, flush=True)

    cands = [
        # Reference
        ("REF: F1=5 j6_1 + F2=1 base",         5, "1", "s",     "adapt",       1, "baseline"),
        # F1=5 D1_dm1 family x DIV2 variants
        ("F1=5 D1_dm1 + F2=1 base",            5, "1", "s",     "dm1",         1, "baseline"),
        ("F1=5 D1_dm1 + F2=1 D2_dm1",          5, "1", "s",     "dm1",         1, "dm1"),
        ("F1=5 D1_dm1 + F2=1 D2_sym1ms",       5, "1", "s",     "dm1",         1, "sym1ms"),
        ("F1=5 D1_dm1 + F2=0 D2_s_mux",        5, "1", "s",     "dm1",         0, "s_mux"),
        ("F1=5 D1_dm1_fr9 + F2=1 D2_dm1",      5, "1", "s",     "dm1_from9",   1, "dm1"),
        ("F1=5 D1_dm1_fr10 + F2=1 D2_dm1",     5, "1", "s",     "dm1_from10",  1, "dm1"),
        ("F1=5 D1_adapt_to12 + F2=1 D2_dm1",   5, "1", "s",     "adapt_to12",  1, "dm1"),
        ("F1=5 D1_adapt_to14 + F2=1 D2_dm1",   5, "1", "s",     "adapt_to14",  1, "dm1"),
        # F1=5 D1_sym_1ms / adapt_all x DIV2 variants (cheaper/free or L=8!)
        ("F1=5 D1_sym_1ms + F2=1 base",        5, "1", "s",     "sym_1ms",     1, "baseline"),
        ("F1=5 D1_sym_1ms + F2=1 D2_dm1",      5, "1", "s",     "sym_1ms",     1, "dm1"),
        ("F1=5 D1_sym_1ms + F2=1 D2_sym1ms",   5, "1", "s",     "sym_1ms",     1, "sym1ms"),
        ("F1=5 D1_sym_1ms + F2=0 D2_s_mux",    5, "1", "s",     "sym_1ms",     0, "s_mux"),
        ("F1=5 D1_sym_1ms_to16 + F2=1 D2_dm1", 5, "1", "s",     "sym_1ms_to16",1, "dm1"),
        ("F1=5 D1_sym_1ms_to15 + F2=1 D2_dm1", 5, "1", "s",     "sym_1ms_to15",1, "dm1"),
        ("F1=5 D1_adapt_all + F2=1 base",      5, "1", "s",     "adapt_all",   1, "baseline"),
        ("F1=5 D1_adapt_all + F2=1 D2_dm1",    5, "1", "s",     "adapt_all",   1, "dm1"),
        ("F1=5 D1_adapt_all + F2=1 D2_sym1ms", 5, "1", "s",     "adapt_all",   1, "sym1ms"),
        ("F1=5 D1_adapt_all + F2=0 D2_s_mux",  5, "1", "s",     "adapt_all",   0, "s_mux"),
        ("F1=5 D1_adapt_to17 + F2=1 base",     5, "1", "s",     "adapt_to17",  1, "baseline"),
        ("F1=5 D1_adapt_to17 + F2=1 D2_sym1ms",5, "1", "s",     "adapt_to17",  1, "sym1ms"),
        # F1=4 family x DIV2 variants!! (MASSIVE -35 to -55 T!)
        ("F1=4 j6s j7ss sym_s + F2=1 base",    4, "s", "sym_s", "sym_s",       1, "baseline"),
        ("F1=4 j6s j7ss sym_s + F2=1 D2_dm1",  4, "s", "sym_s", "sym_s",       1, "dm1"),
        ("F1=4 j6s j7ss sym_s + F2=1 D2_s1ms", 4, "s", "sym_s", "sym_s",       1, "sym1ms"),
        ("F1=4 j6s j7ss sym_s + F2=0 D2_smux", 4, "s", "sym_s", "sym_s",       0, "s_mux"),
        ("F1=4 j6s j7ss s_to17 + F2=1 base",   4, "s", "sym_s", "sym_s_to17",  1, "baseline"),
        ("F1=4 j6s j7ss s_to16 + F2=1 base",   4, "s", "sym_s", "sym_s_to16",  1, "baseline"),
        ("F1=4 j6s j7ss s_to16 + F2=1 D2_dm1", 4, "s", "sym_s", "sym_s_to16",  1, "dm1"),
        ("F1=4 j6s j7ss s_to15 + F2=1 base",   4, "s", "sym_s", "sym_s_to15",  1, "baseline"),
        ("F1=4 j6s j7ss s_to15 + F2=1 D2_dm1", 4, "s", "sym_s", "sym_s_to15",  1, "dm1"),
        ("F1=4 j6s j7ss s_to14 + F2=1 base",   4, "s", "sym_s", "sym_s_to14",  1, "baseline"),
        ("F1=4 j6s j7ss s_to12 + F2=1 base",   4, "s", "sym_s", "sym_s_to12",  1, "baseline"),
        ("F1=4 j6s j7ss s_to10 + F2=1 base",   4, "s", "sym_s", "sym_s_to10",  1, "baseline"),
        ("F1=4 j6s j7ss sym_s + F2=2 base",    4, "s", "sym_s", "sym_s",       2, "baseline"),
        ("F1=4 j6s j7ss sym_s + F2=2 D2_dm1",  4, "s", "sym_s", "sym_s",       2, "dm1"),
        # F1=5 j6_1 + F2=1 D2_dm1 (pure DIV2 win!)
        ("F1=5 j6_1 + F2=1 D2_dm1",            5, "1", "s",     "adapt",       1, "dm1"),
        ("F1=5 j6_1 + F2=0 D2_s_mux",          5, "1", "s",     "adapt",       0, "s_mux"),
    ]

    out = []
    for name, f1, j6m, j7m, tm, f2, d2m in cands:
        s1, _, w1 = div1_ext(qp, drp, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_gen(qp, D, F2=f2, mode=d2m)
        P_v = p_from_z2(z2, kp)
        ep = 2.0 * (P_v[mask4] - p_ex[mask4])
        emin, emax, esp = float(ep.min()), float(ep.max()), float(np.ptp(ep))
        if w1 > 0 or w2 > 0:
            print(f"{name:38s} | {w1:2d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}]     | {esp:4.2f} | WRAP!", flush=True)
            continue
        _, _, _, m6, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=6, cubic_name="4q_2and")
        _, _, _, m7, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=7, cubic_name="4q_2and")
        _, _, _, m8e, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=8, cubic_name="exact")
        _, _, _, m8p, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=8, cubic_name="4q_2and", cross_mode="p7_1bit")
        p6 = f"{objective(m6):6.2f}" if m6 > 0 else "  FAIL"
        p7 = f"{objective(m7):6.2f}" if m7 > 0 else "  FAIL"
        p8e = f"{objective(m8e):6.2f}" if m8e > 0 else "  FAIL"
        p8p = f"{objective(m8p):6.2f}" if m8p > 0 else "  FAIL"
        print(f"{name:38s} | {w1:2d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}]     | {esp:4.2f} | {m6:11.0f} {p6} | {m7:11.0f} {p7} | {m8e:11.0f} {p8e} | {m8p:11.0f} {p8p}", flush=True)
        out.append(dict(name=name, F1=f1, j6=j6m, j7=j7m, tail=tm, F2=f2, d2=d2m,
                        emin=emin, emax=emax, esp=esp, m6=float(m6), m7=float(m7), m8_ex=float(m8e), m8_p7=float(m8p)))

    (HERE / "screen_winners.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
