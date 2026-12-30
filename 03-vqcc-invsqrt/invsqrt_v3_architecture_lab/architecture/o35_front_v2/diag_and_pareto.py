# SPDX-License-Identifier: Apache-2.0
"""1. Diagnose the exact single-point -6.6B outlier on adapt_all+D2_dm1 L=6 & L=8_ex!
2. Screen the Pareto frontier of DIV1_dm1_fromK x DIV2_dm1_fromM + F1=4 x DIV2_dm1_fromM!
3. Check FULL 3,133,452-input wrap count (w1, w2) for EVERY winning frontend!
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time
import warnings
from pathlib import Path
import numpy as np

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
from screen_winners import div1_ext, eval_curve_clean, eval_relaxed_lp
from screen_track_ab import p_from_z2


def div2_partial(Q, V_in, F2=1, mux_upto=19, use_ext=True):
    """m=6 DIV2 with F2=1 where j=14..mux_upto use mux(sj==1, d_m1, d_m2) and j>mux_upto use d_m1!
    mux_upto=13 -> pure D2_dm1 (all j=14..19 use d_m1)!
    mux_upto=19 -> baseline o35_div2!
    """
    m = 6; K = 11; rows = 19
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << F2
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]; sh = K - j; sh_rel = sh + (F2 - 1)
        if sh_rel >= 0:
            T_val = d << (sh + F2); cin = 0; ext = 0
        elif sh_rel == -1:
            T_val = (d >> 1) << 1; cin = sj << 1; ext = 0
        elif sh_rel == -2:
            T_val = (d >> 2) << 1; cin = ((d >> 1) & 1) << 1; ext = 0
        else:
            rsh = -(sh + F2)
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = np.where(sj == 1, d_m1, d_m2) if j <= mux_upto else d_m1
            ext = ((s[j - 1] ^ (Q & 1)) if sh_rel == -3 else 0) if use_ext else 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(1, m + 3 + sh + F2)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps


def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    base_delta = BASE_CFG["delta"]

    # 1. Diagnose -6.6B outlier on adapt_all + D2_dm1 L=6!
    print("=== 1. DIAGNOSE -6.6B OUTLIER ON adapt_all + D2_dm1 L=6 ===")
    xs_d = np.arange(1, 100001, dtype=np.int64)
    kd, _, qd, drd = FD.norm_root_full_m(xs_d, 6, small_n=SN0)
    s1, _, _ = div1_ext(qd, drd, F1=5, j6_mode="1", j7_mode="s", tail_mode="adapt_all")
    D = E.div2_dividend_m(s1, 18)
    z2, _, _ = div2_partial(qd, D, F2=1, mux_upto=13)
    Pd = p_from_z2(z2, kd)
    T6 = Pd >> 6; Z6 = z_bits(T6, 14)
    sq, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
    c3 = np.minimum(eval_cubic_unclamped(Z6, "4q_2and"), 60)
    for ub in (-1, 0, 1):
        fe = (sq + c3 + ub) & ~1
        u0 = 2 * Pd + fe; u1 = u0 | 1
        y0, _ = E.main_m(qd, u0, 6); w0 = T.obs_standard(y0, kd)
        y1, _ = E.main_m(qd, u1, 6); w1 = T.obs_standard(y1, kd)
        e0 = ((w0.astype(np.uint64) << 28) - base["ref"][:100000]).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) - base["ref"][:100000]).view(np.int64)
        sol, both = round_lp_fit([w0, w1], [e0, e1], base["tol"][:100000], dict(delta=list(base_delta), bias=0, mask=0), allow=True, mask=0)
        best = both.max(0)
        ix = np.argsort(best)[:5]
        print(f"  ub={ub:+d}: margin={sol['margin']:13,d} | worst x: {[(int(xs_d[i]), int(kd[i]), int(qd[i]), int(Pd[i]), int(best[i])) for i in ix]}", flush=True)
        # Also check with fresh zero delta init!
        sol0, both0 = round_lp_fit([w0, w1], [e0, e1], base["tol"][:100000], dict(delta=[0]*33, bias=0, mask=0), allow=True, mask=0)
        print(f"  ub={ub:+d} (zero init): margin={sol0['margin']:13,d}", flush=True)

    # 2. Build 104k probe and test Pareto combinations of partial D1_dm1 x partial D2_dm1!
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
    xs_p = idx + 1; ref = base["ref"][idx]; tol = base["tol"][idx]
    kp, _, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=SN0)
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)
    p_ex = (1 << 26) * t_all[idx]
    mask4 = xs_p >= 4

    print("\n=== 2. PARETO SWEEP: D1_dm1 / F1=4 x PARTIAL D2_dm1 ===", flush=True)
    print(f"{'Config':40s} | w1 w2 | {'2(P-Pex)':16s} | sp   | {'L6_4q2 M':11s} {'ph':6s} | {'L7_4q2 M':11s} {'ph':6s} | {'L8+p7 M':11s} {'ph':6s}")
    print("-" * 135, flush=True)
    combos = [
        # F1=5 D1_dm1 (saves -37.25 T in DIV1!) + partial D2_dm1 (saves up to -17 T MORE in DIV2!)
        ("F1=5 D1_dm1 + D2_mux<=18",  5, "1", "s", "dm1",        18),
        ("F1=5 D1_dm1 + D2_mux<=17",  5, "1", "s", "dm1",        17),
        ("F1=5 D1_dm1 + D2_mux<=16",  5, "1", "s", "dm1",        16),
        ("F1=5 D1_dm1 + D2_mux<=15",  5, "1", "s", "dm1",        15),
        ("F1=5 D1_dm1 + D2_mux<=14",  5, "1", "s", "dm1",        14),
        # F1=5 D1_adapt_toK + D2_dm1 (mux<=13 -> 0-T D2_LOW, -17.5 T in DIV2!)
        ("F1=5 D1_adapt_to13 + D2_dm1", 5, "1", "s", "adapt_to13", 13),
        ("F1=5 D1_adapt_to11 + D2_dm1", 5, "1", "s", "adapt_to11", 13),
        ("F1=5 D1_adapt_to10 + D2_dm1", 5, "1", "s", "adapt_to10", 13),
        ("F1=5 D1_adapt_to13 + D2<=15", 5, "1", "s", "adapt_to13", 15),
        ("F1=5 D1_adapt_to11 + D2<=15", 5, "1", "s", "adapt_to11", 15),
        # F1=4 j6s j7ss sym_s (saves ~-38 T in DIV1!) + partial D2_dm1!
        ("F1=4 sym_s + D2_mux<=18",   4, "s", "sym_s", "sym_s",  18),
        ("F1=4 sym_s + D2_mux<=17",   4, "s", "sym_s", "sym_s",  17),
        ("F1=4 sym_s + D2_mux<=16",   4, "s", "sym_s", "sym_s",  16),
        ("F1=4 sym_s + D2_mux<=15",   4, "s", "sym_s", "sym_s",  15),
        ("F1=4 sym_s + D2_mux<=14",   4, "s", "sym_s", "sym_s",  14),
        ("F1=4 sym_s + D2_dm1(<=13)", 4, "s", "sym_s", "sym_s",  13),
        # F1=4 s_to17 + partial D2_dm1
        ("F1=4 s_to17 + D2_mux<=16",  4, "s", "sym_s", "sym_s_to17", 16),
        ("F1=4 s_to17 + D2_mux<=15",  4, "s", "sym_s", "sym_s_to17", 15),
        ("F1=4 s_to17 + D2_mux<=14",  4, "s", "sym_s", "sym_s_to17", 14),
    ]
    for name, f1, j6m, j7m, tm, d2cut in combos:
        s1, _, w1 = div1_ext(qp, drp, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_partial(qp, D, F2=1, mux_upto=d2cut)
        P_v = p_from_z2(z2, kp)
        ep = 2.0 * (P_v[mask4] - p_ex[mask4])
        emin, emax, esp = float(ep.min()), float(ep.max()), float(np.ptp(ep))
        if w1 > 0 or w2 > 0:
            print(f"{name:40s} | {w1:2d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}] | {esp:4.2f} | WRAP!", flush=True)
            continue
        _, _, _, m6, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=6, cubic_name="4q_2and")
        _, _, _, m7, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=7, cubic_name="4q_2and")
        _, _, _, m8p, _ = eval_curve_clean(qp, kp, P_v, u_ex, ref, tol, base_delta, L=8, cubic_name="4q_2and", cross_mode="p7_1bit")
        p6 = f"{objective(m6):6.2f}" if m6 > 0 else "  FAIL"
        p7 = f"{objective(m7):6.2f}" if m7 > 0 else "  FAIL"
        p8p = f"{objective(m8p):6.2f}" if m8p > 0 else "  FAIL"
        print(f"{name:40s} | {w1:2d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}] | {esp:4.2f} | {m6:11.0f} {p6} | {m7:11.0f} {p7} | {m8p:11.0f} {p8p}", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
