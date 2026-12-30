# SPDX-License-Identifier: Apache-2.0
"""EXACT ALL-3,133,452-INPUT error span & wrap scanner across:
  - F1=5 DIV1 cutoffs (adapt_toK, sym_1ms_toK for K=7..18)
  - F2=1 DIV2 cutoffs (mux_upto=13..19, where 13 = full D2_dm1 with 0-T D2_LOW!)
  - F2=0 DIV2 (s_mux) with best DIV1
  - F1=4 DIV1 (all promising rounding variants)
  - Exact 3,133,452-input normalized error ratio |2*(P - P_ex)| / tol_U (where tol_U = exact tolerance in U-units!)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, full_domain_verify as FD
from short_parity import N
from verify_full_domain_taps import SN0, batches
from screen_winners import div1_ext
from diag_and_pareto import div2_partial
from screen_track_ab import div2_gen, p_from_z2


def eval_exact_3m(f1, j6m, j7m, tm, f2, d2_mode, q_all, k_all, dr_all, p_ex_all, tol_u_all):
    w1_tot = w2_tot = 0
    emin = 1e9; emax = -1e9; rmax = 0.0; rmax_c = 0.0
    # Estimate center shift from first 65536
    mu_sum = 0.0; cnt = 0
    e_all_min = 1e9; e_all_max = -1e9
    # Two-pass? No, store min/max of (e / tol_u) and e!
    # Actually we can just compute e_min, e_max, and (e - mu_est) / tol_u!
    e_list_max_pos = 0.0; e_list_max_neg = 0.0
    for sl in batches(N, 262144):
        qs = q_all[sl]; ks = k_all[sl]; drs = dr_all[sl]
        s1, _, w1 = div1_ext(qs, drs, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        if isinstance(d2_mode, int):
            z2, _, w2 = div2_partial(qs, D, F2=f2, mux_upto=d2_mode)
        else:
            z2, _, w2 = div2_gen(qs, D, F2=f2, mode=d2_mode)
        w1_tot += w1; w2_tot += w2
        P = p_from_z2(z2, ks)
        # Skip x=1,2,3 from P_ex stats (small_n)
        st = 3 if sl.start == 0 else 0
        e = 2.0 * (P[st:] - p_ex_all[sl][st:])
        tu = tol_u_all[sl][st:]
        emin = min(emin, float(e.min()))
        emax = max(emax, float(e.max()))
        mu_sum += float(e.sum()); cnt += len(e)
        e_list_max_pos = max(e_list_max_pos, float((e / tu).max()))
        e_list_max_neg = min(e_list_max_neg, float((e / tu).min()))
    mu = mu_sum / cnt
    return w1_tot, w2_tot, emin, emax, emax - emin, mu, e_list_max_neg, e_list_max_pos, e_list_max_pos - e_list_max_neg


def main():
    t0 = time.perf_counter()
    print("Precomputing (q, k, dr, p_ex, tol_U) for ALL 3,133,452 inputs...", flush=True)
    q_all = np.empty(N, np.int64); k_all = np.empty(N, np.int64); dr_all = np.empty(N, np.int64)
    p_ex_all = np.empty(N, np.float64); tol_u_all = np.empty(N, np.float64)
    for sl in batches(N, 524288):
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        q_all[sl] = q; k_all[sl] = k; dr_all[sl] = dr
        c = (2 * q + 1) * 8.0
        sqn = np.sqrt(n.astype(np.float64))
        p_ex_all[sl] = (1 << 26) * (c - sqn) / c
        # Exact tolerance in U-units:
        # |invsqrt_approx - 1/sqrt(n)| <= 2^-24 / sqrt(n)
        # Since invsqrt_approx = (1 + U * 2^-27) / c, 1 U-unit = 2^-27 / c.
        # So tol in U-units = (2^-24 / sqrt(n)) / (2^-27 / c) = 8.0 * c / sqrt(n) ~ 8.0!
        tol_u_all[sl] = 8.0 * c / sqn
    print(f"Precomputed in {time.perf_counter()-t0:.1f}s!\n", flush=True)

    print(f"{'Config':34s} | w1  w2 | {'2(P-Pex) [min, max]':18s} | sp    | mu    | {'e/tol_U [min,max]':17s} | rspan")
    print("-" * 115, flush=True)

    tests = [
        # Baseline & j6_1
        ("p0_base (council58)",         5, "s", "s",     "adapt",        1, 19),
        ("j6_1 (CURRENT #1, 761.75T)",  5, "1", "s",     "adapt",        1, 19),
        # DIV1 adapt_toK sweep (with F2=1 base)
        ("F1=5 D1_dm1 (to7) + D2_base", 5, "1", "s",     "dm1",          1, 19),
        ("F1=5 D1_adapt_to8  + D2_base",5, "1", "s",     "adapt_to8",    1, 19),
        ("F1=5 D1_adapt_to9  + D2_base",5, "1", "s",     "adapt_to9",    1, 19),
        ("F1=5 D1_adapt_to10 + D2_base",5, "1", "s",     "adapt_to10",   1, 19),
        ("F1=5 D1_adapt_to11 + D2_base",5, "1", "s",     "adapt_to11",   1, 19),
        ("F1=5 D1_adapt_to12 + D2_base",5, "1", "s",     "adapt_to12",   1, 19),
        ("F1=5 D1_adapt_to13 + D2_base",5, "1", "s",     "adapt_to13",   1, 19),
        ("F1=5 D1_adapt_to14 + D2_base",5, "1", "s",     "adapt_to14",   1, 19),
        ("F1=5 D1_adapt_to15 + D2_base",5, "1", "s",     "adapt_to15",   1, 19),
        ("F1=5 D1_adapt_to17 + D2_base",5, "1", "s",     "adapt_to17",   1, 19),
        ("F1=5 D1_adapt_all  + D2_base",5, "1", "s",     "adapt_all",    1, 19),
        # DIV1 sym_1ms_toK sweep (with F2=1 base)
        ("F1=5 D1_sym1ms_to10+ D2_base",5, "1", "s",     "sym_1ms_to10", 1, 19),
        ("F1=5 D1_sym1ms_to12+ D2_base",5, "1", "s",     "sym_1ms_to12", 1, 19),
        ("F1=5 D1_sym1ms_to14+ D2_base",5, "1", "s",     "sym_1ms_to14", 1, 19),
        ("F1=5 D1_sym1ms_all + D2_base",5, "1", "s",     "sym_1ms",      1, 19),
        # DIV2 mux_upto sweep (with j6_1!)
        ("F1=5 j6_1 + D2_dm1 (<=13!)",  5, "1", "s",     "adapt",        1, 13),
        ("F1=5 j6_1 + D2_mux<=14",      5, "1", "s",     "adapt",        1, 14),
        ("F1=5 j6_1 + D2_mux<=15",      5, "1", "s",     "adapt",        1, 15),
        ("F1=5 j6_1 + D2_mux<=16",      5, "1", "s",     "adapt",        1, 16),
        ("F1=5 j6_1 + D2_mux<=17",      5, "1", "s",     "adapt",        1, 17),
        ("F1=5 j6_1 + D2_mux<=18",      5, "1", "s",     "adapt",        1, 18),
        ("F1=5 j6_1 + F2=0 D2_smux",    5, "1", "s",     "adapt",        0, "s_mux"),
        # JOINT DIV1_toK + D2_dm1 (<=13 -> 0-T D2_LOW!)
        ("F1=5 D1_adapt_to10 + D2_dm1", 5, "1", "s",     "adapt_to10",   1, 13),
        ("F1=5 D1_adapt_to11 + D2_dm1", 5, "1", "s",     "adapt_to11",   1, 13),
        ("F1=5 D1_adapt_to12 + D2_dm1", 5, "1", "s",     "adapt_to12",   1, 13),
        ("F1=5 D1_adapt_to13 + D2_dm1", 5, "1", "s",     "adapt_to13",   1, 13),
        ("F1=5 D1_adapt_to14 + D2_dm1", 5, "1", "s",     "adapt_to14",   1, 13),
        ("F1=5 D1_adapt_to15 + D2_dm1", 5, "1", "s",     "adapt_to15",   1, 13),
        ("F1=5 D1_adapt_all  + D2_dm1", 5, "1", "s",     "adapt_all",    1, 13),
        ("F1=5 D1_sym1ms     + D2_dm1", 5, "1", "s",     "sym_1ms",      1, 13),
        ("F1=5 D1_adapt_all  + F2=0",   5, "1", "s",     "adapt_all",    0, "s_mux"),
        ("F1=5 D1_sym1ms     + F2=0",   5, "1", "s",     "sym_1ms",      0, "s_mux"),
        # F1=4
        ("F1=4 sym_s + D2_base",        4, "s", "sym_s", "sym_s",        1, 19),
        ("F1=4 s_to17 + D2_base",       4, "s", "sym_s", "sym_s_to17",   1, 19),
        ("F1=4 sym_s + D2_dm1",         4, "s", "sym_s", "sym_s",        1, 13),
        ("F1=4 sym_s + F2=2 base",      4, "s", "sym_s", "sym_s",        2, 19),
    ]
    for name, f1, j6m, j7m, tm, f2, d2m in tests:
        w1, w2, emin, emax, sp, mu, rn, rp, rsp = eval_exact_3m(f1, j6m, j7m, tm, f2, d2m, q_all, k_all, dr_all, p_ex_all, tol_u_all)
        print(f"{name:34s} | {w1:3d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}] | {sp:5.2f} | {mu:+5.2f} | [{rn:+6.3f},{rp:+6.3f}] | {rsp:5.3f}", flush=True)
    print(f"\nTotal exact 3.13M scan time: {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
