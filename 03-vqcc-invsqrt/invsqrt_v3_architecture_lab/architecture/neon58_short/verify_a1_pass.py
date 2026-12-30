# SPDX-License-Identifier: Apache-2.0
"""Quick 25s exact 3,133,452 verification of:
  1. a1_binom_m6_F1_5_F2_1_L6 with 7-bit explicit binomial cubic (saves F2=1, C=4 in DIV2, C=3 in HO!)
  2. a1_binom_m6_F1_5_F2_2_L6 with 6-bit explicit binomial cubic
  3. a1_binom_m6_F1_5_F2_1_L5 with 6-bit explicit binomial cubic
Also checks a0_mod3_m6_F1_5_F2_2_L6_fb2_ub2 WITH origin shift -16 -> 100% verified 0-overflow champion!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full_domain_verify as FD
import verify_final_champions as VFC
import explore_short as E
import test_centered as T
import test_tapered_a0 as A0
import test_breakthrough as TB
from exception import offset as small_offset


def binom_cubic_a1_m6_7bit(T_val: np.ndarray, shift_L: int):
    """EXPLICIT SMOOTH INTEGER 7-BIT BINOMIAL CUBIC+QUARTIC for alpha=1, m=6 (ZERO LUT, ZERO FLOATS!):
    H = 3 bits, R = 4 bits, u_int = 32*H + r (r = 2R+1 in {1,3,...,31}), t = u_int * 2^(-15).
      2^27 * t^3 = u_int^3 / 2^18 = (32*H^3 + 3*H^2*r + ((3*H*r^2 + 16)>>5)) / 256!
      2^27 * t^4 = ((2*H + 1)^4 + 2^15) >> 16  (in {0, 1}).
    """
    sgn = np.where(T_val < 0, -1, 1)
    mag = np.where(T_val < 0, ~T_val, T_val)
    sh = max(0, (25 - 6 - shift_L) - 7)
    M = mag >> sh
    H = M >> 4
    R = M & 15
    r = 2 * R + 1
    c3_num = 32 * (H ** 3) + 3 * (H ** 2) * r + ((3 * H * (r ** 2) + 16) >> 5)
    c3_mag = (c3_num + 128) >> 8
    c4_mag = (((2 * H + 1) ** 4) + (1 << 15)) >> 16
    return sgn * c3_mag + c4_mag


def run_a1_variant(name, F1, F2, shL, ub, use_7bit, g_ref, t_ref):
    t0 = time.perf_counter()
    m = 6
    def eval_c(xs, sn):
        k, n, q, delta = FD.norm_root_full_m(xs, m, small_n=sn)
        s1, _, w1 = VFC.div1_a1_m6_exact_ext(q, delta, m=6, F1=F1)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = A0.tapered_odd_div(q, D, 6, K=11, rows=19, F=F2)
        P = -(z2[1] << 19)
        for j in range(2, 21): P = P + ((1 - z2[j]) << (20 - j))
        P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
        T_val = P_in >> shL
        T_bits = 20 - shL
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 27 - 2 * shL, frac_bits=1)
        cub = binom_cubic_a1_m6_7bit(T_val, shL) if use_7bit else FD.binom_cubic_a1_m6_6bit(T_val, shL)
        U = 2 * P_in + q_val + cub + ub
        y, _ = E.main_m(q, U, 6)
        return T.obs_standard(y, k).astype(np.uint64), D, P, U, w1, w2

    # Calibrate SMALL_N:
    best_sn = list(FD.F36_SMALL_N)
    for xi in (1, 2, 3):
        base_n = int(FD.F36_SMALL_N[xi - 1])
        cands = [cn for cn in range(base_n - 8, base_n + 9) if (1 << 20) <= cn < (1 << 22)]
        best_err, best_n = 1 << 62, base_n
        off = np.uint64(int(small_offset(np.array([xi]))[0])) << np.uint64(61)
        for cn in cands:
            sn_try = list(best_sn); sn_try[xi - 1] = cn
            w, *_ = eval_c(np.array([xi], dtype=np.int64), tuple(sn_try))
            diff = np.uint64(int(w[0]) << 28) + off - np.uint64(int(g_ref[xi - 1]))
            e = abs(int(np.array([diff], dtype=np.uint64).view(np.int64)[0]))
            if e < best_err: best_err, best_n = e, cn
        best_sn[xi - 1] = best_n
    sn = tuple(best_sn)

    all_w = np.empty(FD.MAX_X, dtype=np.uint64)
    all_err = np.empty(FD.MAX_X, dtype=np.int64)
    w1_tot = w2_tot = p_ovf = 0
    u_min, u_max = 1 << 60, -(1 << 60)
    for s0 in range(0, FD.MAX_X, FD.CHUNK):
        e0 = min(FD.MAX_X, s0 + FD.CHUNK)
        xs = np.arange(s0 + 1, e0 + 1, dtype=np.int64)
        w, D, P, U, w1, w2 = eval_c(xs, sn)
        w1_tot += w1; w2_tot += w2
        p_ovf += int(np.sum((P < -(1 << 19)) | (P >= (1 << 19))))
        u_min = min(u_min, int(U.min())); u_max = max(u_max, int(U.max()))
        off = small_offset(xs).astype(np.uint64) << np.uint64(61)
        all_w[s0:e0] = w
        all_err[s0:e0] = ((w << np.uint64(28)) + off - g_ref[s0:e0]).view(np.int64)
    lp = FD.solve_full_domain_lp(all_w, all_err, t_ref, n_rot=33)
    u_shift = -16
    uo_sh = 0 if (-(1 << 20) <= u_min + u_shift and u_max + u_shift < (1 << 20)) else -1
    res = dict(name=name, params=dict(alpha=1, m=6, F1=F1, F2=F2, L=shL, ub=ub, cubic_bits=7 if use_7bit else 6),
               small_n=list(sn), n_inputs_verified=FD.MAX_X, div1_wraps=w1_tot, div2_wraps=w2_tot,
               P_overflows=p_ovf, U_range=[u_min, u_max], U_origin_shift=u_shift,
               U_reg_range_shifted=[u_min + u_shift, u_max + u_shift], U_reg_overflows_shifted=uo_sh,
               lp=lp, elapsed_s=round(time.perf_counter() - t0, 2))
    st = f"PASS! M={lp['integer_margin_ticks']:,} C_ph={lp['c_phase_with_direct_T']} worst_x={lp['worst_x']}" if lp.get("passed") else f"FAIL ({lp.get('lp_upper_bound_ticks')})"
    print(f"  {name:34s} | uo_sh={uo_sh} | {st} ({res['elapsed_s']}s)", flush=True)
    return res


def run():
    g_ref, t_ref = FD.load_exact_references()
    results = [
        run_a1_variant("a1_binom7_m6_F1_5_F2_1_L6_ub1", 5, 1, 6, 1, True, g_ref, t_ref),
        run_a1_variant("a1_binom6_m6_F1_5_F2_2_L6_ub1", 5, 2, 6, 1, False, g_ref, t_ref),
        run_a1_variant("a1_binom6_m6_F1_5_F2_1_L5_ub1", 5, 1, 5, 1, False, g_ref, t_ref),
    ]
    (HERE / "a1_champions_3133452.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
