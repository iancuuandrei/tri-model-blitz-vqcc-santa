# SPDX-License-Identifier: Apache-2.0
"""Fast Track A & Track B numerical feasibility screen on 104k hard probe + full-domain L=8 oracle check.

Track A:
  - Test (F1, F2) in {(5,1), (4,1), (5,0), (4,0), (5,2)}
  - Test generalized DIV1 & DIV2 rounding modes (including NO virtual-bit `dm1` in DIV1 and DIV2!)
  - Measure wraps, 2*(P - P_ex) span/skew/std, and exact U[0]-relaxed LP margins for L=6, L=7, L=8!

Track B:
  - Exact L=8 (B=12) per-bin ORACLE margin on p_j6_1.npy AND best Track A frontends AND F2=2!
  - Test L=8 with:
      1. Exact bin-center f_even*(T8) (unconstrained per-bin oracle)
      2. Exact smooth f_ex(256*T8 + 127.5)
      3. Folded square (D16h / D15) + exact cubic / 4q_2and / custom MILP L=8 cubic
      4. L=8 + tiny 1-bit P[7] cross-term (still B=12, C in [0, 16]!)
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

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from short_parity import apply, objective, N, S
from screen_v2 import z_bits, folded_square_trunc, eval_relaxed_lp
from verify_full_domain_taps import eval_cubic_unclamped, SPECS, SN0, BASE_CFG


def div1_gen(Q, delta, F1=5, j6_mode="1", j7_mode="s", tail_mode="adapt", rows=18):
    """Generalized m=6 DIV1 for F1 in {4, 5} and configurable j=6, j=7, and j>=8 rounding."""
    m = 6
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        bj = 1 - sj
        sq_pos = 6 - 2 * j
        sh_lin = 9 - 2 * j + F1
        if sq_pos >= -F1:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh == -1:  # F1=5, j=6: exact = 2*B_full + 0.5 + sj
                T_val = B_full << 1
                if j6_mode == "s": cin = sj
                elif j6_mode == "1": cin = 1
                elif j6_mode == "2s": cin = 2 * sj
                elif j6_mode == "0": cin = 0
                elif j6_mode == "1-s": cin = bj
                else: raise ValueError(j6_mode)
            elif rsh == 0:  # F1=4, j=6: exact = B_full + 0.25 + 0.5*sj
                T_val = B_full
                j_ref = j
                if j6_mode == "s": cin = sj
                elif j6_mode == "1": cin = 1
                elif j6_mode == "0": cin = 0
                elif j6_mode == "1-s": cin = bj
                else: raise ValueError(j6_mode)
            elif rsh == 1:  # F1=5, j=7: exact = (B_full>>1) + 0.625 - 0.25*sj
                T_val = B_full >> 1
                j_ref = j
                if j7_mode == "s": cin = sj
                elif j7_mode == "1": cin = 1
                elif j7_mode == "0": cin = 0
                elif j7_mode == "1-s": cin = bj
                else: raise ValueError(j7_mode)
            elif rsh == 2:  # F1=4, j=7: exact = (B_full>>2) + 0.5*d_m1 + 0.3125 - 0.125*sj
                T_val = B_full >> 2
                d_m1 = (B_full >> 1) & 1
                d_m2 = B_full & 1  # = bj = 1 - s7
                if j7_mode == "dm1": cin = d_m1
                elif j7_mode == "adapt_s6": cin = np.where(sj == s[6], d_m2, d_m1)
                elif j7_mode == "adapt_ns6": cin = np.where(sj != s[6], d_m2, d_m1)
                elif j7_mode == "sym_s": cin = np.where(sj == 1, d_m1, d_m2)
                elif j7_mode == "sym_1ms": cin = np.where(sj == 0, d_m1, d_m2)
                elif j7_mode == "dm2": cin = d_m2
                elif j7_mode == "s": cin = sj
                elif j7_mode == "1": cin = 1
                elif j7_mode == "0": cin = 0
                else: raise ValueError(j7_mode)
            else:  # rsh >= 3
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                if tail_mode == "adapt":
                    ref_s = s[j_ref]
                    cin = np.where(sj == ref_s, d_m2, d_m1) if j <= rows - 2 else d_m1
                elif tail_mode == "adapt_s7":
                    cin = np.where(sj == s[7], d_m2, d_m1) if j <= rows - 2 else d_m1
                elif tail_mode == "adapt_all":
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                elif tail_mode == "dm1":
                    cin = d_m1
                elif tail_mode == "dm1_from9":
                    if j == 8:
                        cin = np.where(sj == s[j_ref], d_m2, d_m1)
                    else:
                        cin = d_m1
                elif tail_mode == "dm1_from10":
                    if j <= 9:
                        cin = np.where(sj == s[j_ref], d_m2, d_m1)
                    else:
                        cin = d_m1
                elif tail_mode == "sym_s":
                    cin = np.where(sj == 1, d_m1, d_m2)
                elif tail_mode == "sym_1ms":
                    cin = np.where(sj == 0, d_m1, d_m2)
                elif tail_mode == "sym_s_to16":
                    cin = np.where(sj == 1, d_m1, d_m2) if j <= rows - 2 else d_m1
                elif tail_mode == "dm2":
                    cin = d_m2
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


def div2_gen(Q, V_in, F2=1, mode="baseline"):
    """Generalized m=6 DIV2 for F2 in {0, 1, 2} and configurable rounding modes."""
    m = 6
    K = 11
    rows = 19
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << F2
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j  # 10 down to -8
        if F2 == 0:
            if sh >= 0:
                T_val = d << sh
                cin = 0
            elif sh == -1:  # j=12: exact = (d>>1) + 0.5
                T_val = d >> 1
                if mode in ("baseline", "s_dm1", "s_mux", "s_sym1ms"): cin = sj
                elif mode in ("1ms_dm1", "1ms_mux"): cin = 1 - sj
                elif mode == "const1_dm1": cin = 1
                elif mode == "const0_dm1": cin = 0
                else: raise ValueError(mode)
            elif sh == -2:  # j=13: exact = (d>>2) + 0.5*v0 + 0.25
                T_val = d >> 2
                d_m1 = (d >> 1) & 1  # v0
                d_m2 = d & 1         # 1!
                if mode in ("s_dm1", "1ms_dm1", "const1_dm1", "const0_dm1"):
                    cin = d_m1
                elif mode in ("baseline", "s_mux", "1ms_mux"):
                    cin = np.where(sj == 1, d_m1, d_m2)
                elif mode == "s_sym1ms":
                    cin = np.where(sj == 0, d_m1, d_m2)
                else:
                    raise ValueError(mode)
            else:  # j=14..19, rsh = 3..8
                rsh = -sh
                T_val = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = (d >> (rsh - 2)) & 1
                if mode in ("s_dm1", "1ms_dm1", "const1_dm1", "const0_dm1"):
                    cin = d_m1
                elif mode in ("baseline", "s_mux", "1ms_mux"):
                    cin = np.where(sj == 1, d_m1, d_m2)
                elif mode == "s_sym1ms":
                    cin = np.where(sj == 0, d_m1, d_m2)
                else:
                    raise ValueError(mode)
            ext = 0
        else:
            # F2 >= 1 (F2=1 or F2=2)
            sh_rel = sh + (F2 - 1)
            if sh_rel >= 0:
                T_val = d << (sh + F2)
                cin = 0
                ext = 0
            elif sh_rel == -1:
                T_val = (d >> 1) << 1
                if mode == "sh1_1ms": cin = (1 - sj) << 1
                elif mode == "sh1_1": cin = 2
                elif mode == "sh1_0": cin = 0
                else: cin = sj << 1
                ext = 0
            elif sh_rel == -2:
                T_val = (d >> 2) << 1
                if mode == "sh2_0": cin = 0
                elif mode == "sh2_1": cin = 2
                else: cin = ((d >> 1) & 1) << 1
                ext = 0
            else:
                rsh = -(sh + F2)
                T_val = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                if mode in ("dm1", "dm1_noext"):
                    cin = d_m1
                elif mode == "sym1ms":
                    cin = np.where(sj == 0, d_m1, d_m2)
                elif mode == "dm2":
                    cin = d_m2
                else:
                    cin = np.where(sj == 1, d_m1, d_m2)
                ext = 0 if mode == "dm1_noext" else ((s[j - 1] ^ (Q & 1)) if sh_rel == -3 else 0)
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(1, m + 3 + sh + F2)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps


def p_from_z2(z2, k):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    P ^= np.where(k <= 7, 0, k - 7)
    return P


def oracle_per_bin_f_even(q, k, p, u_ex, L, ref, tol, base_delta):
    """For each bin T = p >> L, pick optimal even f_even(T) minimizing max |2*p + f_even(T) - u_ex|
    (midpoint of [min(u_ex - 2*p), max(u_ex - 2*p)] in bin T, rounded to even), AND also test
    optimal slack-weighted midpoint using exact tolerance scaling!"""
    B = 20 - L
    half_n = 1 << (B - 1)
    T_bin = (p >> L) + half_n
    diff = u_ex - 2.0 * p  # desired f(P) = u_ex - 2*P for each input!
    n_bins = 1 << B
    lo = np.full(n_bins, np.inf)
    hi = np.full(n_bins, -np.inf)
    np.minimum.at(lo, T_bin, diff)
    np.maximum.at(hi, T_bin, diff)
    mid = 0.5 * (lo + hi)
    # Round to nearest even integer (clipped so U fits in [-2^20, 2^20-2])
    f_even_tab = (np.rint(mid / 2.0) * 2.0)
    f_even_tab = np.where(np.isfinite(f_even_tab), f_even_tab, 0.0).astype(np.int64)
    fe = f_even_tab[T_bin]
    # Also try shifting by +-2 globally? No, per-bin midpoint already has optimal per-bin shift!
    # Wait: U[0] CNOT choice is {0, +1}, so effective center of {f_even, f_even+1} is f_even + 0.5!
    # So ideal f_even is round_even(mid - 0.5)! Let's test both mid and mid - 0.5!
    best_mr = -1e30
    best_info = None
    for off in (-1.0, -0.5, 0.0, +0.5):
        ft = np.where(np.isfinite(mid), np.rint((mid + off) / 2.0) * 2.0, 0.0).astype(np.int64)
        # Enforce U_max <= 2^20 - 2 per bin!
        p_max_bin = np.full(n_bins, -(1 << 30), dtype=np.int64)
        np.maximum.at(p_max_bin, T_bin, p)
        ft = np.minimum(ft, ((1 << 20) - 2) - 2 * p_max_bin)
        ft &= ~1
        mf, mr, mi = eval_relaxed_lp(q, k, p, ft[T_bin], ref, tol, base_delta)
        if mr > best_mr:
            best_mr = mr
            best_info = (off, mf, mr, mi, float(np.max(hi[np.isfinite(hi)] - lo[np.isfinite(lo)])))
    return best_info


def test_curve_quick(q, k, p, u_ex, ref, tol, base_delta, L, cubic_name="4q_2and", cross_mode=None):
    B = 20 - L
    TL = p >> L
    ZL = z_bits(TL, B)
    so = 27 - 2 * L
    sq, _, _ = folded_square_trunc(ZL, B, so, 16, keep_half=True)
    if cubic_name == "exact":
        tfL = (2.0 * TL + 1.0) * (2.0 ** (L - 27))
        c3 = np.rint((1 << 27) * (tfL ** 3 / (1.0 - tfL))).astype(np.int64)
        c3 = np.minimum(c3, 60)
    else:
        c3 = np.minimum(eval_cubic_unclamped(ZL, cubic_name), 60)
    f_raw = sq + c3
    if cross_mode == "p7_1bit":
        # 1-bit cross term on P[7] for L=8:
        # Exact 4*t*(64*(2*p7-1)) = 256*t*(2*p7-1). On |t| in [0, 1/128], 256*|t| in [0, 2]!
        # Using m1 = 1-(Z1^Z2): 2*m1*sgn*(2*p7-1) is EVEN (just +-2!) and 1-AND!
        p7 = (p >> 7) & 1
        m1 = 1 - (ZL[1] ^ ZL[2])
        sgn = 1 - 2 * ZL[1]
        f_raw = f_raw + 2 * sgn * m1 * (2 * p7 - 1)
    elif cross_mode == "p7_2bit":
        p7 = (p >> 7) & 1
        m1 = 1 - (ZL[1] ^ ZL[2])
        m2 = 1 - (ZL[1] ^ ZL[3])
        sgn = 1 - 2 * ZL[1]
        # (2*m1 + m2) in {0,1,2,3} -> wait: 256*|t| = 2*(m1 + 0.5*m2 + 0.25) = 2*m1 + m2 + 0.5!
        f_raw = f_raw + sgn * (2 * m1 + m2) * (2 * p7 - 1)
    f_need = u_ex - 2.0 * p
    est = int(round(float(np.median(f_need - f_raw))))
    best = (-1e30, None)
    for ub in range(est - 2, est + 4):
        fe = (f_raw + ub) & ~1
        if int((2 * p + fe).max()) >= (1 << 20):
            # Clamp top bin to fit
            fe = np.minimum(fe, ((1 << 20) - 2) - 2 * p) & ~1
        mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
        if mr > best[0]:
            best = (mr, (ub, mf, mr, mi))
    return best[1]


def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    base_delta = BASE_CFG["delta"]

    # Build hard 104k probe (same as screen_v3 + extra small-q high-|t| edge points!)
    p_all = p0["p"].astype(np.int64)
    q_all = p0["q"].astype(np.int64)
    k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64)
    n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3):
        n_all[i] = SN0[i]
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
    ref = base["ref"][idx]
    tol = base["tol"][idx]
    kp, np_, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=SN0)
    assert np.array_equal(qp, q_all[idx]) and np.array_equal(kp, k_all[idx])
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)
    p_ex = (1 << 26) * t_all[idx]
    mask4 = xs_p >= 4

    print(f"Probe size: {len(idx):,} inputs (built in {time.perf_counter()-t0:.1f}s)\n", flush=True)

    # =========================================================================
    # TRACK A: (F1, F2) + DIV1/DIV2 ROUNDING SWEEP
    # =========================================================================
    print("=" * 145)
    print("=== TRACK A: (F1, F2) & DIV1/DIV2 ROUNDING SWEEP (104k HARD PROBE, EXACT U[0] RELAXED LP) ===")
    print(f"{'Config':34s} | w1  w2 | {'2(P-Pex) [min,max]':18s} | sp   | std  | {'L6_4q2 M':11s} {'ph':6s} | {'L7_4q2 M':11s} {'ph':6s} | {'L8_ORAC M':11s} {'ph':6s}")
    print("-" * 145, flush=True)

    configs = [
        # Reference baselines
        ("F1=5 F2=1 p0_base",           5, "s",   "s",        "adapt",      1, "baseline"),
        ("F1=5 F2=1 j6_1 (CURRENT #1)", 5, "1",   "s",        "adapt",      1, "baseline"),
        # F1=5 DIV1 NO-MUX (saves ~25-30 T in DIV1!!)
        ("F1=5 F2=1 j6_1 D1_dm1",       5, "1",   "s",        "dm1",        1, "baseline"),
        ("F1=5 F2=1 j6_1 D1_dm1_fr9",   5, "1",   "s",        "dm1_from9",  1, "baseline"),
        ("F1=5 F2=1 j6_1 D1_dm1_fr10",  5, "1",   "s",        "dm1_from10", 1, "baseline"),
        ("F1=5 F2=1 j6_1 D1_sym_s",     5, "1",   "s",        "sym_s",      1, "baseline"),
        ("F1=5 F2=1 j6_1 D1_sym_1ms",   5, "1",   "s",        "sym_1ms",    1, "baseline"),
        ("F1=5 F2=1 j6_1 D1_adapt_all", 5, "1",   "s",        "adapt_all",  1, "baseline"),
        # F1=5 DIV2 NO-MUX (saves ~12-15 T in DIV2!!)
        ("F1=5 F2=1 j6_1 D2_dm1",       5, "1",   "s",        "adapt",      1, "dm1"),
        ("F1=5 F2=1 j6_1 D2_dm1_noext", 5, "1",   "s",        "adapt",      1, "dm1_noext"),
        ("F1=5 F2=1 j6_1 D2_sym1ms",    5, "1",   "s",        "adapt",      1, "sym1ms"),
        ("F1=5 F2=1 j6_1 D2_sh1_1ms",   5, "1",   "s",        "adapt",      1, "sh1_1ms"),
        ("F1=5 F2=1 j6_1 D1+D2_dm1",    5, "1",   "s",        "dm1",        1, "dm1"),
        # F1=4, F2=1 (HUGE: -30 to -45 T in DIV1!!)
        ("F1=4 F2=1 j6s j7dm1 dm1",     4, "s",   "dm1",      "dm1",        1, "baseline"),
        ("F1=4 F2=1 j6s j7dm1 adapt6",  4, "s",   "dm1",      "adapt",      1, "baseline"),
        ("F1=4 F2=1 j6s j7dm1 adapt7",  4, "s",   "dm1",      "adapt_s7",   1, "baseline"),
        ("F1=4 F2=1 j6s j7a6  adapt6",  4, "s",   "adapt_s6", "adapt",      1, "baseline"),
        ("F1=4 F2=1 j6s j7na6 adapt6",  4, "s",   "adapt_ns6","adapt",      1, "baseline"),
        ("F1=4 F2=1 j6s j7dm1 sym_s",   4, "s",   "dm1",      "sym_s",      1, "baseline"),
        ("F1=4 F2=1 j6s j7dm1 sym_1ms", 4, "s",   "dm1",      "sym_1ms",    1, "baseline"),
        ("F1=4 F2=1 j6s j7ss  sym_s",   4, "s",   "sym_s",    "sym_s",      1, "baseline"),
        ("F1=4 F2=1 j6_1 j7dm1 dm1",    4, "1",   "dm1",      "dm1",        1, "baseline"),
        ("F1=4 F2=1 j6_0 j7dm1 dm1",    4, "0",   "dm1",      "dm1",        1, "baseline"),
        ("F1=4 F2=1 j6s j7dm1 D1+2dm1", 4, "s",   "dm1",      "dm1",        1, "dm1"),
        # F1=5, F2=0 (HUGE: -18 to -25 T in DIV2!!)
        ("F1=5 F2=0 j6_1 D2_s_mux",     5, "1",   "s",        "adapt",      0, "s_mux"),
        ("F1=5 F2=0 j6_1 D2_s_dm1",     5, "1",   "s",        "adapt",      0, "s_dm1"),
        ("F1=5 F2=0 j6_1 D2_1ms_mux",   5, "1",   "s",        "adapt",      0, "1ms_mux"),
        ("F1=5 F2=0 j6_1 D2_1ms_dm1",   5, "1",   "s",        "adapt",      0, "1ms_dm1"),
        ("F1=5 F2=0 j6_1 D2_s_sym1ms",  5, "1",   "s",        "adapt",      0, "s_sym1ms"),
        ("F1=5 F2=0 j6_1 D1dm1+D2sdm1", 5, "1",   "s",        "dm1",        0, "s_dm1"),
        # F1=4, F2=0 (DOUBLE DROP: -50 to -65 T!!)
        ("F1=4 F2=0 j6s j7dm1 D2smux",  4, "s",   "dm1",      "dm1",        0, "s_mux"),
        ("F1=4 F2=0 j6s j7dm1 D2sdm1",  4, "s",   "dm1",      "dm1",        0, "s_dm1"),
        ("F1=4 F2=0 j6s j7dm1 a6+smux", 4, "s",   "dm1",      "adapt",      0, "s_mux"),
        # F1=5, F2=2 (HIGH PRECISION FOR L=8!)
        ("F1=5 F2=2 j6_1 D2_base",      5, "1",   "s",        "adapt",      2, "baseline"),
        ("F1=5 F2=2 j6_1 D2_dm1",       5, "1",   "s",        "adapt",      2, "dm1"),
        ("F1=5 F2=2 j6_1 D1dm1+D2dm1",  5, "1",   "s",        "dm1",        2, "dm1"),
    ]

    saved_p = {}
    results = []
    for name, f1, j6m, j7m, tm, f2, d2m in configs:
        s1, _, w1 = div1_gen(qp, drp, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_gen(qp, D, F2=f2, mode=d2m)
        P_v = p_from_z2(z2, kp)
        e_p = 2.0 * (P_v[mask4] - p_ex[mask4])
        emin, emax, esp, estd = float(e_p.min()), float(e_p.max()), float(np.ptp(e_p)), float(e_p.std())

        if w1 > 0 or w2 > 0:
            print(f"{name:34s} | {w1:3d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}]     | {esp:4.2f} | {estd:4.2f} | WRAP!", flush=True)
            continue

        _, _, m6, _ = test_curve_quick(qp, kp, P_v, u_ex, ref, tol, base_delta, L=6, cubic_name="4q_2and")
        _, _, m7, _ = test_curve_quick(qp, kp, P_v, u_ex, ref, tol, base_delta, L=7, cubic_name="4q_2and")
        _, _, m8o, _, bin_sp = oracle_per_bin_f_even(qp, kp, P_v, u_ex, L=8, ref=ref, tol=tol, base_delta=base_delta)

        p6 = f"{objective(m6):6.2f}" if m6 > 0 else "  FAIL"
        p7 = f"{objective(m7):6.2f}" if m7 > 0 else "  FAIL"
        p8 = f"{objective(m8o):6.2f}" if m8o > 0 else "  FAIL"
        print(f"{name:34s} | {w1:3d} {w2:2d} | [{emin:+6.2f},{emax:+6.2f}]     | {esp:4.2f} | {estd:4.2f} | {m6:11.0f} {p6} | {m7:11.0f} {p7} | {m8o:11.0f} {p8}", flush=True)

        results.append(dict(name=name, F1=f1, j6=j6m, j7=j7m, tail=tm, F2=f2, d2=d2m,
                            e_min=emin, e_max=emax, e_span=esp, e_std=estd,
                            m6=float(m6), m7=float(m7), m8_oracle=float(m8o), l8_bin_span=bin_sp))
        if m8o > -1.5e8 or name in ("F1=5 F2=1 j6_1 (CURRENT #1)", "F1=5 F2=1 j6_1 D1_dm1", "F1=5 F2=2 j6_1 D2_base", "F1=4 F2=1 j6s j7dm1 dm1", "F1=5 F2=0 j6_1 D2_s_dm1"):
            saved_p[name] = P_v

    # =========================================================================
    # TRACK B: L=8 DEEP PROBE (ORACLE + EXACT CUBIC + 1-BIT CROSS P[7])
    # =========================================================================
    print("\n" + "=" * 125)
    print("=== TRACK B: L=8 (B=12, C in [0,16]) FEASIBILITY DEEP PROBE ===")
    print(f"{'Frontend':34s} | {'L8 Mode':22s} | {'M_fix':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph':8s}")
    print("-" * 125, flush=True)
    for fname, P_v in saved_p.items():
        for mode_lbl, cname, cmode in [
            ("S_D16h + 4q_2and",      "4q_2and", None),
            ("S_D16h + exact_cubic",  "exact",   None),
            ("S_D16h + 4q2 + p7_1b",  "4q_2and", "p7_1bit"),
            ("S_D16h + 4q2 + p7_2b",  "4q_2and", "p7_2bit"),
        ]:
            ub, mf, mr, mi = test_curve_quick(qp, kp, P_v, u_ex, ref, tol, base_delta, L=8, cubic_name=cname, cross_mode=cmode)
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{fname:34s} | {mode_lbl:22s} | {mf:12.0f} | {mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)

    (HERE / "screen_track_ab.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved screen_track_ab.json in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
