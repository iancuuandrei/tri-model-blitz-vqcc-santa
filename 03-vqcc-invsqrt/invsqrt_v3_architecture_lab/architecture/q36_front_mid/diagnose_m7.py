# SPDX-License-Identifier: Apache-2.0
"""Diagnose exact U-unit error, wraparounds, worst-x causes, and true feasibility of:
  1. F1=4 DIV1 (checking ALL rounding rules & wraparounds!)
  2. F2=0 DIV2 (checking ALL rounding rules & wraparounds!)
  3. L=8 and L=9 P->U curves (checking why L8 got -2.89B: edge overflow, shift, or worst-x!)
  4. L=7 0-AND Walsh / depth-pruned curves (full margin & error breakdown!)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from folded import correction as skip_correction
from screen_m7_all import norm_root_m7, build_h_curve, fast_relaxed_lp, phase_cost, N_FULL


def div1_check(Q, delta, F1=4, j5_cin="dig", j6_cin="s6", j7_rule="mux_s6", mux_stop=15, ext7_mode="exact"):
    """Exact m=7 DIV1 with wraparound counter!"""
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    base_low = {1: 2, 2: 0, 3: 1, 4: 0, 5: max(-2, -F1), 6: max(-3, -F1)}
    wraps = 0

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = base_low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 4:
            cin = dig(p - 1, j)
        elif j == 5:
            cin = dig(p - 1, j) if j5_cin == "dig" else (s[5] if j5_cin == "s5" else (1 if j5_cin == "1" else 0))
        elif j == 6:
            if j6_cin == "s6": cin = s[6]
            elif j6_cin == "dig": cin = dig(p - 1, j)
            elif j6_cin == "1": cin = 1
            elif j6_cin == "0": cin = 0
            elif j6_cin == "ns5": cin = 1 - s[5]
            elif j6_cin == "mux_s5": cin = np.where(s[6] == s[5], dig(-5, j), dig(-4, j))
            elif j6_cin == "mux_1": cin = np.where(s[6] == 1, dig(-5, j), dig(-4, j))
            elif j6_cin == "mux_0": cin = np.where(s[6] == 0, dig(-5, j), dig(-4, j))
        else:
            if j <= mux_stop:
                if j7_rule == "mux_s6": cin = np.where(s[j] == s[6], dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_rule == "mux_s6_flip": cin = np.where(s[j] == s[6], dig(-F1 - 1, j), dig(-F1 - 2, j))
                elif j7_rule == "mux_1": cin = np.where(s[j] == 1, dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_rule == "mux_0": cin = np.where(s[j] == 0, dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_rule == "dig_m1": cin = dig(-F1 - 1, j)
                elif j7_rule == "dig_m2": cin = dig(-F1 - 2, j)
                elif j7_rule == "sj": cin = s[j]
                elif j7_rule == "nsj": cin = 1 - s[j]
                elif j7_rule == "1": cin = 1
                elif j7_rule == "0": cin = 0
                elif j7_rule == "s6": cin = s[6]
                elif j7_rule == "ns6": cin = 1 - s[6]
                elif j7_rule == "mux_s5": cin = np.where(s[j] == s[5], dig(-F1 - 2, j), dig(-F1 - 1, j))
                elif j7_rule == "mux_j7dig_rest_s6":
                    cin = dig(-F1 - 1, j) if j == 7 else np.where(s[j] == s[6], dig(-F1 - 2, j), dig(-F1 - 1, j))
            else:
                cin = dig(-F1 - 1, j)
        ext = 0
        if j == 5:
            if F1 >= 1: ext += (1 ^ s[4] ^ s[3]) << (F1 - 1)
            if F1 >= 2: ext += 1 << (F1 - 2)
        elif j == 6:
            if F1 >= 3: ext += (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            if F1 >= 4:
                if ext7_mode == "exact": ext += (s[6] ^ s[4]) << (F1 - 4)
                elif ext7_mode == "zero": ext += 0
                elif ext7_mode == "one": ext += 1 << (F1 - 4)
            if F1 >= 5: ext += (s[6] ^ s[5]) << (F1 - 5)
        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, wraps


def div2_check(Q, D, F2=0, j10="z10", j11="dig", j12_rule="mux_1", mux_stop=17, j18_rule="dig"):
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0
    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if (F2 == 0 or j <= 11) else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + F2))
        if j <= 9: cin = 0
        elif j == 10:
            cin = z[10] if j10 == "z10" else (dig(-1, 10) if j10 == "dig" else (1 if j10 == "1" else (0 if j10 == "0" else (1 - z[10]))))
        elif j == 11:
            if j11 == "dig": cin = dig(-1, 11)
            elif j11 == "mux_1": cin = np.where(z[11] == 1, dig(-1, 11), dig(-2, 11))
            elif j11 == "mux_0": cin = np.where(z[11] == 0, dig(-1, 11), dig(-2, 11))
            elif j11 == "z11": cin = z[11]
            elif j11 == "nz11": cin = 1 - z[11]
            elif j11 == "1": cin = 1
            elif j11 == "0": cin = 0
        elif j == 18 and F2 == 0:
            # At j=18 with F2=0, V has 2 bits BEFORE j=18 (V in {-2, -1, 0, 1}) and 1 bit AFTER!
            # Wait: T at j=18 has p=0, so dig(0, 18) = dig(i=9) = 0!! T == 0!
            # Let's see what happens if we add cin = v[6] or 0 or z[18]!
            if j18_rule == "dig": cin = dig(-1, 18) # i = -1 - (-9) = 8 -> ONE!
            elif j18_rule == "v6": cin = (Q >> 6) & 1 # dig(-2, 18)
            elif j18_rule == "mux_1": cin = np.where(z[18] == 1, dig(-1, 18), dig(-2, 18))
            elif j18_rule == "mux_0": cin = np.where(z[18] == 0, dig(-1, 18), dig(-2, 18))
            elif j18_rule == "z18": cin = z[18]
            elif j18_rule == "0": cin = 0
            elif j18_rule == "1": cin = 1
            elif j18_rule == "skip":
                # Keep z[19] = z[18] (or 1 - z[18] or 0) without running j=18!
                z[19] = np.zeros_like(z[18])
                continue
        else:
            if j <= mux_stop:
                if j12_rule == "mux_1": cin = np.where(z[j] == 1, dig(p - 1, j), dig(p - 2, j))
                elif j12_rule == "mux_0": cin = np.where(z[j] == 0, dig(p - 1, j), dig(p - 2, j))
                elif j12_rule == "dig_m1": cin = dig(p - 1, j)
                elif j12_rule == "dig_m2": cin = dig(p - 2, j)
                elif j12_rule == "zj": cin = z[j]
                elif j12_rule == "nzj": cin = 1 - z[j]
                elif j12_rule == "1": cin = 1
                elif j12_rule == "0": cin = 0
            else:
                cin = dig(p - 1, j)
        ext = (z[11] ^ (Q & 1)) if (F2 == 1 and j == 12) else 0
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        bits = (18 if j == 1 else 19 - j) + F2
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, wraps


def main():
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    rng = np.random.default_rng(2026)
    x_s = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        rng.integers(1, N_FULL + 1, 30000, dtype=np.int64),
    ])
    ref_s = base_ref["ref"][x_s - 1].astype(np.uint64)
    tol_s = base_ref["tol"][x_s - 1].astype(np.int64)
    k_s, q_s, dr_s = norm_root_m7(x_s)

    # Compute exact floating-point P_exact = 2^19 * (sqrt(n) - (8q+4)) / (8q+4) for x >= 4!
    # Wait: exact relation: n = (8q+4)^2 + dr.
    # Let c0 = 8q+4 = 4*(2q+1). Let sqrt(n) = c0 + r_exact, then r_exact = sqrt(c0^2 + dr) - c0.
    # DIV1 computes D ~ 2^15 * r_exact (Wait: check scale of D and P!).
    # Let's check exact U_exact from reference:
    # 1 / sqrt(n) = 1 / (c0 * sqrt(1 + dr/c0^2)).
    # In BM: (2^27 + U) / (2*(2q+1)) = 2^27 / (2d) * (1 + U/2^27) = 2^28 / c0 * (1 + U/2^27)
    # Wait: we want 1 / sqrt(n) = (1/c0) * (1 / sqrt(1 + dr/c0^2)).
    # Let eps = r_exact / c0 = sqrt(1 + dr/c0^2) - 1.
    # Then 1 / (1 + eps) = 1 - eps + eps^2 - eps^3 + ...
    # So U_exact = 2^27 * (1 / (1 + eps) - 1) = -2^27 * eps + 2^27 * eps^2 - 2^27 * eps^3 + ...
    # And P_exact = -2^26 * eps! Let's verify against baseline P_b!
    c0 = (8 * q_s + 4).astype(np.float64)
    eps = np.sqrt(1.0 + dr_s.astype(np.float64) / (c0 * c0)) - 1.0
    P_ex = -(2.0 ** 26) * eps
    U_ex = (2.0 ** 27) * (1.0 / (1.0 + eps) - 1.0)
    m_ge4 = x_s >= 4

    s_b, _ = imodel.div1(q_s, dr_s)
    D_b = imodel.div2_dividend(s_b, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    z_b, _ = imodel.div2(q_s, D_b)
    _, P_b = imodel.quotient(z_b)
    err_b = 2.0 * (P_b[m_ge4] - P_ex[m_ge4])
    print(f"BASE (F1=5, F2=1): 2*(P - P_ex) on x>=4: min={err_b.min():+.3f}, max={err_b.max():+.3f}, span={err_b.max()-err_b.min():.3f}, std={err_b.std():.3f}")
    # Also check x>=256 (k<=7, where D_b has no CODE^1/^2)
    m_ge256 = x_s >= 256
    err_b2 = 2.0 * (P_b[m_ge256] - P_ex[m_ge256])
    print(f"BASE (x>=256)    : 2*(P - P_ex):         min={err_b2.min():+.3f}, max={err_b2.max():+.3f}, span={err_b2.max()-err_b2.min():.3f}, std={err_b2.std():.3f}")

    # Check exact U_skip - U_ex!
    h_skip = skip_correction()
    u_skip = 2 * P_b + h_skip[(P_b >> 7) + 2048]
    ue_skip = u_skip[m_ge256] - U_ex[m_ge256]
    print(f"BASE U_skip - U_ex (x>=256): min={ue_skip.min():+.3f}, max={ue_skip.max():+.3f}, span={ue_skip.max()-ue_skip.min():.3f}")

    print("\n=== 1. EXHAUSTIVE SCAN OF F1=4 DIV1 (with baseline F2=1 DIV2) ===")
    for j6 in ("s6", "dig", "1", "0", "ns5", "mux_s5", "mux_1", "mux_0"):
        for j7 in ("mux_s6", "mux_s6_flip", "mux_1", "mux_0", "dig_m1", "dig_m2", "sj", "nsj", "1", "0", "mux_j7dig_rest_s6"):
            s1, _, wr = div1_check(q_s, dr_s, F1=4, j6_cin=j6, j7_rule=j7, mux_stop=15)
            if wr > 0:
                continue
            D = imodel.div2_dividend(s1, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
            z2, _ = imodel.div2(q_s, D)
            _, P = imodel.quotient(z2)
            er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
            span = er.max() - er.min()
            if span < 14.0:
                # Check LP margin across shifts!
                best_m = -10**18; best_sh = 0
                for sh in (-7, -5, -3, -1, 1):
                    h = build_h_curve(L=7, depth=13, cubic="walsh6_0and", shift=sh)
                    u = 2 * P + h[(P >> 7) + 2048]
                    if u.min() < -524288 or u.max() >= 524288: continue
                    m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                    if m_rel > best_m: best_m = m_rel; best_sh = sh
                if best_m > -2e9:
                    print(f"  F1=4 j6={j6:6s} j7={j7:17s} | wr=0 | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={span:5.2f} std={er.std():.2f} | sh={best_sh:+2d} rel_M={best_m:12,d}", flush=True)

    print("\n=== 2. EXHAUSTIVE SCAN OF F1=5 DIV1 (checking centered rounding like j6_1!) ===")
    for j5 in ("dig", "s5", "1", "0"):
        for j6 in ("s6", "dig", "1", "0", "ns5", "mux_s5", "mux_1", "mux_0"):
            for j7 in ("mux_s6", "mux_1", "mux_0", "dig_m1", "dig_m2", "mux_j7dig_rest_s6"):
                s1, _, wr = div1_check(q_s, dr_s, F1=5, j5_cin=j5, j6_cin=j6, j7_rule=j7, mux_stop=15)
                if wr > 0: continue
                D = imodel.div2_dividend(s1, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
                z2, _ = imodel.div2(q_s, D)
                _, P = imodel.quotient(z2)
                er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
                span = er.max() - er.min()
                if span < 11.2:
                    best_m = -10**18; best_sh = 0
                    for sh in (-7, -5, -3, -1, 1):
                        h = build_h_curve(L=7, depth=13, cubic="walsh6_0and", shift=sh)
                        u = 2 * P + h[(P >> 7) + 2048]
                        if u.min() < -524288 or u.max() >= 524288: continue
                        m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                        if m_rel > best_m: best_m = m_rel; best_sh = sh
                    if best_m > -5e8:
                        print(f"  F1=5 j5={j5:3s} j6={j6:6s} j7={j7:17s} | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={span:5.2f} std={er.std():.2f} | sh={best_sh:+2d} rel_M={best_m:12,d}", flush=True)

    print("\n=== 3. EXHAUSTIVE SCAN OF F2=0 DIV2 (with baseline F1=5 DIV1) ===")
    for j10 in ("z10", "dig", "1", "0"):
        for j11 in ("dig", "mux_1", "mux_0", "z11", "1", "0"):
            for j12 in ("mux_1", "mux_0", "dig_m1", "dig_m2", "zj"):
                for j18 in ("dig", "v6", "mux_1", "mux_0", "z18", "0", "1", "skip"):
                    _, P, wr = div2_check(q_s, D_b, F2=0, j10=j10, j11=j11, j12_rule=j12, mux_stop=17, j18_rule=j18)
                    if wr > 0: continue
                    er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
                    span = er.max() - er.min()
                    if span < 14.0:
                        best_m = -10**18; best_sh = 0
                        for sh in (-7, -5, -3, -1, 1):
                            h = build_h_curve(L=7, depth=13, cubic="walsh6_0and", shift=sh)
                            u = 2 * P + h[(P >> 7) + 2048]
                            if u.min() < -524288 or u.max() >= 524288: continue
                            m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                            if m_rel > best_m: best_m = m_rel; best_sh = sh
                        if best_m > -2e9:
                            print(f"  F2=0 j10={j10:3s} j11={j11:5s} j12={j12:6s} j18={j18:5s} | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={span:5.2f} std={er.std():.2f} | sh={best_sh:+2d} rel_M={best_m:12,d}", flush=True)

    print("\n=== 4. DIAGNOSE L=8 AND L=9 ON BASE P_b (exact U_curve - U_ex & why L=8 missed!) ===")
    for L in (7, 8, 9):
        B = 19 - L; half = 1 << (B - 1)
        for sh in range(-11, 10, 1):
            h = build_h_curve(L=L, depth=13, cubic="exact", shift=sh)
            u = 2 * P_b + h[(P_b >> L) + half]
            ovf = int(np.sum((u < -524288) | (u >= 524288)))
            ue = u[m_ge256] - U_ex[m_ge256]
            if ovf == 0:
                m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                if m_rel > -5e9:
                    print(f"  L={L} sh={sh:+3d} | U=[{u.min()},{u.max()}] | U-U_ex=[{ue.min():+6.2f},{ue.max():+6.2f}] span={ue.max()-ue.min():.2f} | rel_M={m_rel:12,d}", flush=True)
            elif sh in (-5, -3, -1, 1, 3):
                print(f"  L={L} sh={sh:+3d} | OVF={ovf} U=[{u.min()},{u.max()}] | U-U_ex=[{ue.min():+6.2f},{ue.max():+6.2f}]", flush=True)


if __name__ == "__main__":
    main()
