# SPDX-License-Identifier: Apache-2.0
"""Fast 5-second exact audit of:
  1. Zero-AND Walsh-Hadamard cubic + quartic error for FIVE (80*x^3 + 1.09*x^4)!
  2. Exact 0-AND Walsh R1 column counts for LIFT Reverse R1 on A7_new!
  3. Exact LIFT Forward A4 arithmetic decomposition C_hi = q_base(A4) + cmp(c0..c2, thr(A4))!
  4. Exact 3.13M REL33 test of 0-AND Walsh FIVE curve on 646T_L7 & 649T_L7 & 664T_L7!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_v2 import z_bits
from phase1_screen import h_taylor_m6, eval_relaxed_m6, MAX_X
import explore_short as E
import test_centered as T_mod


def main():
    # First verify exact Z_k -> x relation from screen_v2.z_bits!
    B = 13; hn = 4096
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)
    # Check screen_v2 convention: Z[1] = (t<0), Z[k] = bit of t? Let's inspect!
    # Wait: t_mid = (t + 0.5) / 4096 in [-1, 1].
    # For signed 2's complement t = -4096*b_{12} + sum_{k=0}^{11} 2^k b_k:
    #   b_{12} = (t < 0) = Z[1].
    #   Wait: in screen_v2, Z[k] = ((t >> (B - k)) & 1) ^ (1 if k >= 2 else 0)?
    #   Let's compute exact linear coefficients of x = (t + 0.5)/4096 in s_k = 1 - 2*Z[k]!
    x_ex = (t_grid.astype(np.float64) + 0.5) / 4096.0
    s_g = [None] + [1.0 - 2.0 * Z[k].astype(np.float64) for k in range(1, B + 1)]
    w_g = [None] + [float(np.mean(x_ex * s_g[k])) for k in range(1, B + 1)]
    x_rec = sum(w_g[k] * s_g[k] for k in range(1, B + 1))
    print(f"Exact Walsh weights w_g[1..6] = {[round(w_g[k], 6) for k in range(1, 7)]}, err={np.abs(x_rec - x_ex).max():.2e}")

    # =========================================================================
    # 1. ZERO-AND WALSH CUBIC + QUARTIC FOR FIVE (80*x^3 + 1.09375*x^4)!
    # =========================================================================
    print("\n=== 1. ZERO-AND WALSH CUBIC + QUARTIC ERROR (H_c = 80*x^3 + 35/32*x^4) ===", flush=True)
    p_mid = (t_grid.astype(np.float64) + 0.5) * 128.0
    pf = p_mid / (2.0 ** 26)
    H_sq_ex = 1.5 * (2.0 ** 26) * (pf ** 2)
    H_c_ex = (2.5 * (pf ** 3) + (35.0 / 8.0) * (pf ** 4)) * (2.0 ** 26)
    H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 26)
    leg = np.abs(t_grid) <= (520224 >> 7)

    w2 = sum(w_g[k] ** 2 for k in range(1, B + 1))
    # Exact projection of quartic onto pairs s_i*s_j (absorbs into H_sq pairs for 0.00 T!!):
    q4_ex = (35.0 / 32.0) * (x_ex ** 4)
    q4_const = float(np.mean(q4_ex))
    q4_pairs = {}
    for i in range(1, 8):
        for j in range(i + 1, 9):
            c_ij = float(np.mean(q4_ex * s_g[i] * s_g[j]))
            if abs(c_ij) > 0.01:
                q4_pairs[(i, j)] = c_ij
    print(f"  Quartic pair coeffs > 0.01H: { {k: round(v, 3) for k, v in q4_pairs.items()} }")

    # Show exact linear & triple coeffs of 80*x^3 (in H-units AND divided by 3 in Q-units!)
    print("  Linear terms of 80*x^3 (in H-units, coeff of s_i = 1 - 2*Z[i]):")
    for i in range(1, 9):
        ci = 80.0 * w_g[i] * (3 * w2 - 2 * w_g[i] ** 2)
        print(f"    s_{i}: {ci:+8.3f} H  (= {ci/3:+7.3f} Q, delta per Z_{i} = {-2*ci:+8.3f} H = {-2*ci/3:+7.3f} Q)")
    print("  Triple terms of 80*x^3 (delta per t_ijk = Z_i^Z_j^Z_k):")
    for ijk in range(6, 13):
        ts = [(i, j, k) for i in range(1, 10) for j in range(i+1, 10) for k in range(j+1, 11) if i+j+k == ijk]
        if ts:
            i, j, k = ts[0]
            ct = 80.0 * 6 * w_g[i] * w_g[j] * w_g[k]
            print(f"    i+j+k={ijk:2d} ({len(ts):2d} triples): coeff(s)={ct:+7.4f} H -> delta(t)={-2*ct:+7.4f} H ({-2*ct/3:+7.4f} Q)")

    for max_ijk in (9, 10, 11, 12):
        val = np.zeros_like(H_c_ex)
        n_lin = 0; n_tri = 0
        thr = 80.0 * 6 * (2.0 ** (-max_ijk))
        for i in range(1, 10):
            ci = 80.0 * w_g[i] * (3 * w2 - 2 * w_g[i] ** 2)
            if abs(ci) >= thr:
                val += ci * s_g[i]; n_lin += 1
        for i in range(1, 10):
            for j in range(i + 1, 10):
                for k in range(j + 1, 11):
                    if i + j + k <= max_ijk:
                        val += 80.0 * 6 * w_g[i] * w_g[j] * w_g[k] * (s_g[i] * s_g[j] * s_g[k])
                        n_tri += 1
        q4_p = np.full_like(q4_ex, q4_const)
        for (i, j), cij in q4_pairs.items():
            q4_p += cij * s_g[i] * s_g[j]
        e_no_q4 = float(np.abs(val[leg] - H_c_ex[leg]).max())
        e_q4 = float(np.abs((val + q4_p)[leg] - H_c_ex[leg]).max())
        print(f"  Walsh cubic i+j+k<={max_ijk:2d} ({n_lin} lin + {n_tri:2d} tri): err_no_q4={e_no_q4:.3f}H, err_with_0AND_q4={e_q4:.3f}H", flush=True)

    # =========================================================================
    # 2. EXACT 0-AND WALSH R1 FOR LIFT REVERSE (T_new -> C[1], C[2])!
    # =========================================================================
    print("\n=== 2. EXACT 0-AND WALSH R1 ON T_new (A7_new, lbits=2, s=1) ===", flush=True)
    db = np.load(HERE / "db_f5dm1_1ms_d2m19.npy", mmap_mode="r")
    P = np.unique(db["p"].astype(np.int64))
    H_tab = h_taylor_m6(7, 0) >> 1
    T = P >> 7; L_in = P & 127
    S = L_in + H_tab[T + hn]
    L_out = S & 127; C = S >> 7; c0 = C & 1
    T_new = T + C
    Zn = z_bits(T_new, 13)
    sn = [None] + [1.0 - 2.0 * Zn[k].astype(np.float64) for k in range(1, 10)]
    L_hi2 = (L_out & 0x60) + 16.0
    # Check exact H_sq(T_new) in Zn:
    # Since w_g[k] = -2^(-k) for k>=1? Wait: w_g[1]=+0.5 or -0.5 -> s_i*s_j has sign w_g[i]*w_g[j]!
    # Let's use exact w_g[i]*w_g[j]!
    for mij in (8, 9, 10):
        # 6144 * x_new^2 = 6144*w2 + 12288 * sum_{i<j} w_i*w_j * s_i*s_j
        hsq_t = np.full(len(T_new), 6144.0 * w2)
        n_p = 0
        for i in range(1, 9):
            for j in range(i + 1, 9):
                if i + j <= mij:
                    hsq_t += 12288.0 * w_g[i] * w_g[j] * (sn[i] * sn[j])
                    n_p += 1
        for c_lbl, c_val in [
            ("NO cubic",             0.0),
            ("-64 lin(s1,s2)",       -64.0 * sum(w_g[i]*(3*w2 - 2*w_g[i]**2)*sn[i] for i in (1, 2))),
            ("-64 lin(s1..3)+t123",  -64.0 * sum(w_g[i]*(3*w2 - 2*w_g[i]**2)*sn[i] for i in (1, 2, 3))
                                     - 64.0 * 6 * w_g[1]*w_g[2]*w_g[3] * (sn[1]*sn[2]*sn[3])),
            ("-64 lin(s1..3)+t123+t124", -64.0 * sum(w_g[i]*(3*w2 - 2*w_g[i]**2)*sn[i] for i in (1, 2, 3))
                                     - 64.0 * 6 * w_g[1]*w_g[2]*w_g[3] * (sn[1]*sn[2]*sn[3])
                                     - 64.0 * 6 * w_g[1]*w_g[2]*w_g[4] * (sn[1]*sn[2]*sn[4])),
        ]:
            X_hat = hsq_t + c_val - L_hi2 + 64.0
            res = X_hat - 128.0 * C
            span = res.max() - res.min()
            mid = 0.5 * (res.max() + res.min())
            C_dec = 2 * np.floor((X_hat - mid + 128.0 - 128.0 * c0) / 256.0).astype(np.int64) + c0
            errs = int(np.sum((C_dec & 7) != (C & 7)))
            print(f"  0-AND R1 ij<={mij:2d} ({n_p:2d}p) + {c_lbl:26s}: span={span:5.1f} -> errs={errs}", flush=True)

    # =========================================================================
    # 3. EXACT ARITHMETIC FORMULA FOR LIFT FORWARD (C[3], C[4], C[5]) ON A4 / A5!
    # =========================================================================
    print("\n=== 3. LIFT FORWARD ARITHMETIC DECOMPOSITION ON A4 (4 bits) & A5 (5 bits) ===", flush=True)
    mag_old = np.where(T < 0, ~T, T)
    A4 = mag_old >> 8; A5 = mag_old >> 7; s_old = (T < 0).astype(np.int64)
    # Check C - floor(3 * A5^2 / 64) or similar!
    # Remember: C ~ (3/1024) * (|T|/16)^2? Let's check exact formula:
    #   H = 1.5 * 4096 * (|T|/4096)^2 = 1.5 * T^2 / 4096
    #   C = H/128 + L_in/128 = 3 * T^2 / 2^20 + [0, 1)
    #   For A5 = |T| >> 7 (0..31): |T| = 128 * (A5 + eps), eps in [0, 1)
    #   3 * T^2 / 2^20 = 3 * (A5 + eps)^2 / 64!!
    #   Check span of C - (3 * (A5 + 0.5)^2 / 64)!
    for k_bits, Ak, denom in [(4, A4, 16.0), (5, A5, 64.0)]:
        c_est = 3.0 * ((Ak + 0.5) ** 2) / denom + 0.5 + 0.625 * (1 - 2 * s_old) * ((Ak / (1 << k_bits)) ** 3)
        diff = C - c_est
        print(f"  A{k_bits} with cubic: C - c_est in [{diff.min():+5.2f}, {diff.max():+5.2f}] (span={diff.max()-diff.min():.2f} < 8?)", flush=True)
        c_est0 = 3.0 * ((Ak + 0.5) ** 2) / denom + 0.5
        diff0 = C - c_est0
        print(f"  A{k_bits} NO cubic:   C - c_est in [{diff0.min():+5.2f}, {diff0.max():+5.2f}] (span={diff0.max()-diff0.min():.2f} < 8?)", flush=True)

    # Check exact C_mod8-assisted decoding from A4 + (c0, c1, c2):
    # For each A4 in 0..15, find a single integer M(A4) such that C in [M(A4), M(A4) + 7] for ALL inputs!
    # Then C = M(A4) + ((C_mod8 - M(A4)) & 7) -> ONLY a 3-bit subtraction + 3-bit addition!!
    # Check if M(A4) exists!
    c_mod8 = C & 7
    print("  Check existence of M(A4) with C in [M(A4), M(A4)+7]:")
    M_a4 = []
    for a in range(16):
        m = (A4 == a)
        lo, hi = int(C[m].min()), int(C[m].max())
        ok = (hi - lo <= 7)
        M_a4.append(lo)
        print(f"    A4={a:2d}: C in [{lo:2d},{hi:2d}] (width={hi-lo}, ok={ok})  M={lo:2d} = {lo>>3}*8 + {lo&7}")
    # Verify exact reconstruction C == (M_a4[A4] >> 3)*8 + c_mod8 + 8*(c_mod8 < (M_a4[A4] & 7))!!
    M_arr = np.array(M_a4, dtype=np.int64)[A4]
    C_rec = ((M_arr >> 3) + (c_mod8 < (M_arr & 7)).astype(np.int64)) * 8 + c_mod8
    print(f"  EXACT A4 ARITHMETIC RECONSTRUCTION ERRORS = {int(np.sum(C_rec != C))} / {len(C)}!!")
    # Check minimal AND complexity of M_arr (6 bits: m0..m5 as functions of 4 bits a0..a3)!
    from audit_lift_exact_cost import gf2_min_degree_anf, fmt_anf
    a_keys = np.arange(16, dtype=np.int64)
    a_names = ["a0", "a1", "a2", "a3"]
    # Try choosing any M(a) in [hi-7, lo] to minimize AND count of (m0..m5)!
    print("  Freedom intervals [hi-7, lo] for M(a):")
    for a in range(16):
        m = (A4 == a)
        lo, hi = int(C[m].min()), int(C[m].max())
        print(f"    A4={a:2d}: M in [{max(0, hi-7):2d} .. {lo:2d}] (3*a^2//16 = {(3*a*a)//16:2d})")
    # Check M(a) = (3*a*a)//16!
    M_sq = np.array([(3 * a * a) // 16 for a in range(16)], dtype=np.int64)
    ok_sq = int(np.sum((((M_sq[A4] >> 3) + (c_mod8 < (M_sq[A4] & 7))) * 8 + c_mod8) != C))
    print(f"  M(a) = floor(3*a^2 / 16): errors = {ok_sq}!")
    for off in range(-4, 5):
        M_t = np.maximum(0, np.array([(3 * a * a + off) // 16 for a in range(16)], dtype=np.int64))
        e_t = int(np.sum((((M_t[A4] >> 3) + (c_mod8 < (M_t[A4] & 7))) * 8 + c_mod8) != C))
        if e_t == 0:
            print(f"  EXACT 0-ERROR FORMULA: M(a) = floor((3*a^2 + {off:+d}) / 16)!! Values = {M_t.tolist()}")
            for bi in range(6):
                deg, terms = gf2_min_degree_anf(a_keys, (M_t >> bi) & 1, 4)
                print(f"    M[{bi}]: deg={deg}, ANF = {fmt_anf(terms, a_names)}")


if __name__ == "__main__":
    main()
