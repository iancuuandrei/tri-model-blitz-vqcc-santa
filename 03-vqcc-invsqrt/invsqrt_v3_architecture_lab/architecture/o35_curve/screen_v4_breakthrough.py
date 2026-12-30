# SPDX-License-Identifier: Apache-2.0
"""Screen v4: Fixed Chebyshev 2-piece cubic (2-4 ANDs), bit-dropped step2_in_P (P[0] free!),
D14 (0-maj!), D15 (no-h), L=6/7/8, tested on BOTH p0_base (unchanged front) AND DIV1 j6_1 / j6_1_j17!
"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from verify_a1_pass import binom_cubic_a1_m6_7bit
from short_parity import apply, objective, N, S
from screen_v2 import z_bits, folded_square_trunc, eval_relaxed_lp
from screen_v3_comprehensive import div1_param, div2_std, cubic_walsh_U

def cubic_2piece_cheb(Z, variant="4and_U"):
    """FIXED Chebyshev midpoint-corrected 2-piece integer cubic (ZERO LUT, 2-5 ANDs!).
    v = (16*m2 + 8*m3 + 4*m4 + 2*m5 + m6 + 0.5) / 32 in [0, 1).
    Exact Chebyshev fit on v in [0, 1]:
      m1 = 0: 8*v^3  approx  12*v^2 - 3*v + 0.25  (max err 0.25 ULP!)
              or simply 8*v^2 - 0.59 (max err 0.59 ULP!)
      m1 = 1: 8 + 24*v + 24*v^2 + 8*v^3  approx  8.25 + 21*v + 36*v^2  (max err 0.25 ULP!)
    Also quartic: 0.5 * x^4 approx 0.5 * (m1 & m2) (in U units, even/positive!).
    Let's compute EXACT integer expressions in (m1..m6) and ONLY 2..5 ANDs!
    """
    z1 = Z[1]
    sgn = 1 - 2 * z1
    m1 = 1 - (z1 ^ Z[2])
    m2 = 1 - (z1 ^ Z[3])
    m3 = 1 - (z1 ^ Z[4])
    m4 = 1 - (z1 ^ Z[5])
    m5 = 1 - (z1 ^ Z[6])
    m6 = 1 - (z1 ^ Z[7])
    a = m2 & m3
    b = m2 & m4
    cc = m2 & m5
    dd = m3 & m4

    if variant == "4and_U":
        # Exact Chebyshev expansion of 8.25 + 21*v + 36*v^2 with midpoint +1/32 (in U units):
        #   const: 8.25 + 21/32 + 36/1024 = 8.94 -> 9
        #   m2: 10.5 + 9 + 1.125 = 20.625 -> 21
        #   m3: 5.25 + 2.25 + 0.5625 = 8.06 -> 8
        #   m4: 2.625 + 0.5625 + 0.28 = 3.47 -> 3  (or 4)
        #   m5: 1.31 + 0.14 + 0.14 = 1.59 -> 2
        #   m6: 0.66 + 0.07 = 0.73 -> 1
        #   a=m2&m3: 9, b=m2&m4: 4.5 -> 5 (or 4), cc=m2&m5: 2.25 -> 2, dd=m3&m4: 2.25 -> 2
        # On m1=0: 12*v^2 - 3*v + 0.25:
        #   m2: 3 - 1.5 + 0.375 = 1.875 -> 2
        #   m3: 0.75 - 0.75 + 0.19 = 0.19 -> 0
        #   a=m2&m3: 3, b=m2&m4: 1.5 -> 2, cc=m2&m5: 0.75 -> 1, dd=m3&m4: 0.75 -> 1
        # Look how clean the shared core is!!
        #   q0 = 2*m2 + 3*a + 2*b + cc + dd   (in 0..9! Approximates 8*v^3 on m1=0 to +-0.6 ULP!)
        #   Notice 3*q0 = 6*m2 + 9*a + 6*b + 3*cc + 3*dd (slightly high on b,cc,dd by 1)
        #   Even cleaner: q_core = 9*a + 5*b + 2*cc + 2*dd  (exact on m1=1!)
        #   And on m1=0: 2*m2 + 3*a + b + (cc | dd?) -> or just (q_core + 1) // 3? No, keep pure binary!
        #   PURE BINARY: let q = 4*a + 2*b + cc + dd  (4 ANDs, 0..8, binary weights 4,2,1,1!!)
        #   Then on m1=1: 2*q + a + 21*m2 + 8*m3 + 4*m4 + 2*m5 + m6 + 8 (max=8+21+8+4+2+1+16+1=61 -> cap 60!)
        #   And on m1=0: (q >> 1) + 2*m2 + a  (Wait: (q>>1)+a = 3*a + b + (cc+dd>>1), range 0..7! Pure binary!)
        q_bin = 4 * a + 2 * b + cc + dd  # 0..8
        mag1 = 8 + 21 * m2 + 8 * m3 + 3 * m4 + 2 * m5 + m6 + 2 * q_bin + a + b  # wait: 2*q+a+b = 9a+5b+2c+2d!
        mag0 = 2 * m2 + 2 * a + b + ((a + cc + dd) >> 1)  # wait: 3a+b+... let's check simpler: 2*m2 + 3*a + b + cc
        mag0 = 2 * m2 + 3 * a + b + cc
        mag = np.where(m1 == 1, mag1, mag0)
        # Quartic: +0.5 at edge -> +1 when m1 & m2 & m3 (only 1 extra AND or omit!)
        return np.minimum(sgn * mag, 60)

    elif variant == "4and_pow2_U":
        # Pure power-of-2 shared q_bin = 4*a + 2*b + cc + dd (4 ANDs):
        # On m1=1: mag1 = 9 + 21*m2 + 8*m3 + 4*m4 + 2*m5 + m6 + 2*q_bin + a  (coeffs: 9a, 4b, 2c, 2d)
        # On m1=0: mag0 = 2*m2 + (q_bin >> 1) + a  (coeffs: 3a, 1b, 0.5c, 0.5d)
        q_bin = 4 * a + 2 * b + cc + dd
        mag1 = 9 + 21 * m2 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + 2 * q_bin + a
        mag0 = 2 * m2 + a + (q_bin >> 1)
        mag = np.where(m1 == 1, mag1, mag0)
        return np.minimum(sgn * mag, 60)

    elif variant == "3and_U":
        # ONLY 3 ANDs: a = m2 & m3, b = m2 & m4, cc = m2 & m5! (NO m3 & m4!)
        # Compensate missing 2.25*(m3&m4) into m3(+1), m4(+1) on m1=1:
        mag1 = 9 + 21 * m2 + 9 * m3 + 4 * m4 + 2 * m5 + m6 + 9 * a + 5 * b + 2 * cc
        mag0 = 2 * m2 + 3 * a + b + cc
        mag = np.where(m1 == 1, mag1, mag0)
        return np.minimum(sgn * mag, 60)

    elif variant == "2and_U":
        # ONLY 2 ANDs: a = m2 & m3, b = m2 & m4!
        mag1 = 9 + 22 * m2 + 9 * m3 + 4 * m4 + 3 * m5 + m6 + 9 * a + 5 * b
        mag0 = 2 * m2 + 3 * a + 2 * b
        mag = np.where(m1 == 1, mag1, mag0)
        return np.minimum(sgn * mag, 60)

    elif variant == "4and_intP":
        # INTEGER IN P (even in U! 2*mag_p):
        # Half of mag1: 4.5 + 10.5*m2 + 4*m3 + 1.75*m4 + 0.8*m5 + 4.5*a + 2.25*b + 1.1*cc + 1.1*dd
        mag1_p = 5 + 10 * m2 + 4 * m3 + 2 * m4 + m5 + 5 * a + 2 * b + cc + dd
        mag0_p = m2 + 2 * a + b
        mag_p = np.where(m1 == 1, mag1_p, mag0_p)
        return np.minimum(2 * sgn * mag_p, 60)

    elif variant == "5and_exact_U":
        # 5 ANDs: a=m2&m3, b=m2&m4, cc=m2&m5, dd=m3&m4, ee=m3&m5 (plus quartic m1&m2)
        ee = m3 & m5
        mag1 = 9 + 21 * m2 + 8 * m3 + 3 * m4 + 2 * m5 + m6 + 9 * a + 5 * b + 2 * cc + 2 * dd + ee
        mag0 = 2 * m2 + 3 * a + b + ((cc + dd + 1) >> 1)
        mag = np.where(m1 == 1, mag1, mag0)
        c4 = (m1 & m2)  # +1 on top half of m1=1? Actually 0.5*x^4 is 0.5 at x=1, 0.16 at x=0.75 -> only ~0.5 at m1=m2=1
        return np.minimum(sgn * mag + (c4 & m3), 60)

    raise ValueError(variant)

def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    base_delta = specs[0]["lp"]["delta"]

    # Check pure cubic accuracy on legal grid FIRST!
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    leg = np.abs(tf) <= 1.0 / 128.5
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
    Zg = z_bits(t_grid, 14)

    print("=== FIXED CHEBYSHEV 2-PIECE INTEGER CUBIC ACCURACY (legal |t|<=1/128.5, in U ULPs) ===")
    for nm, val in [
        ("binom7_cap60 (ref)", np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)),
        ("2p_cheb_5and_exact_U", cubic_2piece_cheb(Zg, "5and_exact_U")),
        ("2p_cheb_4and_U", cubic_2piece_cheb(Zg, "4and_U")),
        ("2p_cheb_4and_pow2_U", cubic_2piece_cheb(Zg, "4and_pow2_U")),
        ("2p_cheb_3and_U", cubic_2piece_cheb(Zg, "3and_U")),
        ("2p_cheb_2and_U", cubic_2piece_cheb(Zg, "2and_U")),
        ("2p_cheb_4and_intP", cubic_2piece_cheb(Zg, "4and_intP")),
    ]:
        e = val[leg] - c34_ex[leg]
        print(f"  {nm:24s} | err=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):5.2f} std={e.std():.3f}")

    # Build hard 104k probe:
    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = sn0[i]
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
    q = q_all[idx]; k = k_all[idx]
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)

    kp, np_, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=sn0)
    p_variants = {"p0_base": p_all[idx]}
    for nm, j6, j7, tm in [("j6_1", "1", "s", "adapt"), ("j6_1_j17", "1", "s", "adapt_j17")]:
        s1, _, w1 = div1_param(qp, drp, j6, j7, tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_std(qp, D, F=1)
        assert w1 == 0 and w2 == 0
        P_v = -(z2[1] << 19)
        for jj in range(2, 21): P_v += (1 - z2[jj]) << (20 - jj)
        P_v ^= np.where(kp <= 7, 0, kp - 7)
        p_variants[nm] = P_v

    for pv_name in ["p0_base", "j6_1", "j6_1_j17"]:
        p = p_variants[pv_name]
        f_needed = u_ex - 2.0 * p
        print("\n" + "=" * 120)
        print(f"=== BREAKTHROUGH SCREEN ON [{pv_name}] (104k hard probe, exact U[0] CNOT relaxation) ===")
        print(f"{'Candidate':48s} | ub | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
        print("-" * 120)

        def test_one(name, f_raw, force_step4=False):
            est = int(round(float(np.median(f_needed - f_raw))))
            ubs = list(range(est - 2, est + 4))
            best = (-1e18, None)
            for ub in ubs:
                if force_step4:
                    fe = ((f_raw + ub + 2) & ~3)  # multiple of 4 in U = multiple of 2 in P -> P[0] UNTOUCHED!
                else:
                    fe = (f_raw + ub) & ~1
                mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
                if mr > best[0]:
                    best = (mr, (ub, mf, mr, mi))
            ub, mf, mr, mi = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{name:48s} | {ub:+2d} | {mf:12.0f} | {mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)

        T6 = p >> 6; Z6 = z_bits(T6, 14)
        sq16h, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
        sq15, _, _ = folded_square_trunc(Z6, 14, 15, 15, keep_half=False)
        sq15_i6, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=6, keep_half=False)
        sq15_k67, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=7, keep_half=False, custom_drop=[(6,8),(6,9),(7,8)])
        sq14_i6, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False)
        sq14_i5, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=5, keep_half=False)
        sq14_k67, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False, custom_drop=[(6,8)])
        sq13_i5, _, _ = folded_square_trunc(Z6, 14, 15, 13, max_i=5, keep_half=False)

        c_4a = cubic_2piece_cheb(Z6, "4and_U")
        c_4p2 = cubic_2piece_cheb(Z6, "4and_pow2_U")
        c_3a = cubic_2piece_cheb(Z6, "3and_U")
        c_2a = cubic_2piece_cheb(Z6, "2and_U")
        c_4ip = cubic_2piece_cheb(Z6, "4and_intP")
        c_5a = cubic_2piece_cheb(Z6, "5and_exact_U")
        c_w10 = cubic_walsh_U(Z6, 10)

        # Group 1: L=6 full square + cheap cubic
        test_one("1a. L=6 S_D16h + 2p_4and_U", sq16h + c_4a)
        test_one("1b. L=6 S_D16h + 2p_4and_pow2_U", sq16h + c_4p2)
        test_one("1c. L=6 S_D16h + 2p_3and_U", sq16h + c_3a)
        test_one("1d. L=6 S_D16h + 2p_2and_U", sq16h + c_2a)
        test_one("1e. L=6 S_D16h + 2p_4and_intP", sq16h + c_4ip)
        test_one("1f. L=6 S_D16h + 2p_5and_exact_U", sq16h + c_5a)

        # Group 2: L=6 SHORTENED square (dropping h, dropping row 7, dropping B=maj, dropping row 6!)
        test_one("2a. L=6 S_D15(no-h) + 2p_4and_U", sq15 + c_4a)
        test_one("2b. L=6 S_D15(i<=6,no-h) + 2p_4and_U", sq15_i6 + c_4a)
        test_one("2c. L=6 S_D15(i<=5+(6,7)) + 2p_4and_U", sq15_k67 + c_4a)
        test_one("2d. L=6 S_D14(intP,0maj) + 2p_4and_U", sq14_i6 + c_4a)
        test_one("2e. L=6 S_D14(intP,0maj) + 2p_4and_intP", sq14_i6 + c_4ip)
        test_one("2f. L=6 S_D14(i<=5+(6,7),0maj) + 2p_4and_intP", sq14_k67 + c_4ip)
        test_one("2g. L=6 S_D14(i<=5,5r,0maj) + 2p_4and_intP", sq14_i5 + c_4ip)
        test_one("2h. L=6 S_D13(5r,P[0] free!) + 2p_4and_intP", sq13_i5 + c_4ip, force_step4=True)
        test_one("2i. L=6 S_D16h+2p_4and -> P[0] FREE (step4U!)", sq16h + c_4a, force_step4=True)
        test_one("2j. L=6 S_D15(i<=6)+2p_4and -> P[0] FREE!", sq15_i6 + c_4a, force_step4=True)
        test_one("2k. L=6 S_D14(0maj)+2p_4and -> P[0] FREE!", sq14_i6 + c_4a, force_step4=True)

        # Group 3: L=7 (B=13, 13-bit T, 4-bit high like fusion36!)
        T7 = p >> 7; Z7 = z_bits(T7, 13)
        sq7_16h, _, _ = folded_square_trunc(Z7, 13, 13, 16, keep_half=True)
        sq7_15, _, _ = folded_square_trunc(Z7, 13, 13, 15, keep_half=False)
        sq7_15_i6, _, _ = folded_square_trunc(Z7, 13, 13, 15, max_i=6, keep_half=False)
        sq7_14_i6, _, _ = folded_square_trunc(Z7, 13, 13, 14, max_i=6, keep_half=False)
        sq7_13_i5, _, _ = folded_square_trunc(Z7, 13, 13, 13, max_i=5, keep_half=False)
        c7_4a = cubic_2piece_cheb(Z7, "4and_U")
        c7_3a = cubic_2piece_cheb(Z7, "3and_U")
        c7_4ip = cubic_2piece_cheb(Z7, "4and_intP")
        c7_w10 = cubic_walsh_U(Z7, 10)
        test_one("3a. L=7 B=13 S_D16h + 2p_4and_U", sq7_16h + c7_4a)
        test_one("3b. L=7 B=13 S_D16h + 2p_3and_U", sq7_16h + c7_3a)
        test_one("3c. L=7 B=13 S_D15(no-h) + 2p_4and_U", sq7_15 + c7_4a)
        test_one("3d. L=7 B=13 S_D15(i<=6) + 2p_4and_U", sq7_15_i6 + c7_4a)
        test_one("3e. L=7 B=13 S_D14(0maj) + 2p_4and_intP", sq7_14_i6 + c7_4ip)
        test_one("3f. L=7 B=13 S_D16h+2p_4and -> P[0] FREE!", sq7_16h + c7_4a, force_step4=True)
        test_one("3g. L=7 B=13 S_D15(i<=6)+2p_4and -> P[0] FREE!", sq7_15_i6 + c7_4a, force_step4=True)
        test_one("3h. L=7 B=13 S_D15(no-h) + Walsh_s10 (0 AND!)", sq7_15 + c7_w10)

        # Group 4: L=8 (B=12, EXACT fusion36 T-width!)
        T8 = p >> 8; Z8 = z_bits(T8, 12)
        sq8_16h, _, _ = folded_square_trunc(Z8, 12, 11, 16, keep_half=True)
        sq8_15_i6, _, _ = folded_square_trunc(Z8, 12, 11, 15, max_i=6, keep_half=False)
        c8_4a = cubic_2piece_cheb(Z8, "4and_U")
        p7 = (p >> 7) & 1; p6 = (p >> 6) & 1
        m1_8 = 1 - (Z8[1] ^ Z8[2]); m2_8 = 1 - (Z8[1] ^ Z8[3]); sgn8 = 1 - 2 * Z8[1]
        cr8_1b = sgn8 * (2 * m1_8 + m2_8) * (2 * p7 - 1)  # pure 1-bit p7 cross
        test_one("4a. L=8 B=12 S_D16h + 2p_4and_U (NO cross)", sq8_16h + c8_4a)
        test_one("4b. L=8 B=12 S_D16h + 2p_4and + 1b_cross(p7)", sq8_16h + c8_4a + cr8_1b)
        test_one("4c. L=8 B=12 S_D15(i<=6) + 2p_4and + 1b_cross", sq8_15_i6 + c8_4a + cr8_1b)

    print(f"\nTotal screen v4 time: {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
