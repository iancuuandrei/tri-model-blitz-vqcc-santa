# SPDX-License-Identifier: Apache-2.0
"""Comprehensive screen v3:
1. Search best 0-Toffoli DIV1/DIV2 rounding tweaks (comparing against baseline p0.npy).
2. Screen ALL cheap zero-LUT P->U curve families with PROPER U[0] CNOT relaxation:
   - Truncated & sparse-row folded squares (L=6,7,8; D=13..16; max_i=5,6,7)
   - Bit-dropped even-in-P (step 2 in P = step 4 in U, P[0] untouched!)
   - Exact integer 2-piece m1 cubic (3-4 ANDs), 1-piece Chebyshev (0 ANDs),
     improved U-unit Walsh cubic (0 ANDs), compact 5-bit/6-bit binomial cubic
   - Nonuniform splits L=7,8,9,10,12 with tiny cross-terms
Tests EVERY family on BOTH baseline p0.npy (0 front-end changes!) AND best 0-T DIV1 tweak!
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

def div1_param(Q, delta, j6_mode="s", j7_mode="s", tail_mode="adapt"):
    """Parameterized m=6, F1=5 DIV1 exploring cheap/0-T rounding choices."""
    m = 6; F1 = 5; rows = 18
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        sh_lin = 9 - 2 * j + F1
        if sq_pos >= -F1:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh < 0:  # j=6: exact is B_full*2 + 0.5 + sj
                T_val = B_full << 1
                if j6_mode == "s": cin = sj
                elif j6_mode == "1": cin = 1
                elif j6_mode == "2s": cin = 2 * sj
                elif j6_mode == "1+s": cin = 1 + sj  # 1 when s=0 (+0.5), 2 when s=1 (+0.5) -> +0.5 on T_val!
                elif j6_mode == "0": cin = 0
                else: raise ValueError(j6_mode)
            elif rsh == 1:  # j=7
                T_val = B_full >> 1
                j_ref = j
                if j7_mode == "s": cin = sj
                elif j7_mode == "1": cin = 1
                elif j7_mode == "0": cin = 0
                elif j7_mode == "1-s": cin = bj
                else: raise ValueError(j7_mode)
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                if tail_mode == "adapt":
                    cin = np.where(sj == s[j_ref], d_m2, d_m1) if j <= rows - 2 else d_m1
                elif tail_mode == "adapt_all":
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                elif tail_mode == "adapt_j17":
                    cin = np.where(sj == s[j_ref], d_m2, d_m1) if j <= rows - 1 else d_m1
                elif tail_mode == "sym_s":
                    cin = np.where(sj == 1, d_m1, d_m2)
                elif tail_mode == "dm1":
                    cin = d_m1
                else: raise ValueError(tail_mode)
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps

def div2_std(Q, V_in, F=1):
    import test_tapered_a0 as A0
    return A0.tapered_odd_div(Q, V_in, 6, K=11, rows=19, F=F)

def cubic_2piece_int(Z, variant="4and_P"):
    """EXPLICIT INTEGER ZERO-LUT 2-PIECE QUADRATIC CUBIC (using m1..m5)!
    m_k = 1 - (Z[1] ^ Z[k+1]) for k=1..6 (folded magnitude bits; 0 Toffolis via CNOT from Z[1]!).
    sgn = 1 - 2*Z[1].
    """
    z1 = Z[1]
    sgn = 1 - 2 * z1
    m1 = 1 - (z1 ^ Z[2])
    m2 = 1 - (z1 ^ Z[3])
    m3 = 1 - (z1 ^ Z[4])
    m4 = 1 - (z1 ^ Z[5])
    m5 = 1 - (z1 ^ Z[6])
    m6 = 1 - (z1 ^ Z[7])
    if variant == "4and_U":
        # Returns exact U-unit integer!
        # v = (16*m2 + 8*m3 + 4*m4 + 2*m5 + m6 + 0.5) / 32
        # On m1=0: 8*v^2 - 0.59:
        #   v^2 = 0.25*m2 + 0.0625*m3 + 0.25*(m2&m3) + 0.125*(m2&m4) + 0.0625*(m2&m5 + m3&m4) + ...
        #   8*v^2 = 2*m2 + 0.5*m3 + 2*(m2&m3) + (m2&m4) + 0.5*(m2&m5 + m3&m4)
        # On m1=1: 7.41 + 24*v + 32*v^2:
        #   24*v = 12*m2 + 6*m3 + 3*m4 + 1.5*m5 + 0.75*m6 + 0.375
        #   32*v^2 = 8*m2 + 2*m3 + 0.5*m4 + 8*(m2&m3) + 4*(m2&m4) + 2*(m2&m5) + 2*(m3&m4) + (m2&m6 + m3&m5)
        #   Sum on m1=1: 7.8 + 20*m2 + 8*m3 + 3.5*m4 + 1.5*m5 + 0.75*m6 + 8*(m2&m3) + 4*(m2&m4) + 2*(m2&m5) + 2*(m3&m4) + ...
        # Look! Let q2 = 2*m2 + 2*(m2&m3) + (m2&m4)  (ONLY 2 ANDs: a=m2&m3, b=m2&m4! Wait: + m2&m5, m3&m4 = 4 ANDs!)
        # Actually, let q_quad = 4*m2 + m3 + 4*(m2&m3) + 2*(m2&m4) + (m2&m5) + (m3&m4)  (4 ANDs: range 0..13!)
        # Check: 2*q_quad = 8*m2 + 2*m3 + 8*(m2&m3) + 4*(m2&m4) + 2*(m2&m5) + 2*(m3&m4) = EXACT 32*v^2 (to +-0.5 ULP!)
        # AND (q_quad >> 1) = 2*m2 + 2*(m2&m3) + (m2&m4) + ... = EXACT 8*v^2 (to +-0.5 ULP!)!!
        # WAIT A SECOND!! BOTH m1=0 AND m1=1 SHARE THE *EXACT SAME* 4-AND QUADRATIC q_quad!!
        a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4
        q_quad = 4 * m2 + m3 + 4 * a + 2 * b + cc + dd  # 0..13
        # On m1=0: mag = (q_quad >> 1)
        # On m1=1: mag = 8 + 12*m2 + 6*m3 + 3*m4 + 2*m5 + m6 + 2*q_quad  (capped or exact!)
        mag = np.where(m1 == 1, 8 + 12 * m2 + 6 * m3 + 3 * m4 + 2 * m5 + m6 + 2 * q_quad, (q_quad >> 1))
        # Quartic: +1 when m1=1 and m2=1 (m1 & m2 -> wait, 0.5*x^4 is 0.5 at edge, in U it's 0 or 1)
        c4 = m1 & m2  # wait: only 0.5 at x=1 -> actually (m1 & m2 & m3)? Let's omit or use 0
        return np.minimum(sgn * mag, 60)
    elif variant == "2and_U":
        # ONLY 2 ANDs total: a = m2 & m3, b = m2 & m4!
        a = m2 & m3; b = m2 & m4
        q_small = 2 * m2 + 2 * a + b  # 0..5, approximates 8*v^2!
        # On m1=1: 8 + 12*m2 + 6*m3 + 4*m4 + 2*m5 + m6 + 4*q_small + 2*m3
        # Wait: 4*q_small = 8*m2 + 8*(m2&m3) + 4*(m2&m4); add 2*m3 + 2*(m3&m4)? Without m3&m4/m2&m5 max err ~2 ULP!
        mag = np.where(m1 == 1, 8 + 20 * m2 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + 8 * a + 4 * b, q_small)
        return np.minimum(sgn * mag, 60)
    elif variant == "3and_U":
        # 3 ANDs: a=m2&m3, b=m2&m4, c=m3&m4 (or m2&m5)
        a = m2 & m3; b = m2 & m4; cc = m2 & m5
        q_small = 2 * m2 + 2 * a + b
        mag = np.where(m1 == 1, 8 + 20 * m2 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + 8 * a + 4 * b + 2 * cc, q_small)
        return np.minimum(sgn * mag, 60)
    elif variant == "4and_intP":
        # Returns EVEN U (i.e. integer in P!) using 4 ANDs:
        a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4
        q_quad = 4 * m2 + m3 + 4 * a + 2 * b + cc + dd
        # In P units (half of U):
        # m1=0: q_quad >> 2 (0..3 in P = 0..6 in U)
        # m1=1: 4 + 6*m2 + 3*m3 + 2*m4 + m5 + q_quad (in P!)
        mag_p = np.where(m1 == 1, 4 + 6 * m2 + 3 * m3 + 2 * m4 + m5 + q_quad, (q_quad + 1) >> 2)
        return np.minimum(2 * sgn * mag_p, 60)
    elif variant == "5and_exact_U":
        # 5 ANDs: a=m2&m3, b=m2&m4, c=m2&m5, d=m3&m4, e=m3&m5 (or m2&m6) -> < 0.7 ULP!
        a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4; ee = m2 & m6
        q_quad = 4 * m2 + m3 + 4 * a + 2 * b + cc + dd
        mag = np.where(m1 == 1, 8 + 12 * m2 + 6 * m3 + 3 * m4 + 2 * m5 + m6 + 2 * q_quad + ee, (q_quad + 1) >> 1)
        return np.minimum(sgn * mag, 60)
    raise ValueError(variant)

def cubic_walsh_U(Z, max_s=9):
    """Walsh-Hadamard cubic with INTEGER U weights (not forced even!). ZERO AND gates!"""
    # Exact U weights for b in {0,1} (from 1-2*b = +1 - 2*b):
    # Linear Z[k]: -128*(2^-k - 2*2^(-3k)) -> k=1:-32, k=2:-28, k=3:-15.5, k=4:-7.94, k=5:-4, k=6:-2, k=7:-1
    # Triples (i,j,k): -768*2^(-(i+j+k)) = -3*2^(8-s):
    #   s=6: -12  (123)
    #   s=7: -6   (124)
    #   s=8: -3   (125, 134)
    #   s=9: -1.5 (126, 135, 234)
    #   s=10: -0.75 (127, 136, 145, 235)
    z = Z
    acc = -(32*z[1] + 28*z[2] + 16*z[3] + 8*z[4] + 4*z[5] + 2*z[6] + z[7])
    acc -= 12*(z[1]^z[2]^z[3]) + 6*(z[1]^z[2]^z[4])
    acc -= 3*(z[1]^z[2]^z[5]) + 3*(z[1]^z[3]^z[4])
    const = 91 + 12 + 6 + 6
    if max_s >= 9:
        acc -= 2*(z[1]^z[2]^z[6]) + 2*(z[1]^z[3]^z[5]) + 1*(z[2]^z[3]^z[4])
        const += 5
    if max_s >= 10:
        acc -= (z[1]^z[2]^z[7]) + (z[1]^z[3]^z[6]) + (z[1]^z[4]^z[5]) + (z[2]^z[3]^z[5])
        const += 4
    return np.minimum((const // 2) + acc, 60)

def cubic_cheb1_zero_and(Z):
    """Chebyshev 1-piece signed quadratic expressed PURELY in ZERO-AND XORs (Z_j and Z_1^Z_i^Z_j)!
    c_cheb1(t) = 2^27 * s * (1.5*d*u^2 - (9/16)*d^2*u + (1/32)*d^3)
    Note: u^2 = (2T+1)^2 / 2^28 -> 2^27 * 1.5*d * u^2 = 95.26 * (1 - sum_{i<j} (Z_i^Z_j) * 2^(4-i-j))?
    Wait: 1.5 * (1/129) * 8192 = 95.256 in U!
    And s*(2^27*u^2) = s*4096 - sum_{1<=i<j} (1 - 2*(Z_1^Z_i^Z_j)) * ...!
    Let's write directly in terms of s = 1 - 2*Z[1] and top-5-bit square S5(T)!
    In fact, (Z_1^Z_i^Z_j) for 2<=i<j and Z_j for i=1 are ALL 0-AND!
    Compute exact integer weights in U for 96 * s * (x^2) - 36 * x + 2 * s:
    Wait: x = sum_{k=1}^7 (1-2*Z_k) 2^-k.
      x^2 = sum_k 2^(-2k) + 2 sum_{i<j} 2^(-(i+j)) x_i x_j
      s*x^2 = (1/3)*x_1 + 2 sum_{j=2}^7 2^(-(1+j)) x_j + 2 sum_{2<=i<j} 2^(-(i+j)) x_1 x_i x_j
    Multiply by 96 and subtract 36*x and add 2*s:
      coeff of x_1: 96/3 - 36*(1/2) + 2 = 32 - 18 + 2 = +16! (weight -32*Z_1!)
      coeff of x_j (j>=2): (96 - 36) * 2^(-j) = 60 * 2^(-j)!
        j=2: 15 (-30*Z_2), j=3: 7.5 (-15*Z_3), j=4: 3.75 (-7.5*Z_4), j=5: 1.875 (-4*Z_5), j=6: 0.94 (-2*Z_6), j=7: 0.47 (-1*Z_7)
      coeff of x_1*x_i*x_j (2<=i<j): 192 * 2^(-(i+j))!
        i+j=5 (2,3): 6 (-12*t123)
        i+j=6 (2,4): 3 (-6*t124)
        i+j=7 (2,5),(3,4): 1.5 (-3*t125, -3*t134)
        i+j=8 (2,6),(3,5): 0.75 (-1.5 -> -2*t126, -1*t135)
        i+j=9 (2,7),(3,6),(4,5): 0.375 (-1 each!)
    WHOA!! Notice that's ALMOST IDENTICAL to exact Walsh cubic EXCEPT ZERO (2,3,4) term!!
    Let's check exact Cheb1 with integer U weights!
    """
    z = Z
    acc = -(32*z[1] + 30*z[2] + 15*z[3] + 8*z[4] + 4*z[5] + 2*z[6] + z[7])
    acc -= 12*(z[1]^z[2]^z[3]) + 6*(z[1]^z[2]^z[4])
    acc -= 3*(z[1]^z[2]^z[5]) + 3*(z[1]^z[3]^z[4])
    acc -= 2*(z[1]^z[2]^z[6]) + 1*(z[1]^z[3]^z[5])
    acc -= (z[1]^z[2]^z[7]) + (z[1]^z[3]^z[6]) + (z[1]^z[4]^z[5])
    const = 92 + 12 + 6 + 6 + 3 + 3
    return np.minimum((const // 2) + acc, 60)

def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    base_delta = specs[0]["lp"]["delta"]

    # Build hard 104k probe indices:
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
    f_ex = u_ex - 2.0 * ((1 << 26) * t_all[idx])

    # PART 0: Check DIV1 rounding sweep on probe!
    print("=== PART 0: DIV1 0-T ROUNDING SWEEP ON 104k PROBE ===")
    kp, np_, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=sn0)
    assert np.array_equal(qp, q) and np.array_equal(kp, k)
    p_variants = {"p0_base": p_all[idx]}
    for nm, j6, j7, tm in [
        ("j6_1", "1", "s", "adapt"),
        ("j6_2s", "2s", "s", "adapt"),
        ("j6_1+s", "1+s", "s", "adapt"),
        ("j6_1_all", "1", "s", "adapt_all"),
        ("j6_2s_all", "2s", "s", "adapt_all"),
        ("j6_1_j17", "1", "s", "adapt_j17"),
        ("j6_1+s_all", "1+s", "s", "adapt_all"),
    ]:
        s1, _, w1 = div1_param(qp, drp, j6, j7, tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_std(qp, D, F=1)
        P_v = -(z2[1] << 19)
        for jj in range(2, 21): P_v += (1 - z2[jj]) << (20 - jj)
        P_v ^= np.where(kp <= 7, 0, kp - 7)
        dp2_v = 2.0 * (P_v[xs_p >= 4] - (1 << 26) * t_all[idx[xs_p >= 4]])
        print(f"  {nm:12s} | w1={w1:3d} w2={w2:3d} | 2(P-Pex)=[{dp2_v.min():+6.2f},{dp2_v.max():+6.2f}] span={np.ptp(dp2_v):5.2f} mu={dp2_v.mean():+5.2f} std={dp2_v.std():.3f}")
        if w1 == 0 and w2 == 0 and nm in ("j6_1", "j6_2s", "j6_1+s"):
            p_variants[nm] = P_v

    # Check pure cubic accuracy of our NEW integer formulas on grid:
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    leg = np.abs(tf) <= 1.0 / 128.5
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
    Zg = z_bits(t_grid, 14)
    print("\n=== NEW ZERO-LUT INTEGER CUBIC ACCURACY ON LEGAL GRID ===")
    for nm, val in [
        ("binom7_cap60 (ref)", np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)),
        ("2piece_5and_exact_U", cubic_2piece_int(Zg, "5and_exact_U")),
        ("2piece_4and_U", cubic_2piece_int(Zg, "4and_U")),
        ("2piece_3and_U", cubic_2piece_int(Zg, "3and_U")),
        ("2piece_2and_U", cubic_2piece_int(Zg, "2and_U")),
        ("2piece_4and_intP", cubic_2piece_int(Zg, "4and_intP")),
        ("Walsh_U_s9 (0 AND!)", cubic_walsh_U(Zg, 9)),
        ("Walsh_U_s10 (0 AND!)", cubic_walsh_U(Zg, 10)),
        ("Cheb1_0and_U (0 AND!)", cubic_cheb1_zero_and(Zg)),
    ]:
        e = val[leg] - c34_ex[leg]
        print(f"  {nm:24s} | err=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):5.2f} std={e.std():.3f}")

    # Now screen candidates on BOTH p0_base AND j6_1 AND j6_2s!
    for pv_name in ["p0_base", "j6_1", "j6_2s"]:
        if pv_name not in p_variants:
            continue
        p = p_variants[pv_name]
        print("\n" + "=" * 120)
        print(f"=== CURVE SCREEN ON [{pv_name}] (104k hard probe, exact U[0] CNOT relaxation) ===")
        print(f"{'Candidate':46s} | ub | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
        print("-" * 120)

        # Compute optimal shift relative to actual (u_ex - 2*p)!
        f_needed = u_ex - 2.0 * p

        def test_one(name, f_raw, ubs=None):
            est = int(round(float(np.median(f_needed - f_raw))))
            if ubs is None:
                ubs = list(range(est - 2, est + 4))
            best = (-1e18, None)
            for ub in ubs:
                fe = (f_raw + ub) & ~1
                mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
                if mr > best[0]:
                    best = (mr, (ub, mf, mr, mi))
            ub, mf, mr, mi = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{name:46s} | {ub:+2d} | {mf:12.0f} | {mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)

        T6 = p >> 6; Z6 = z_bits(T6, 14)
        sq16h, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
        sq15, _, _ = folded_square_trunc(Z6, 14, 15, 15, keep_half=False)
        sq15_i6, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=6, keep_half=False)
        sq15_i5, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=5, keep_half=False)
        sq14_i6, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False)
        sq14_i5, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=5, keep_half=False)
        # Drop ONLY (6,8),(6,9),(7,8) (keep (6,7) weight 4 in U!) -> 5 rows + 1 pair!
        sq15_keep67, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=7, keep_half=False, custom_drop=[(6,8),(6,9),(7,8)])
        # Drop ONLY i+j=16 and (7,8) (6 rows, 6 terms in B instead of 7+6h!)
        sq16_no78, _, _ = folded_square_trunc(Z6, 14, 15, 16, max_i=6, keep_half=True)

        c_b7 = np.minimum(binom_cubic_a1_m6_7bit(T6, 6), 60)
        c_5a = cubic_2piece_int(Z6, "5and_exact_U")
        c_4a = cubic_2piece_int(Z6, "4and_U")
        c_3a = cubic_2piece_int(Z6, "3and_U")
        c_2a = cubic_2piece_int(Z6, "2and_U")
        c_4p = cubic_2piece_int(Z6, "4and_intP")
        c_w9 = cubic_walsh_U(Z6, 9)
        c_w10 = cubic_walsh_U(Z6, 10)
        c_ch1 = cubic_cheb1_zero_and(Z6)

        # Exact f(P) step-2 in P (step-4 in U, P[0] untouched!)
        tp = p.astype(np.float64) / float(1 << 26)
        f_ex_p = (1 << 27) * (tp * tp) / (1.0 - tp)
        test_one("0. ORACLE exact_f(P) step2_in_P (P[0] free!)", np.rint(f_ex_p / 4.0).astype(np.int64) * 4)

        test_one("1. BASELINE: S_D16h + binom7_cap60", sq16h + c_b7)
        test_one("2. S_D16h + 2piece_5and_U", sq16h + c_5a)
        test_one("3. S_D16h + 2piece_4and_U", sq16h + c_4a)
        test_one("4. S_D16h + 2piece_3and_U", sq16h + c_3a)
        test_one("5. S_D16h + 2piece_2and_U", sq16h + c_2a)
        test_one("6. S_D16h + 2piece_4and_intP", sq16h + c_4p)
        test_one("7. S_D16h + Walsh_U_s9 (0 AND!)", sq16h + c_w9)
        test_one("8. S_D16h + Walsh_U_s10 (0 AND!)", sq16h + c_w10)
        test_one("9. S_D16h + Cheb1_0and_U (0 AND!)", sq16h + c_ch1)

        test_one("10. S_D16h(i<=6) + 2piece_4and_U", sq16_no78 + c_4a)
        test_one("11. S_D15(no-h) + 2piece_4and_U", sq15 + c_4a)
        test_one("12. S_D15(i<=6,no-h) + 2piece_4and_U", sq15_i6 + c_4a)
        test_one("13. S_D15(i<=5+(6,7)) + 2piece_4and_U", sq15_keep67 + c_4a)
        test_one("14. S_D14(intP,0maj) + 2piece_4and_U", sq14_i6 + c_4a)
        test_one("15. S_D14(intP,0maj) + 2piece_4and_intP", sq14_i6 + c_4p)
        test_one("16. S_D14(intP,0maj) + Walsh_U_s10 (0 AND)", sq14_i6 + c_w10)
        test_one("17. S_D14(i<=5, 5r!) + 2piece_4and_U", sq14_i5 + c_4a)

        # L=7 (B=13) and L=8 (B=12):
        T7 = p >> 7; Z7 = z_bits(T7, 13)
        sq7_16h, _, _ = folded_square_trunc(Z7, 13, 13, 16, keep_half=True)
        sq7_15, _, _ = folded_square_trunc(Z7, 13, 13, 15, keep_half=False)
        sq7_15_i6, _, _ = folded_square_trunc(Z7, 13, 13, 15, max_i=6, keep_half=False)
        sq7_14_i6, _, _ = folded_square_trunc(Z7, 13, 13, 14, max_i=6, keep_half=False)
        c7_4a = cubic_2piece_int(Z7, "4and_U")
        c7_w10 = cubic_walsh_U(Z7, 10)
        test_one("18. L=7 B=13 S_D16h + 2piece_4and_U", sq7_16h + c7_4a)
        test_one("19. L=7 B=13 S_D15(no-h) + 2piece_4and_U", sq7_15 + c7_4a)
        test_one("20. L=7 B=13 S_D15(i<=6) + 2piece_4and_U", sq7_15_i6 + c7_4a)
        test_one("21. L=7 B=13 S_D14(0maj) + 2piece_4and_U", sq7_14_i6 + c7_4a)
        test_one("22. L=7 B=13 S_D16h + Walsh_U_s10 (0 AND)", sq7_16h + c7_w10)

        # L=7 + 1-bit cross-term on P[6] (1 single bit!):
        # 4*t*32*(2*p6-1) = 128*t*(2*p6-1). When m1=1 (|t| in [1/256, 1/128]), ~ 0.75*sgn*(2*p6-1) -> +-1 ULP!
        p6 = (p >> 6) & 1
        m1_7 = 1 - (Z7[1] ^ Z7[2]); sgn7 = 1 - 2 * Z7[1]
        cross_p6 = sgn7 * m1_7 * (2 * p6 - 1)  # in {-1, 0, +1}!
        test_one("23. L=7 S_D15(no-h) + 2p4a + 1b_cross(p6)", sq7_15 + c7_4a + cross_p6)
        test_one("24. L=7 S_D14(0maj) + 2p4a + 1b_cross(p6)", sq7_14_i6 + c7_4a + cross_p6)

        # L=8 (B=12) + 2-bit cross-term on P[7], P[6]:
        T8 = p >> 8; Z8 = z_bits(T8, 12)
        sq8_15, _, _ = folded_square_trunc(Z8, 12, 11, 15, max_i=6, keep_half=False)
        c8_4a = cubic_2piece_int(Z8, "4and_U")
        p7 = (p >> 7) & 1
        m1_8 = 1 - (Z8[1] ^ Z8[2]); m2_8 = 1 - (Z8[1] ^ Z8[3]); sgn8 = 1 - 2 * Z8[1]
        # 4*t*(64*(2p7-1)+32*(2p6-1)) = sgn*( (m1 + 0.5*m2 + 0.25)*(2*(2p7-1) + (2p6-1)) )
        cr8 = np.rint(sgn8 * (m1_8 + 0.5 * m2_8 + 0.25) * (2 * (2 * p7 - 1) + (2 * p6 - 1))).astype(np.int64)
        test_one("25. L=8 S_D15(i<=6) + 2p4a + 2b_cross", sq8_15 + c8_4a + cr8)

    print(f"\nTotal screen v3 time: {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
