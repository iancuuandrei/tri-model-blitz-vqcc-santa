# SPDX-License-Identifier: Apache-2.0
"""Analyze DIV1 and DIV2 rounding bias & worst-case error on m=6,
and test zero-cost / cheaper DIV1/DIV2 rounding variants!"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import full_domain_verify as FD
import verify_final_champions as VFC
import test_tapered_a0 as A0

def div1_custom(Q, delta, mode="baseline"):
    """Explore cheap/0-T rounding choices in m=6, F1=5 DIV1."""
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
            if rsh < 0:  # j=6: sq_pos=-6, exact is B_full*2 + 0.5 + sj
                T_val = B_full << 1
                if mode == "baseline":
                    cin = sj
                elif mode == "j6_1":
                    cin = 1  # rounds 0.5->1, 1.5->1 (err +0.5/-0.5, mean 0! 0 ANDs? wait sj vs 1!)
                elif mode == "j6_1_j7_0":
                    cin = 1
                elif mode == "j6_1ms":
                    cin = 1 - sj  # 1 when s=0 (+0.5), 0 when s=1 (-1.5)
                elif mode == "j6_2s":
                    cin = 2 * sj  # 0 when s=0 (-0.5), 2 when s=1 (+0.5)
                else:
                    cin = sj
            elif rsh == 1:  # j=7: sq_pos=-8, exact is B_full/2 + (1+2sj)/8 = (B_full>>1) + 0.5*bj + 0.125 + 0.25*sj
                # Wait: bj = 1 - sj! So 0.5*(1-sj) + 0.125 + 0.25*sj = 0.625 - 0.25*sj!
                # When sj=0: frac = 0.625! When sj=1: frac = 0.375!
                # WAIT A SECOND!! Baseline used cin = sj (0 when sj=0 -> err -0.625; 1 when sj=1 -> err +0.625)!!
                # THAT IS BACKWARDS!! cin = 1 - sj = bj gives 1 when sj=0 (+0.375) and 0 when sj=1 (-0.375)!!
                T_val = B_full >> 1
                j_ref = j
                if mode in ("j7_bj", "j6_1_j7_bj", "j7_bj_adapt_fix"):
                    cin = bj
                elif mode == "j6_1_j7_0":
                    cin = 0
                elif mode == "j7_const1":
                    cin = 1
                else:
                    cin = sj
            else:  # j >= 8, rsh = 2*(j-7) + 1 = 3, 5, 7, ...
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                if mode == "j7_bj_adapt_fix":
                    if j <= rows - 2:
                        cin = np.where(sj == s[j_ref], d_m2, d_m1)
                    else:
                        cin = d_m1
                elif mode == "always_dm1":
                    cin = d_m1  # NO mux at all! Saves virtual bit!
                elif mode == "round_even_sym":
                    cin = np.where(sj == 1, d_m1, d_m2)
                elif mode == "adapt_opp":
                    if j <= rows - 2:
                        cin = np.where(sj != s[j_ref], d_m2, d_m1)
                    else:
                        cin = d_m1
                else:
                    if j <= rows - 2:
                        cin = np.where(sj == s[j_ref], d_m2, d_m1)
                    else:
                        cin = d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps

def div2_custom(Q, V_in, mode="baseline"):
    """Explore cheap/0-T rounding choices in m=6, F2=1 DIV2."""
    m = 6; K = 11; rows = 19; F = 1
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << F
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j
        sh_rel = sh + (F - 1)  # sh
        if sh_rel >= 0:
            T_val = d << (sh + F); cin = 0; ext = 0
        elif sh_rel == -1:  # sh=-1, d/2 = (d>>1) + 0.5 (since d is odd!). In V (scaled by 2): d!
            # Wait: d << (sh+F) = d << 0 = d!
            # In baseline tapered_odd_div: T_val = (d>>1)<<1 = d - 1, cin = sj << 1!
            # Exact is d = (d-1) + 1! Baseline drops bit 0 of V and uses cin = 2*sj (err = +1 when sj=1, -1 when sj=0)!
            T_val = (d >> 1) << 1
            cin = (1 - sj) << 1 if mode == "sh1_flip" else (sj << 1)
            ext = 0
        elif sh_rel == -2:  # sh=-2, exact in V is d/2 = (d>>1) + 0.5 = ((d>>2)<<1) + d[1] + 0.5!
            # Baseline uses T_val = (d>>2)<<1, cin = d[1]<<1 (adds 2*d[1] instead of d[1]+0.5 -> +0.5 if d1=1, -0.5 if d1=0)!
            T_val = (d >> 2) << 1
            cin = ((d >> 1) & 1) << 1
            ext = 0
        else:
            rsh = -(sh + F)
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            if mode == "always_dm1":
                cin = d_m1
            elif mode == "always_dm2":
                cin = d_m2
            elif mode == "flip_mux":
                cin = np.where(sj == 0, d_m1, d_m2)
            else:
                cin = np.where(sj == 1, d_m1, d_m2)
            ext = (s[j - 1] ^ (Q & 1)) if sh_rel == -3 else 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(2, m + 3 + sh + F)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps

def main():
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    # Dense probe including worst regions (small q=64..80 and full sweep)
    xs = np.unique(np.r_[np.arange(4, 2000), np.arange(4, 3133453, 17)]).astype(np.int64)
    k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=sn0)
    c = (2 * q + 1) * 8.0
    t_ex = (c - np.sqrt(n.astype(np.float64))) / c
    p_ex = (1 << 26) * t_ex
    d_int = 2 * q + 1

    print(f"Probe size: {len(xs)}")
    print("\n=== DIV1 ROUNDING MODES (m=6, F1=5) ===")
    for mode in ["baseline", "j6_1", "j7_bj", "j6_1_j7_bj", "j6_1_j7_0", "j7_const1", "j6_2s", "always_dm1", "adapt_opp", "round_even_sym"]:
        s1, _, w1 = div1_custom(q, dr, mode=mode)
        D = E.div2_dividend_m(s1, 18)
        P_from_D = D * 256.0 / d_int
        e1 = 2.0 * (P_from_D - p_ex)
        z2, _, w2 = div2_custom(q, D, mode="baseline")
        P = -(z2[1] << 19)
        for j in range(2, 21): P += (1 - z2[j]) << (20 - j)
        etot = 2.0 * (P - p_ex)
        print(f"  {mode:16s} | w1={w1:5d} w2={w2:3d} | D1_U:[{e1.min():+6.2f},{e1.max():+6.2f}] span={e1.max()-e1.min():5.2f} mu={e1.mean():+5.2f} | TOT_U:[{etot.min():+6.2f},{etot.max():+6.2f}] span={etot.max()-etot.min():5.2f} mu={etot.mean():+5.2f}")

    print("\n=== DIV2 ROUNDING MODES (on baseline DIV1) ===")
    s1, _, _ = div1_custom(q, dr, mode="baseline")
    D = E.div2_dividend_m(s1, 18)
    P_from_D = D * 256.0 / d_int
    for mode in ["baseline", "sh1_flip", "always_dm1", "always_dm2", "flip_mux"]:
        z2, _, w2 = div2_custom(q, D, mode=mode)
        P = -(z2[1] << 19)
        for j in range(2, 21): P += (1 - z2[j]) << (20 - j)
        e2 = 2.0 * (P - P_from_D)
        etot = 2.0 * (P - p_ex)
        print(f"  {mode:16s} | w2={w2:5d} | D2_U:[{e2.min():+6.2f},{e2.max():+6.2f}] span={e2.max()-e2.min():5.2f} mu={e2.mean():+5.2f} | TOT_U:[{etot.min():+6.2f},{etot.max():+6.2f}] span={etot.max()-etot.min():5.2f} mu={etot.mean():+5.2f}")

    # Also test D + 1 (just adding +1 bias to D before DIV2? No, wait: D is signed 19b!)
    # Check why DIV1 has mean -2.386! Inspect D_exact - D!
    D_ex = p_ex * d_int / 256.0
    print(f"\nD - D_ex: min={(D-D_ex).min():+6.3f}, max={(D-D_ex).max():+6.3f}, mean={(D-D_ex).mean():+6.3f}, std={(D-D_ex).std():.3f}")
    # Check D vs D_ex split by s1[1]..s1[7]:
    for bit_j in [1, 6, 7]:
        m0 = s1[bit_j] == 0
        print(f"  s1[{bit_j}]=0: mean(D-Dex)={(D[m0]-D_ex[m0]).mean():+6.3f} | s1[{bit_j}]=1: mean(D-Dex)={(D[~m0]-D_ex[~m0]).mean():+6.3f}")

if __name__ == "__main__":
    main()
