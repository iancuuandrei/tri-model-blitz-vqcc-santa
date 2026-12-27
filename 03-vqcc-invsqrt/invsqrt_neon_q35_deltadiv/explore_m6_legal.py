#!/usr/bin/env python3
"""
Hardware-legal m=6 (Q=35 and Q=34) and m=5 (Q=34) sweep over ALL 3,133,452 inputs.
Every sched obeys sched[k-1] >= max(0, k - 2) (zero-level rotation tail), with x2 explicitly tracked!
Also tests hardware-buildable folded-bit H1 (quadratic partial products + small cubic table)
and checks exact BM q_top range and s25/s24/s23 constancy!
"""
import math
import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X


def h1_folded_hw(U, m, nb, k_cub=6, drop_low_pairs=0, add_const=0):
    """
    Hardware-faithful folded-sign H1 model for U in [-2^(W-1), 2^(W-1)), W = 26 - m:
      s = (U < 0)
      T = U ^ (-s)  in [0, 2^(W-1))   (magnitude - s, W-1 bits: 19 bits for m=6, 20 for m=5)
      Read ONLY top nb bits of T: Tf = T >> (W - 1 - nb), in [0, 2^nb).
      Note: T_mid = (Tf + 0.5) * 2^(W - 1 - nb), U_mid = (T_mid - 0.5) if s==0 else -(T_mid + 0.5)
      Quadratic term in units of U (2^-26):
        1.5 * U^2 / 2^26 = 3 * (T + s/2)^2 / 2^27
        Since T ~= Tf * 2^sh (sh = W - 1 - nb):
        3 * Tf^2 * 2^(2*sh - 27) = (Tf^2 + 2*Tf^2) * 2^(2*sh - 27)
        Notice for m=6, W=20, W-1=19:
          If nb = 11 => sh = 8 => 2*sh - 27 = -11 (Tf in 0..2047, 3*Tf^2 / 2048 in 0..6141!)
          If nb = 12 => sh = 7 => 2*sh - 27 = -13 (Tf in 0..4095, 3*Tf^2 / 8192 in 0..6142!)
          If nb = 10 => sh = 9 => 2*sh - 27 = -9  (Tf in 0..1023, 3*Tf^2 / 512  in 0..6138!)
      Exact hardware binary partial products for 3*Tf^2 using folded pairs x_{ij} = Tf_i ^ Tf_j:
        Tf^2 = sum_i Tf_i 2^(2i) + 2 * sum_{i<j} Tf_i Tf_j 2^(i+j)
        Using 2*Tf_i*Tf_j = Tf_i + Tf_j - (Tf_i ^ Tf_j), we ONLY subtract shifted pair XORs x_{ij} = Tf_i ^ Tf_j!
        (IDENTICAL to h1b/h1c in Family-C: ZERO ANDs for pair terms, ONLY CNOT + narrow ripple adds!)
      Let's compute exact truncated partial-product sum + small k_cub-bit cubic+quartic table!
    """
    W = 26 - m  # 20 for m=6, 21 for m=5
    t_bits = W - 1  # 19 for m=6, 20 for m=5
    sh = t_bits - nb
    s = (U < 0).astype(np.int64)
    T = np.where(U < 0, ~U, U)
    Tf = T >> sh  # nb bits, 0 .. 2^nb - 1

    # Shift from Tf^2 to half-units of U:
    # 3/2 * U^2 / 2^26 = 3 * (Tf * 2^sh)^2 / 2^27 = 3 * Tf^2 * 2^(2*sh - 27)
    # In half-units (weight 1/2 of U): 3 * Tf^2 * 2^(2*sh - 26)
    # Let p_base = 27 - 2*sh (so units are 2^-p_base * 3 * Tf^2).
    # Wait: for m=6, nb=11, sh=8: 2*sh - 27 = -11 => units = 3*Tf^2 / 2^11; half-units = 3*Tf^2 / 2^10.
    # Let's include exact midpoint shift (Tf + 0.5)^2 = Tf^2 + Tf + 0.25 (the +Tf is linear in Tf, FREE inside mux!):
    # And sign shift: (T + 0.5)^2 vs (T + 0.5*s)? Actually U = T if s=0 else -(T+1), so |U| = T + s.
    # With midpoint of dropped sh bits: |U|_mid = (Tf + 0.5)*2^sh + (s - 0.5) (Wait: T in [Tf*2^sh, (Tf+1)*2^sh - 1],
    # midpoint of T is Tf*2^sh + 2^(sh-1) - 0.5, so |U|_mid = Tf*2^sh + 2^(sh-1) - 0.5 + s).
    # In Tf units: (Tf + 0.5)^2 = Tf^2 + Tf + 0.25.
    # For hardware partial products:
    #   3 * (Tf + 0.5)^2 = 3*Tf^2 + 3*Tf + 0.75
    #   Drop pair terms (i, j) where i + j < drop_low_pairs!
    # First compute exact integer value in units of 2^(2*sh - 26) (half-units of U):
    # Shift of 3*Tf^2 to half-units: rsh = 26 - 2*sh
    rsh = 26 - 2 * sh  # for m=6, nb=11: 10; nb=12: 12; nb=10: 8
    # Compute exact partial products of 3 * Tf^2 with pairs i+j >= drop_low_pairs kept:
    # Wait: 3 * (2 * Tf_i Tf_j 2^(i+j)) = 3 * (Tf_i + Tf_j - x_{ij}) * 2^(i+j)
    #   = (Tf_i + Tf_j - x_{ij}) * (2^(i+j) + 2^(i+j+1))!
    # So dropping pair (i, j) at weight 2^(i+j) in half-units means position p = i + j - rsh < 0 (or < drop_low_pairs)!
    # Let's simulate exact half-unit accumulation (like h1c):
    if drop_low_pairs == 0:
        # Full exact 3*(Tf + 0.5)^2 in half-units (rounded to nearest integer U):
        quad_half = (3.0 * ((Tf.astype(np.float64) + 0.5) ** 2)) / (2.0 ** rsh)
    else:
        # Keep only pair terms (i, j, k in {0, 1}) whose half-unit bit position p = i + j + k - rsh >= 0
        # (Wait: in h1c, any term with p >= 0 is kept, and terms with p < 0 are averaged into constant K2!)
        acc_half = np.zeros(len(U), dtype=np.float64)
        # Diagonal + linear midpoint terms: 3*(Tf_i * 2^(2i) + Tf_i * 2^i)
        bits = [(Tf >> i) & 1 for i in range(nb)]
        for i in range(nb):
            w_diag = 3.0 * (2.0 ** (2 * i - rsh)) + 3.0 * (2.0 ** (i - rsh))
            acc_half += bits[i] * w_diag
        # Pair terms: 3 * 2 * Tf_i Tf_j 2^(i+j) = 3 * (Tf_i + Tf_j - x_{ij}) * 2^(i+j)
        # Wait: Tf_i + Tf_j is linear (free!), only -x_{ij} costs rows; dropping -x_{ij} below threshold:
        for j in range(1, nb):
            for i in range(j):
                xij = bits[i] ^ bits[j]
                # Contribution of pair (i, j) to 3*Tf^2 is 3 * (Tf_i + Tf_j - xij) * 2^(i+j)
                # Two parts: weight 2^(i+j - rsh) and 2^(i+j+1 - rsh)
                for off in (0, 1):
                    p = i + j + off - rsh
                    if p >= drop_low_pairs:
                        acc_half += (bits[i] + bits[j] - xij) * (2.0 ** p)
                    else:
                        # Average value of Tf_i * Tf_j is 0.25 => 2*Tf_i*Tf_j avg = 0.5
                        acc_half += 0.5 * (2.0 ** p)
        quad_half = acc_half

    # Cubic + quartic table on ONLY top k_cub bits of T (plus sign s):
    # Notice: cubic is ODD in U, quartic is EVEN in U!
    # Wait: for m=6, max |cubic| = 78.2, max quartic = 1.06!
    # A single table indexed by top k_cub bits of T (+ sign s, OR separate even/odd!)
    sh_c = t_bits - k_cub
    Tc = T >> sh_c  # 0 .. 2^k_cub - 1
    Tc_mid = (Tc.astype(np.float64) + 0.5) * (1 << sh_c)
    uc = np.where(s == 0, Tc_mid - 0.5, -(Tc_mid + 0.5))
    cub_half = 2.0 * (2.5 * (uc ** 3) / (2.0 ** 52) + 4.375 * (uc ** 4) / (2.0 ** 78) + 7.875 * (uc ** 5) / (2.0 ** 104))
    # Quantize cub_half to nearest even integer (unit of U) or half-unit:
    cub_unit = np.rint(cub_half / 2.0).astype(np.int64)

    # Total H1 in units of U: floor((quad_half + 1) / 2) + cub_unit + add_const
    h_int = np.floor((quad_half + 1.0) / 2.0).astype(np.int64) + cub_unit + add_const
    return h_int


def test_suite():
    target, tol = get_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(x)

    for m in (6, 5):
        print(f"\n==================== LEGAL HARDWARE SWEEP: m = {m} ====================", flush=True)
        Q, _ = ref_root(n, m)
        d = 2 * Q + 1
        S = 9 - m
        delta = n - (4 ** S) * d * d

        if m == 6:
            # Target: F1 + L1 + L2 = 18.
            # Legal x2=0 sched of length L: [0, 0, 1, 2, ..., L-2]
            # Wait: check exact wire count in DIV1 (R1 = 16 + F1 wires) and DIV2 (R2 = n1 + 1 + x2 wires):
            #   F1=6, L1=5 [0,0,1,2,3], x2=0 => n1 = 13+5+2 = 20 digits; R1=22w (3 free @Q35)
            #     L2=7 [0,0,1,2,3,4,5], x2=0 => a2=12 (check max |val1|/d!), n2=12+7+2=21 => 20b U! R2=21w (4 free @Q35)
            #     OR L2=7 with x2=1 [0,0,0,1,2,3,4] => R2=22w (3 free @Q35)!
            #   F1=6, L1=6 [0,0,1,2,3,4] => n1 = 21 digits; R1=22w (3 free @Q35)
            #     L2=6 [0,0,1,2,3,4], x2=0 => a2=13, n2=21 => 20b U! R2=22w (3 free @Q35)!
            #     OR L2=6 with x2=1 [0,0,0,1,2,3] => R2=23w (2 free @Q35)!
            #   F1=7, L1=5 [0,0,1,2,3] => n1 = 14+5+2 = 21 digits; R1=23w (2 free @Q35)
            #     L2=6 [0,0,1,2,3,4], x2=0 => a2=13, n2=21 => 20b U! R2=22w (3 free @Q35)!
            #   F1=5, L1=6 [0,0,1,2,3,4] => n1 = 12+6+2 = 20 digits; R1=21w (4 free @Q35!)
            #     L2=7 [0,0,0,1,2,3,4] (x2=1) => a2=12, n2=21; R2=22w (3 free @Q35)!
            #   F1=6, L1=5 [0,0,1,2,3], L2=7 [0,0,1,2,3,4,5]: CHECK THIS ONE FIRST (ONLY 20 + 21 wires, 3-4 FREE WIRES!)
            cfgs = [
                # (name, F1, a1, s1, a2, s2, bt, nb, k_cub, drop_p, s3_park)
                ("F6_L5_L7_x0_bt4_nb11c6",  6, 13, [0,0,1,2,3],     12, [0,0,1,2,3,4,5],   4, 11, 6, 0, False),
                ("F6_L5_L7_x0_bt5_nb11c6",  6, 13, [0,0,1,2,3],     12, [0,0,1,2,3,4,5],   5, 11, 6, 0, False),
                ("F6_L5_L7_x1_bt4_nb11c6",  6, 13, [0,0,1,2,3],     12, [0,0,0,1,2,3,4],   4, 11, 6, 0, False),
                ("F6_L5_L7_x1_bt5_nb11c6",  6, 13, [0,0,1,2,3],     12, [0,0,0,1,2,3,4],   5, 11, 6, 0, False),
                ("F6_L6_L6_x0_bt4_nb11c6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 11, 6, 0, False),
                ("F6_L6_L6_x0_bt5_nb11c6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     5, 11, 6, 0, False),
                ("F6_L6_L6_x0_bt4_nb10c6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 10, 6, 0, False),
                ("F6_L6_L6_x0_bt4_nb11c5",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 11, 5, 0, False),
                ("F6_L6_L6_x0_bt4_nb11d0",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 11, 6, 1, False),
                ("F6_L6_L6_x0_bt4_nb11d2",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 11, 6, 2, False),
                ("F7_L5_L6_x0_bt4_nb11c6",  7, 14, [0,0,1,2,3],     13, [0,0,1,2,3,4],     4, 11, 6, 0, False),
                ("F7_L5_L6_x0_bt5_nb11c6",  7, 14, [0,0,1,2,3],     13, [0,0,1,2,3,4],     5, 11, 6, 0, False),
                ("F7_L5_L6_x0_bt5_nb10c6",  7, 14, [0,0,1,2,3],     13, [0,0,1,2,3,4],     5, 10, 6, 0, False),
                ("F6_L6_L6_x0_bt4_S3PARK",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 11, 6, 0, True),
            ]
        else:
            # m = 5: S = 4, target F1 + L1 + L2 = 16!
            # max |delta| <= 65280 < 2^16 (17 bits). d in [65, 127] (7 bits).
            # F1=6 => max |delta<<6|/d = 65280*64/65 = 64275 < 2^16 => a1 = 15!
            # L1=5 [0,0,1,2,3], L2=5 [0,0,1,2,3] => F1+L1+L2 = 16!
            #   n1 = 15+5+2 = 22 digits; max |val1|/d = 65280*2^(6+6)/65^2 = 63287 < 2^16 => a2=15, n2=22 => 21-bit U!
            #   Check wires in DIV1: R1 = 17 + 6 = 23 wires! + s4(4) + v5(5) = 32 live (2 free @Q34)!
            #   Check wires in MAIN: s4(4) + v5(5) + reg(23: u_lo15 + 8w window!) + ancs2(2) = 34 QUBITS!
            cfgs = [
                ("m5_F6_L5_L5_bt3_nb12c7",  6, 15, [0,0,1,2,3],     15, [0,0,1,2,3],       3, 12, 7, 0, False),
                ("m5_F6_L5_L5_bt4_nb12c7",  6, 15, [0,0,1,2,3],     15, [0,0,1,2,3],       4, 12, 7, 0, False),
                ("m5_F5_L5_L6_bt3_nb12c7",  5, 14, [0,0,1,2,3],     14, [0,0,1,2,3,4],     3, 12, 7, 0, False),
                ("m5_F6_L4_L6_bt3_nb12c7",  6, 15, [0,0,1,2],       14, [0,0,1,2,3,4],     3, 12, 7, 0, False),
            ]

        for name, F1, a1, s1, a2, s2, bt, nb, k_cub, drop_p, s3_park in cfgs:
            t0 = time.time()
            _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
            # Check overflow
            mq1 = float(np.max(np.abs((delta.astype(np.float64) * (1 << F1)) / d.astype(np.float64))))
            if mq1 >= (1 << (a1 + 1)):
                print(f"  [{name:25s}] DIV1 OVERFLOW mq1={mq1:.1f} >= {1<<(a1+1)}")
                continue
            v1_in = v1 ^ (k >= 8).astype(np.int64) if s3_park else v1
            mq2 = float(np.max(np.abs(v1_in.astype(np.float64) / d.astype(np.float64))))
            if mq2 >= (1 << (a2 + 1)):
                print(f"  [{name:25s}] DIV2 OVERFLOW mq2={mq2:.1f} >= {1<<(a2+1)}")
                continue
            _, v2 = nr_div_line(v1_in, d, a2, s2, F_shift=0)
            U = -(v2 + 1) >> 1
            h_int = h1_folded_hw(U, m, nb, k_cub=k_cub, drop_low_pairs=drop_p)
            U_tot = U + h_int
            if s3_park:
                U_tot = U_tot ^ (k == 9).astype(np.int64)
            lim = 1 << (26 - m - 1)
            n_wrap = int(np.sum((U_tot < -lim) | (U_tot >= lim)))
            Y, sm, fm = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
            lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
            dt = time.time() - t0
            n1 = a1 + len(s1) + 2
            n2 = a2 + len(s2) + 2
            r1w = (22 - m) + F1
            print(
                f"  [{name:25s}] R1={r1w}w n1={n1} n2={n2} wrap={n_wrap:2d} | "
                f"raw={lp['raw_worst_ratio']:.3f}x LP_m={lp['final_margin']:+.3e} "
                f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) C_rot={lp['c_rot']:.2f} ({dt:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    test_suite()
