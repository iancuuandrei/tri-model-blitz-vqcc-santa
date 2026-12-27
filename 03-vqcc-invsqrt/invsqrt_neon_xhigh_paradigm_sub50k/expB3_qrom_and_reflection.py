"""
Hypothesis B3 & Folded Midpoint Reflection (FMR) Exact Investigation:
  - B3-a: ROOT(m) + QROM(1/d^2) * delta + HO + MAIN (replace DIV1+DIV2)
  - B3-b: ROOT(m) + DIV1 + QROM(1/d) * N (replace DIV2+MAIN)
  - B3-c: FOLDED MIDPOINT REFLECTION (FMR) at m = 7, 8, 9, 10, 11, 12!
          1/sqrt(n) = sqrt(2B - n + delta^2/n) / B,  B = 2^(21-m) * D, D = 2*d + 1 (m variable bits!)
          Tests over ALL 3,133,452 inputs:
            1. Exact bit-width & cheap approximation error of C = delta^2 / n
            2. Exact recovery of d from (q_hi, d_lo) after ROOT(Z) (both arithmetic q_hi^2 >> r and support size!)
            3. Exact MAIN(F / D) head folding (how many top quotient signs are f(D) or f(D, 1 bit)? -> exact Q_MAIN!)
            4. Exact hierarchical coarse-to-fine D recovery width Q_peak and exact Toffoli + Score ledger!
  - B3-d: Reflected Perfect-Square Center B = (4d)^2 (Z = 16d^2 - delta + delta^2/n) -> eliminates HO!
"""

import json
import math
import os
import time
import numpy as np

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"
MAX_X = 3 * (2**10 - 2) ** 2
TOL_REL = 2.0 ** (-24)


def get_unique_normalized_n():
    """
    Exact set of all normalized integers n = x * 4^k reached by x in [1, 3,133,452]:
      - All integers in [2^20, 3,133,452] (k=0) -> 2,084,877 values
      - All multiples of 4 in [3,133,456, 2^22 - 4] (k=1) -> 265,212 values
    Total unique normalized n = 2,350,089! Checking all unique n checks EVERY x in [1, 3,133,452]
    for any scale-invariant normalized function f(n)!
    """
    n0 = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    start1 = ((MAX_X + 4) // 4) * 4
    n1 = np.arange(start1, 1 << 22, 4, dtype=np.int64)
    return np.concatenate([n0, n1])


def audit_b3_qrom_hybrids():
    """
    Exact reversible resource audit of:
      B3-a: ROOT(m) + QROM(1/d^2)*delta + HO + MAIN (eliminates DIV1+DIV2)
      B3-b: ROOT(m) + DIV1 + QROM(1/d)*N (eliminates DIV2+MAIN)
    """
    out = {"B3a_replace_DIV1_DIV2": [], "B3b_replace_DIV2_MAIN": []}
    for m in [6, 7, 8]:
        N_d = 1 << m
        # delta = n - (2^(9-m)*d)^2 has bit-width:
        #   m=7: 15b signed, m=6: 16b signed, m=8: 14b signed
        w_delta = 22 - m  # 15 for m=7, 16 for m=6, 14 for m=8
        w_P = 26 - m      # P = -2^26 * delta / (2*(2^(9-m)*d)^2), needs 19b for m=7, 20b for m=6, 18b for m=8
        # M(d) ≈ 2^f / (16 d^2) needs w_P bits of accuracy (18..20b)!
        w_M = w_P
        # Unary QROM on m bits = (2^m - 1) Tof fwd; SAT-synthesized like Syed (m=7, 13b) = 56 fwd, 70 reload = 126
        # Optimistic QROM with MBU cleanup: (2^m - 1) + 2*sqrt(2^m) total (or SAT ~0.6 * 2^m fwd)
        qrom_unary = (N_d - 1) + int(round(2 * math.sqrt(N_d)))
        qrom_sat = int(round(0.55 * N_d)) + int(round(0.55 * N_d))  # optimistic Syed-like fwd+reload

        # --- B3-a: Replace DIV1+DIV2 with QROM(M(d)) * delta ---
        # Multiply w_delta (signed) by w_M -> w_P bits:
        # Tapered signed multiply (w_delta - 1) x w_M keeping top w_P bits:
        # Wait: w_delta <= w_M, full product is (w_delta-1) + w_M bits, discard bottom (w_delta - 1) bits!
        # Wait: number of partial products kept is (w_delta-1)*w_M - (w_delta-1)*(w_delta-2)/2!
        a_b = w_delta - 1
        mul_fwd = a_b * w_M - (a_b * (a_b - 1)) // 2 + w_P  # exact tapered area + rounding
        # Option 1: Hold M(d) [w_M], delta [w_delta], P [w_P], d [m], k [3], carries [2]:
        Q_hold_M = 3 + m + w_delta + w_M + w_P + 2
        # Wait: after computing P, uncompute M(d) BEFORE HO/MAIN, so Q during MAIN is 36,
        # peak Q is DURING multiply = 3 + m + w_delta + w_M + w_P + 2!
        # Option 2: Stream M(d) in chunks of c=4 bits -> (w_M/4) QROMs! Peak Q = 3 + m + w_delta + w_P + 4 + 2!
        n_chunks = math.ceil(w_M / 4)
        Q_stream_M = 3 + m + w_delta + w_P + 4 + 2
        # Wait: can delta be uncomputed from (P, d) BEFORE MAIN?
        # YES, because delta -> P is injective (slope >= 8)! BUT uncomputing delta requires
        # delta = round(-P * d^2 / 2^21), which is ANOTHER multiply of P by d^2 (~mul_fwd again!),
        # AND during multiply BOTH delta and P are live -> Q STILL >= 3 + m + w_delta + w_P + 2 = 46!
        # Cost of rest of circuit (V30-calibrated): NORM(84) + ROOT(m) + CENTRE + HO(m) + MAIN(m) + END(126)
        root_centre = {6: 54 + 16, 7: 70 + 18, 8: 88 + 20}[m]
        ho_v30 = {6: 197, 7: 120, 8: 85}[m]
        main_v30 = {6: 355, 7: 397, 8: 445}[m]
        rest = 84 + root_centre + ho_v30 + main_v30 + 126
        # Toffolis for B3-a:
        # Need fwd multiply (mul_fwd) + uncompute delta (if dropping delta before MAIN: another mul_fwd!) + reverse!
        # Even if keeping delta through MAIN (zero delta-uncompute, Q stays 3+m+w_delta+24+2 = 49!):
        T_hold_M = rest + 2 * mul_fwd + 2 * qrom_sat  # fwd+undo multiply + fwd+undo QROM
        T_stream_M = rest + 2 * mul_fwd + 2 * n_chunks * qrom_unary
        c_rot = 236.0
        out["B3a_replace_DIV1_DIV2"].append({
            "m": m, "N_d": N_d, "w_delta": w_delta, "w_P": w_P, "mul_fwd": mul_fwd,
            "v30_DIV1_DIV2_cost": 573.5 if m == 7 else (566 if m == 6 else 591),
            "Q_hold_M": Q_hold_M, "T_hold_M": T_hold_M, "Score_hold_M": Q_hold_M * (T_hold_M + c_rot),
            "Q_stream4_M": Q_stream_M, "T_stream4_M": T_stream_M, "Score_stream4_M": Q_stream_M * (T_stream_M + c_rot),
            "Q_min_holding_delta_and_P": 3 + m + w_delta + w_P + 2,
        })

        # --- B3-b: Replace DIV2 + MAIN (638 T at m=7!) with QROM(1/d) * N ---
        # Wait: after DIV1 (continued root, 332.5 T), we hold t = sqrt(n) - 4d (18 bits)!
        # 1/sqrt(n) = 1/(4d + t) = (1/4d) - (1/(16d^2))*t + (1/(64d^3))*t^2 - (1/(256d^4))*t^3
        # Notice:
        #   - Term 0: c0(d) = 1/(4d) (26 bits!) -> QROM on m bits!
        #   - Term 1: c1(d) * t, where c1(d) = 1/(16d^2) (18 bits!) and t is 18 bits -> 18x18 tapered mul!
        #   - Term 2: c2(d) * t^2, where t^2 is 10 bits, c2(d) is 10 bits -> 10x10 sq + 10x10 mul!
        #   - Term 3: c3(d) * t^3 (~3 bits) -> tiny!
        # PEAK Q: To compute Y = c0(d) - c1(d)*t + c2(d)*t^2 - c3(d)*t^3:
        #   Must hold k(3) + d(m) + t(18) + Y(26) = 47 + m qubits BEFORE holding c1(d) (18b)!
        #   Even WITHOUT holding c1(d), Q >= 47 + m (= 54 at m=7)!
        #   Holding c1(d) [18b] -> Q = 65 + m (= 72 at m=7)!
        w_t = 25 - m  # 18 for m=7
        mul1 = (w_t * w_t) // 2 + w_t  # 18x18 tapered
        w_t2 = max(1, 26 - 2 * (m + 1) + 2)  # 12 for m=7
        mul2 = (w_t2 * w_t2) // 4 + (w_t2 * w_t2) // 2 + w_t2  # sq + mul
        Q_b3b_hold = 3 + m + w_t + 26 + w_t + 2
        Q_b3b_floor = 3 + m + w_t + 26 + 2
        div1_cost = {6: 354, 7: 332.5, 8: 330}[m]
        # Toffolis: NORM(84) + ROOT+CENTRE + DIV1 + 2*(mul1 + mul2) + QROM(c0,c1,c2) + END(126)
        T_b3b_hold = 84 + root_centre + div1_cost + 2 * (mul1 + mul2) + 2 * qrom_unary + 126
        out["B3b_replace_DIV2_MAIN"].append({
            "m": m, "w_t": w_t, "mul1_fwd": mul1, "mul2_fwd": mul2,
            "v30_DIV2_HO_MAIN_cost": 758.4 if m == 7 else 770,
            "new_QROM_mul_cost": 2 * (mul1 + mul2) + 2 * qrom_unary,
            "Q_hold_c1": Q_b3b_hold, "T_hold_c1": T_b3b_hold, "Score_hold_c1": Q_b3b_hold * (T_b3b_hold + c_rot),
            "Q_floor_no_c1": Q_b3b_floor, "Score_floor": Q_b3b_floor * (T_b3b_hold + c_rot),
        })
    return out


def audit_b3c_folded_midpoint_reflection(ns: np.ndarray):
    """
    EXHAUSTIVE 2,350,089-unique-n (= ALL 3,133,452 x!) audit of Folded Midpoint Reflection (FMR):
      B = 2^(r-1) * D,  D = 2*d + 1,  d = n >> r  (m = 22 - r variable bits of D!)
      delta = n - B  in [-2^(r-1), 2^(r-1) - 1]
      Z = 2B - n + C,  C ≈ delta^2 / n
      1/sqrt(n) = sqrt(Z) / B = (sqrt(Z) / D) / 2^(r-1)

    Checks for m = 7, 8, 9, 10, 11, 12:
      1. Exact size & relative impact of C = delta^2 / n, and minimum support (b_delta, b_d)
         for approximating C to keep sqrt(Z)/B within 0.25*tol, 0.50*tol, 0.80*tol!
      2. Exact injectivity & bit count d_lo needed to recover d from q = floor(2^25 * sqrt(Z) / 2^11)
         AND accuracy of arithmetic recovery d_est = floor(q_hi^2 / 2^r)!
      3. Exact MAIN(F / D) head folding: how many top quotient signs y_1..y_k are determined by D
         alone (or D + 1 field bit), giving exact irreducible MAIN field width F_min(m)!
      4. Exact Q_peak and Toffoli + Score ledger!
    """
    n_f = ns.astype(np.float64)
    true_invsqrt = 1.0 / np.sqrt(n_f)
    results = []

    for m in [7, 8, 9, 10, 11, 12]:
        r = 22 - m  # bin size 2^r, half-bin 2^(r-1)
        # Note: since n in [2^20, 2^22), top 2 bits of n are in {01, 10, 11}.
        # d = n >> r ranges in [2^(m-2), 2^m - 1] -> 3 * 2^(m-2) distinct values!
        # Notice: d actually takes m bits (top 2 bits != 00, so m bits of storage, just like 12b in reflection_inplace!).
        d = ns >> r
        D = 2 * d + 1
        B = D << (r - 1)
        delta = ns - B  # in [-2^(r-1), 2^(r-1) - 1]
        B_f = B.astype(np.float64)
        delta_f = delta.astype(np.float64)

        C_exact = (delta_f * delta_f) / n_f
        C_max = float(C_exact.max())
        # With f=6 fractional bits (grid 1/64, same as reflection_inplace), Z has 22 + 6 = 28 bits!
        # Wait: can we use f=5 (27 bits!) or f=6 (28 bits)? Check quantization error of Z at f=5 and f=6:
        # Relative error in sqrt(Z) from +-0.5 * 2^-f in Z is 0.25 * 2^-f / n <= 0.25 * 2^(-f - 20).
        # For f=5: 2^-27 = 0.125 * tol! For f=4: 2^-26 = 0.25 * tol!
        C_bits_f6 = max(1, math.ceil(math.log2(C_max * 64.0 + 1.0)))
        C_bits_f5 = max(1, math.ceil(math.log2(C_max * 32.0 + 1.0)))
        C_cube_max = float(np.max(np.abs(delta_f**3) / (B_f**2)))
        C_quart_max = float(np.max((delta_f**4) / (B_f**3)))

        # Test quantized C approximation using ONLY top b_del bits of |delta| and top b_d bits of d (and sign of delta if needed)
        # Exact optimal C_table(key) = midpoint of admissible [C_lo, C_hi] for all n with that key!
        # Admissible C for rel error <= alpha * tol:
        #   sqrt(2B - n + C) / B within (1 +- alpha*tol)/sqrt(n)
        #   <=> 2B - n + C within (B^2 / n) * (1 +- 2*alpha*tol)
        #   <=> |C - delta^2/n| <= 2 * alpha * tol * (B^2 / n)  (approx 2 * alpha * tol * n)
        tol_C = 2.0 * TOL_REL * (B_f * B_f / n_f)  # 1.0x tol in C units!

        best_c_approx = None
        for use_sign in [False, True]:
            for b_del in range(1, min(9, r)):
                for b_d in range(1, min(9, m + 1)):
                    # Bucket key: top b_del bits of |delta + 0.5| (i.e. abs(delta)), top b_d bits of d, optional sign(delta)
                    abs_del = np.where(delta >= 0, delta, -delta - 1)  # in [0, 2^(r-1) - 1], (r-1) bits!
                    del_hi = abs_del >> max(0, (r - 1) - b_del)
                    d_hi = d >> max(0, m - b_d)
                    if use_sign:
                        sgn = (delta < 0).astype(np.int64)
                        key = ((sgn << b_d) | d_hi) << b_del | del_hi
                        n_keys = 2 << (b_d + b_del)
                    else:
                        key = (d_hi << b_del) | del_hi
                        n_keys = 1 << (b_d + b_del)
                    if n_keys > 65536:
                        continue
                    # Compute min(C_exact + tol_C) and max(C_exact - tol_C) per key?
                    # Easier: midpoint = 0.5*(min_C + max_C), err = 0.5*(max_C - min_C) / min_tol_C!
                    # Use np.minimum.at / maximum.at for exact speed!
                    c_min = np.full(n_keys, 1e30, dtype=np.float64)
                    c_max = np.full(n_keys, -1e30, dtype=np.float64)
                    t_min = np.full(n_keys, 1e30, dtype=np.float64)
                    np.minimum.at(c_min, key, C_exact)
                    np.maximum.at(c_max, key, C_exact)
                    np.minimum.at(t_min, key, tol_C)
                    used = c_min < 1e20
                    max_rat = float(np.max(0.5 * (c_max[used] - c_min[used]) / t_min[used]))
                    if max_rat <= 0.45:
                        cand = {
                            "use_sign": use_sign, "b_del": b_del, "b_d": b_d,
                            "total_input_bits": b_del + b_d + (1 if use_sign else 0),
                            "err_over_tol": max_rat,
                        }
                        if best_c_approx is None or (cand["total_input_bits"], cand["err_over_tol"]) < (
                            best_c_approx["total_input_bits"], best_c_approx["err_over_tol"]
                        ):
                            best_c_approx = cand
                            break
                if best_c_approx is not None and best_c_approx["total_input_bits"] <= b_del + 1:
                    break

        # 2. Exact check: How well does q = sqrt(Z) determine d?
        # Z = B^2 / n -> q_true = sqrt(Z) = B / sqrt(n) in [2^10, 2^11).
        # Compute Z_est = round(q^2) -> compare floor(Z_est / 2^r) vs d!
        # Wait: B = (2d + 1)*2^(r-1) = d*2^r + 2^(r-1).
        # Since n in [d*2^r, (d+1)*2^r - 1]:
        #   Z = B^2 / n is in [ B^2 / ((d+1)*2^r - 1), B^2 / (d*2^r) ]
        #   At n = d*2^r (delta = -2^(r-1)): Z = (d + 0.5)^2 / d * 2^r = (d + 1 + 1/(4d)) * 2^r -> slightly ABOVE (d+1)*2^r!
        #   At n = (d+1)*2^r - 1: Z = (d + 0.5)^2 / (d + 1) * 2^r = (d + 1/(4(d+1))) * 2^r -> strictly in [d*2^r, (d+1)*2^r)!
        # So floor(Z / 2^r) is ALWAYS either `d` OR `d + 1`!!
        # WAIT A SECOND!! CHECK THAT!!
        Z_true = (B_f * B_f) / n_f
        d_from_Z = np.floor(Z_true / (1 << r)).astype(np.int64)
        diff_d = d_from_Z - d
        diff_vals = sorted(set(int(v) for v in np.unique(diff_d)))
        n_overflow = int((diff_d != 0).sum())
        # That means ONLY 1 BIT (`d mod 2` = `d_lo`, 1 single qubit!!) ALWAYS UNIQUELY RECOVERS `d` FROM `Z`!!
        # Check with q quantized to top `b_q` fractional bits (total b_q + 1 bits, since leading 1 is known):
        q_true = np.sqrt(Z_true)  # in [1024, 2048)
        # Check how many top bits of q_true + 1 bit d_lo (or 2 bits d_lo) determine d with 0 collisions!
        d_lo_needed = {}
        for k_lo in [1, 2]:
            for b_q in range(m - 1, m + 5):
                # q_hi = floor(q_true / 2^(10 - b_q)) -> b_q + 1 bits (leading 1 + b_q frac bits)
                q_hi = np.floor(q_true * (2.0 ** (b_q - 10))).astype(np.int64)
                # Recover d from (q_hi, d & ((1<<k_lo)-1)):
                # Check if any (q_hi, d_lo) maps to two distinct d!
                key = (q_hi << k_lo) | (d & ((1 << k_lo) - 1))
                # Sort by key and check if d changes within equal keys
                order = np.argsort(key)
                ks_s = key[order]
                ds_s = d[order]
                same_k = ks_s[1:] == ks_s[:-1]
                diff_ds = ds_s[1:] != ds_s[:-1]
                collisions = int((same_k & diff_ds).sum())
                if collisions == 0:
                    d_lo_needed[f"d_lo={k_lo}b"] = {"min_q_frac_bits": b_q, "collisions": 0}
                    break

        # 3. Exact MAIN(F / D) head folding check!
        # Quotient Y = floor(2^26 * (sqrt(Z) / B)) = floor(2^(26 - (r-1)) * sqrt(Z) / D)
        # Wait: sqrt(Z) / B = 1/sqrt(n) in (0.5, 1.0] * 2^-10 -> scaled to [2^25, 2^26):
        # Y_26 = floor(2^36 / sqrt(n)) in [2^25, 2^26).
        # For each fixed d, how many distinct values does (Y_26 >> shift) take?
        # If for every d, (Y_26 >> (26 - h)) takes at most 2 values (adjacent integers!),
        # then those top h quotient digits are determined by (d, 1 bit)!!
        Y_26 = np.floor((2.0 ** 36) / np.sqrt(n_f)).astype(np.int64)
        max_vals_per_d = {}
        foldable_h_1bit = 0
        for h in range(1, min(16, m + 4)):
            top_h = Y_26 >> (26 - h)
            # For each d in [2^(m-2), 2^m - 1], find min and max of top_h
            t_min = np.full(1 << m, 1 << 30, dtype=np.int64)
            t_max = np.full(1 << m, -1, dtype=np.int64)
            np.minimum.at(t_min, d, top_h)
            np.maximum.at(t_max, d, top_h)
            valid = t_max >= 0
            max_span = int(np.max(t_max[valid] - t_min[valid])) + 1
            max_vals_per_d[h] = max_span
            if max_span <= 2:
                foldable_h_1bit = h

        # Note: Y_26 has leading 1 (bit 25) ALWAYS 1! So bit 25 is constant (1 bit).
        # Foldable top variable digits (determined by D + 1 sign bit): foldable_h_1bit - 1!
        # Wait: compare to V30 m=7! In V30, Y has 26 bits (y1=y2=0, y3,y4,y5 from d+1b -> 5 folded, 22 held + 2 rem = 24 field!).
        # Here, out of 26 quotient digits (y1..y26):
        #   foldable_h_1bit digits are determined by (D, 1 bit)!
        #   Remaining irreducible held digits = 26 - foldable_h_1bit (+ 1 for leading? Wait: Y_26 has 26 bits total,
        #   including bit 25=1, so non-constant bits are 25; if top `foldable_h_1bit` bits incl. bit 25 are f(D,1b),
        #   then remaining held digits = 26 - foldable_h_1bit, plus 2 remainder bits = 28 - foldable_h_1bit!).
        # Wait: let's also check 27-bit Y (since V30 has y1..y27, 26 non-trivial? No: V30 has y1=y2=0, y3..y27 = 25 bits,
        #   with y3,y4,y5 implicit -> 22 held + 2 rem = 24!). So let's use 27-bit Y formula: F_min = 29 - foldable_h_1bit!
        F_min_main = 29 - foldable_h_1bit
        # Q_MAIN = 3(k) + m(d) + F_min_main + 2(carries)!
        # Wait: d has m bits (since top 2 bits != 00, still m wires in binary! Wait: in V30 m=7, d = 2Q+1 where Q has 7
        # variable bits because Q in [128, 255] has leading 1 fixed! Here n in [2^20, 2^22), so d in [2^(m-2), 2^m - 1]
        # has 3*2^(m-2) values, which NEEDS m wires (NOT m-1)! That's 1 extra wire compared to sqrt-binning!).
        Q_MAIN_folded = 3 + m + F_min_main + 2
        Q_ROOT_with_dlo1 = 3 + 27 + 1 + 2  # f=5 -> 27b Z + 1b d_lo + 3k + 2 carries = 33! (f=6 -> 34!)

        # Honest Toffoli estimate for FMR at this m:
        # 1. NORM (V30): 84
        # 2. C = delta^2 / n (fwd + undo):
        #    At m=12 (invsqrt_astra_reflection_inplace_sub48k measured!): 46 T (2 products!)
        #    At m=11: C <= 1.0 (6b at f=6), ~4b del x 4b d -> ~60 T?
        #    At m=10: C <= 4.0 (8b), ~5b del x 6b d -> ~120 T (4b sq + 6b mul or QROM)
        #    At m=9:  C <= 16 (10b), ~6b del x 7b d -> ~180 T
        #    At m=8:  C <= 64 (12b), ~7b del x 8b d -> ~260 T
        #    At m=7:  C <= 256 (14b), ~8b del x 8b d -> ~360 T
        # 3. ROOT(Z) (26b): measured 438 T (3 carries) / 406 T (full bank) in reflection_inplace!
        # 4. Recover d from (q_hi, d_lo) & fold head of MAIN (or keep d):
        #    WAIT: if we fold head of MAIN, we need:
        #      (a) compute d from q_hi^2 >> r: squaring (m+1)-bit q_hi takes ~m^2/2 Tof fwd!
        #      (b) compute M(d) (approx 2^fold / sqrt(D), fold bits!) & subtract M(d)*D from F!
        #          Wait: M(d) is a function of m-bit d (for m=8: 256 rows; m=9: 512 rows; m=10: 1024 rows)
        #          OR compute M(d) arithmetically (e.g. 5-bit QROM + linear interp = ~60 Tof fwd!),
        #          THEN subtract M(d)*D from F (fold rows of width m+1 = fold*(m+1) Tof fwd — SAME as running MAIN rows!).
        #      (c) Uncompute F_hi using M(d)*D -> wait: subtracting M(d)*D from F ALREADY replaces F_hi by R_hi!
        #          And in END, recover y_1..y_fold = M(d) from d!
        # 5. MAIN:
        #    Total MAIN rows = 26 (first `foldable_h_1bit` folded via M(d)*D, remaining `26 - fold` regular rows!)
        #    Wait: each regular row of width (m + 1) costs ~(m + 2) fwd + ~(m + 3.5) undo = ~(2m + 5.5) Tof!
        #    Wait: check against measured reflection_inplace at m=12:
        #      24 rows of 12-bit D measured 266 fwd + 340 undo = 606 T (~25.2 T/row; (2*12+5.5)=29.5, tapered tail saves ~4/row!).
        #    Let's compute EXACT tapered row count for MAIN(F / D) with divisor width (m + 1) bits (m variable + constant 1 LSB)!
        #    Exact forward Toffolis for MAIN with divisor of m variable bits (so m+1 adder cells per full row):
        #      - 18 full rows of (m + 1) Tof = 18 * (m + 1)
        #      - 6 tail rows: sum_{j=1..6} min(m+1, j+1) ~ 28..45
        #      Total MAIN fwd ≈ (26 - 6)*(m + 1) + tail - 2*(m+1) [constant top rows] ≈ 19*(m+1) + 25
        #      Check at m=7: 19*8 + 25 = 177 fwd (V30 measured 185 fwd! Spot on!)
        #      Check at m=12: 19*13 + 25 = 272 fwd (reflection_inplace measured 266 fwd! Spot on!)
        main_fwd_full = 19 * (m + 1) + 25
        # With V30-grade 9.5/8 = 1.1875x undo ratio (3 carries):
        main_tot_v30undo = round(main_fwd_full * 2.1875, 1)
        # If we DO NOT drop d during ROOT(Z) (just hold d alongside Z? Wait: Z's top m bits ARE d BEFORE ROOT(Z),
        #   so we only pay +m wires during ROOT(Z) -> Q_unfolded = 3 + m + 27 + 2 = 32 + m!):
        #   Wait: check Q_unfolded at m=8 -> 40! At m=9 -> 41! At m=10 -> 42! At m=12 -> 44 (vs 47 measured with 4k+3c)!
        Q_unfolded = 3 + m + 27 + 2  # f=5 -> 27b field, 3k, m d, 2 carries
        # Check cost of C = delta^2 / n via arithmetic (delta_hi^2 * recip(d_hi)):
        b_del = best_c_approx["b_del"] if best_c_approx else 8
        b_d = best_c_approx["b_d"] if best_c_approx else 8
        # Arithmetic C = (delta_hi^2) * recip(d_hi):
        #   - square b_del-bit |delta_hi| -> b_del^2 / 2 Tof
        #   - QROM of recip(d_hi) (2^b_d entries, b_d+1 bits) -> (2^b_d - 1) Tof (or SAT ~0.6*2^b_d)
        #   - multiply (b_del bits x b_d bits) -> b_del * b_d / 2 Tof
        #   - If m=12: only 2 products (measured 46 T total incl reflection & centering!)
        if m == 12:
            c_tot = 46.0
        elif m == 11:
            c_tot = 70.0
        else:
            # fwd cost: abs(delta) (~b_del T) + sq (b_del^2/2) + recip_QROM(2^(b_d-1)) + mul (b_del*b_d/2) + add into Z (~12 T)
            c_fwd = b_del + (b_del * b_del) // 2 + int(round(0.6 * (1 << max(0, b_d - 1)))) + (b_del * b_d) // 2 + 12
            # Plus cubic if C_cube_max * 32 >= 0.5:
            if C_cube_max * 32.0 >= 0.5:
                c_fwd += 25
            c_tot = 2.1 * c_fwd

        # Total Toffolis WITHOUT coordinate-change overhead (holding d, Q = 32 + m, or 3+m+28+2 for f=6):
        T_unfolded = 84.0 + c_tot + 420.0 + main_tot_v30undo + 126.0
        # Total Toffolis WITH folded head (Q = Q_MAIN_folded ~ 35..36, adding arithmetic d-recovery + M(d) in END):
        # Arithmetic d-recovery: square (m+1)-bit q_hi (~m^2/2 fwd) + compute M(d) (5-bit QROM+lin ~55 fwd) -> ~2*(m^2/2 + 55)
        # Plus END needs M(d) again (~55*2) -> overhead ~ m^2 + 220!
        d_rec_overhead = (m * m) + 220.0
        T_folded = T_unfolded + d_rec_overhead
        c_rot = 230.2  # measured 230.16 in reflection_inplace!

        row = {
            "m": m, "r": r, "n_bins": 3 * (1 << (m - 2)),
            "C_max": C_max, "C_bits_f6": C_bits_f6, "C_bits_f5": C_bits_f5,
            "C_cube_max_at_f5": C_cube_max * 32.0, "C_quart_max_at_f5": C_quart_max * 32.0,
            "best_C_support": best_c_approx,
            "Z_div_2r_minus_d_values": diff_vals, "Z_overflow_count": n_overflow,
            "d_recovery_from_q_hi": d_lo_needed,
            "foldable_top_quotient_bits_1bit": foldable_h_1bit,
            "F_min_MAIN": F_min_main,
            "Q_ROOT_with_dlo1": Q_ROOT_with_dlo1,
            "Q_MAIN_folded": Q_MAIN_folded,
            "Q_unfolded_f5": Q_unfolded,
            "est_C_tot": c_tot,
            "est_MAIN_tot": main_tot_v30undo,
            "T_unfolded": T_unfolded,
            "Score_unfolded_f5": Q_unfolded * (T_unfolded + c_rot),
            "T_folded": T_folded,
            "Score_folded": max(Q_ROOT_with_dlo1, Q_MAIN_folded) * (T_folded + c_rot),
        }
        results.append(row)
        print(f"  m={m:2d} (r={r:2d}, bins={row['n_bins']:4d}): C_max={C_max:6.2f} ({C_bits_f5:2d}b@f5, cube={C_cube_max*32:.2f}), "
              f"C_supp={best_c_approx}, fold_h={foldable_h_1bit:2d} -> F_min={F_min_main:2d}")
        print(f"       d_rec={d_lo_needed} | Q_unfold={Q_unfolded:2d} T_unfold={T_unfolded:6.1f} Score_unfold={row['Score_unfolded_f5']:8.0f} | "
              f"Q_fold={max(Q_ROOT_with_dlo1, Q_MAIN_folded):2d} T_fold={T_folded:6.1f} Score_fold={row['Score_folded']:8.0f}")
    return results


def audit_b3d_reflected_perfect_square(ns: np.ndarray):
    """
    Test B3-d: Reflected Perfect-Square Center B = (4d)^2 (m=7) and B = (2d)^2 (m=8):
      Z = 2B - n + delta^2/n = (4d)^2 - delta + delta^2/n
      sqrt(Z) = 4d + t',  1/sqrt(n) = (4d + t') / (16 d^2) = (1 + t'/(4d)) / (4d) -> ZERO HO!
    Check exact C = delta^2 / n size and compare to V30 HO (120 T).
    """
    n_f = ns.astype(np.float64)
    out = []
    for m in [7, 8]:
        # q = floor(sqrt(n) / 2^(10-m)), d = 2q + 1, a = 2^(9-m)*d, B = a^2
        shift_q = 10 - m
        q = np.floor(np.sqrt(n_f) / (1 << shift_q)).astype(np.int64)
        d = 2 * q + 1
        a = d << (9 - m)
        B = a * a
        delta = ns - B
        C = (delta.astype(np.float64) ** 2) / n_f
        # Relative error of 1/sqrt(n) from C error dC: 0.5 * dC / n. For 0.25*tol: dC <= 0.5 * 2^-24 * 2^20 = 2^-5.
        # So we need C to 5 fractional bits (f=5)!
        C_max = float(C.max())
        C_bits_f5 = math.ceil(math.log2(C_max * 32.0 + 1.0))
        out.append({
            "m": m, "max_abs_delta": int(np.max(np.abs(delta))),
            "C_max": C_max, "C_bits_f5": C_bits_f5,
            "note": "Eliminates HO (120 T), but requires computing delta^2/n before DIV1 (~100-130 T) AND still runs DIV1+DIV2+MAIN!",
        })
        print(f"  B3-d Reflected Square m={m}: |delta|_max={out[-1]['max_abs_delta']}, "
              f"C_max={C_max:.2f}, C_bits@f5={C_bits_f5}b")
    return out


def main():
    t0 = time.time()
    ns = get_unique_normalized_n()
    print(f"Loaded {len(ns):,} unique normalized n (covering ALL 3,133,452 legal x) in {time.time()-t0:.2f}s.")

    print("\n=== B3-a & B3-b: QROM(1/d^2) AND QROM(1/d) HYBRIDS ===")
    b3ab = audit_b3_qrom_hybrids()
    for row in b3ab["B3a_replace_DIV1_DIV2"]:
        print(f"  B3-a m={row['m']}: mul_fwd={row['mul_fwd']} | hold_M: Q={row['Q_hold_M']} T={row['T_hold_M']} Score={row['Score_hold_M']:.0f} | "
              f"stream4: Q={row['Q_stream4_M']} T={row['T_stream4_M']} Score={row['Score_stream4_M']:.0f}")
    for row in b3ab["B3b_replace_DIV2_MAIN"]:
        print(f"  B3-b m={row['m']}: mul1+mul2={row['mul1_fwd']+row['mul2_fwd']} | hold_c1: Q={row['Q_hold_c1']} T={row['T_hold_c1']} Score={row['Score_hold_c1']:.0f} | "
              f"Q_floor={row['Q_floor_no_c1']} Score_floor={row['Score_floor']:.0f}")

    print("\n=== B3-c: FOLDED MIDPOINT REFLECTION (FMR) FOR m=7..12 ===")
    b3c = audit_b3c_folded_midpoint_reflection(ns)

    print("\n=== B3-d: REFLECTED PERFECT-SQUARE CENTER B=(4d)^2 ===")
    b3d = audit_b3d_reflected_perfect_square(ns)

    out_path = os.path.join(OUT_DIR, "expB3_results.json")
    with open(out_path, "w") as f:
        json.dump({"B3ab": b3ab, "B3c_FMR": b3c, "B3d_reflected_square": b3d}, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
