#!/usr/bin/env python3
"""
check_m7_arch.py — Fast (<15s) architectural verification for Q=35, m=7 delta/d:
  1. Check f3 parking recovery options (from w[0..24] + F_code, and from U_new + F_code!)
     and check exact minimum ANDs via bool_synth!
  2. Check MAIN remainder wires (rem_held) for bt=4 (lvl1) and bt=5 (lvl0), AND whether v7[0] is retirable!
  3. Check DIV1 lvl2 (mix12: s1=[0,0,0,0,1,2,3,4], s2=[0,0,0,1,2,3,4,5]) wire count and held=0!
  4. Check H1(m=7, k_lo=7) Step 2 (Q_hi, R_lo) exact AND-counts!
"""
import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, MAX_X
import bool_synth as BS

def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(xs)
    m = 7
    Q, _ = ref_root(n, m)
    v = Q - (1 << m)
    d = 2 * Q + 1
    delta = n - 16 * d * d  # 4^(9-7) = 16

    # Check both lvl1 and mix12 FE
    for name, s1, s2, bt in [
        ("lvl1_bt4",  [0,0,0,1,2,3,4,5], [0,0,0,1,2,3,4,5], 4),
        ("mix12_bt5", [0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5], 5),
        ("mix12_bt4", [0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5], 4),
    ]:
        _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
        _, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
        U = -(v2 + 1) >> 1
        # Simulate parking CX(f3, U[1]) -> U_park = U ^ (2 * f3)
        f3 = (k >= 8).astype(np.int64)
        U_p = U ^ (2 * f3)

        # H1(m=7, k_lo=7):
        s_bit = (U_p < 0).astype(np.int64)
        T = ((U_p >> 7) ^ (-s_bit)) & 0x7FF  # 11 bits
        # Exact h_hw(T, s)
        S11 = (T * T) >> 11
        S10 = (T * T) >> 10
        S9  = (T * T) >> 9
        t5 = (T >> 5) & 1
        hq = (3 * S11 + 2 * S10 + S9 + t5 + 1) >> 1
        # cub5(T[6..10]):
        t_hi = T >> 6
        cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
        h_val = hq + cub5[t_hi]
        U_new = np.where(s_bit == 0, U_p + h_val, U_p - h_val)
        # Wait: exact Step1 + Step2 hardware formula!
        # Let's verify U_new = U_p + sgn * h_val matches exact step1+step2:
        # In fact, for MAIN test, compute exact BM digits w[0..25]:
        # Target: W_exact = (2^26 * 2^7) / d + U_new ... wait: let's compute exact BM non-restoring div!
        # BM dividend: Z = 2^25 - 24 * d * 2^19? Wait: exact BM:
        #   2^25 / (d + U_new * 2^-19?): check!
        #   In delta/d: 1/sqrt(n) = (1/d) * (1 - u/2 + 3/8 u^2 - 5/16 u^3 + ...),
        #   where U_new / 2^19 ~ -(u/2 - 3/8 u^2 + 5/16 u^3)!
        #   Wait: 1/sqrt(n/2^20) = 2^10 / sqrt(n) = 2^8 / d * (1 + U_new / 2^19) = (2^27 + 2^8 * U_new) / (d * 2^19)
        #   In 26-slot ring, word w has value w_val = round(2^25 * (2^8 / d) * (1 + U_new/2^19))?
        #   Check: d in [257, 511], 2^8 / d in (0.5, 1.0), so w[25] = 1 => w in [2^25, 2^26) => 2^26 * 2^8 / d = 2^34 / d!
        #   Let's check: R_init = 2^33 + 2^14 * U_new (wait: z_hi = U_new[13..18] aligns with bit 19+13? Wait: U_new has 19 bits!)
        #   In BM for m=7: d has 9 bits (257..511).
        #   25 bits w[0..24] + w[25]=1 => 25 digits sig[24..0] + fin?
        #   Actually sig[23..0] (24 digits) + fin = 25 bits w[0..24]!
        #   Let's run exact BM non-restoring division on Z = (2^25 << 7) + (U_new << 14)? Wait:
        #   U_new = (-(v2+1)>>1), where v2 ~ 2^19 * (delta / (16*d^2)) / 2?
        #   Check: delta = n - 16*d^2, |delta| <= 32*d, so delta/(16*d^2) in [-2/d, 2/d], wait:
        #   16*d^2 in [16*257^2, 16*511^2] = [1.05M, 4.18M] = [2^20, 2^22).
        #   n = 16*d^2 + delta = 16*d^2 * (1 + delta / (16*d^2)).
        #   With F1=4, a1=9, L1=8 (m=7): v1 ~ (delta << 4) * 2^8 / d = 2^12 * delta / d.
        #   DIV2: a2=10, L2=8: v2 ~ v1 * 2^8 / d = 2^20 * delta / d^2 = 2^24 * (delta / (16*d^2))!
        #   U = -(v2+1)>>1 ~ -2^23 * (delta / (16*d^2)) = -2^24 * (delta / (32*d^2)) = 2^24 * (-u/2)!
        #   WAIT: check range of U! |delta| <= 32*d => |delta/(32*d^2)| <= 1/d <= 1/257 => |U| <= 2^24 / 257 = 65,280 < 2^16??
        #   CHECK MAX |U| right now!!
        print(f"=== {name} ===")
        print(f"  U range: [{U.min()}, {U.max()}], U_new range: [{U_new.min()}, {U_new.max()}]")
        # Wait: let's check what 2^26 * 2^7 / sqrt(n) vs (2^33 + U_new * 2^?) is!
        # 2^25 * (2^10 / sqrt(n)) = 2^35 / sqrt(n) = 2^33 / d * (1 + U_new / 2^24)?
        # Wait: 2^33 / d is in [2^24, 2^25)! So 2^34 / d is in [2^25, 2^26)!
        # Check: (2^34 + 2^10 * U_new) / d? Let's compute exact error vs 2^26 / sqrt(n/2^20)!
        if name == "lvl1_bt4":
            for sh in range(8, 16):
                est = ((1 << 34) + (U_new << sh)) / d
                exact = (1 << 26) * (1024.0 / np.sqrt(n.astype(np.float64)))
                err = np.max(np.abs(est - exact))
                if err < 100:
                    print(f"  sh={sh}: max |est - 2^26*1024/sqrt(n)| = {err:.4f}")

        # Exact BM integer division with sh=11? Let's check exact sh!
        # From above, U ~ 2^23 * (-u/2) => U_new / 2^23 ~ (-u/2 + 3/8 u^2 - ...)?
        # Wait: 2^34 / 2^23 = 2^11 = 2048!
        # Let's check R = (1 << 34) + (U_new << 11) - 24 * (d << 25)? Wait:
        # 2^34 / d in (2^25, 2^26). Since w[25] = 1 (weight 2^25), subtract 2^25 * d!
        # Wait: 2^34 - 2^25 * d = 2^25 * (512 - d) in [2^25 * 1, 2^25 * 255]!
        # No, in BM, we start at 2^34 / d = 2^25 + ... -> first subtract 2^25 * d?
        # Even simpler: 2^34 - (3 * 2^24) * d = 2^24 * (1024 - 3*d)?
        # Wait: 2^25 < 2^34/d < 2^26. The midpoint is 3 * 2^24 = 2^25 + 2^24!
        # Let's check R_start = (1<<34) + (U_new << 11) - 3 * (1<<24) * d = 2^24 * (1024 - 3*d) + (U_new << 11)!
        # Wait: in 24 steps j=24..0, dividing (2^34 + 2^11 * U_new - 2^25 * d) by d:
        # Wait: remember in our previous session we verified:
        #   -24*d in R_top (mod 1024): 24 = 16 + 8!
        #   WHERE DOES -24*d COME FROM?!
        #   In 26-bit w with w[25]=1: 2^25 + 2^24 = 24 * 2^21!!
        #   WAIT: 24 * 2^21 = 3 * 2^24 = 2^25 + 2^24!
        #   Let's check R_24 = ((1<<34) + (U_new << 11) - (24 << 21) * d) >> 21? No, check >> 21:
        #   (1<<34) >> 21 = 8192 = 0 mod 1024!
        #   (U_new << 11) >> 21 = U_new >> 10? Wait: U_new has 19 bits (U_new[0..18]), and z_hi = U_new[13..18] (6 bits)!
        #   13 + 11 = 24! So (U_new << 11) >> 24 = U_new >> 13 = z_hi!!
        #   AND (24 << 21) * d >> 24 = 3 * d? No! 24 << 24 = 3 << 27!
        #   Wait: 2^34 / 2^24 = 1024 = 0 mod 1024!
        #   What is (3 * 2^24) * d / 2^24? = 3*d! Why was it -24*d?!
        #   BECAUSE 3 * 2^24 = 24 * 2^21, so aligned to 2^21 (shift by 3 bits), z_hi is shifted by 0?!
        #   Let's check directly: what is U_new's scale vs 2^25 / sqrt(n/2^20)!

    # Quick exact check of scale:
    _, v1 = nr_div_line(delta, d, 9, [0,0,0,1,2,3,4,5], F_shift=4)
    _, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
    U = -(v2 + 1) >> 1
    print(f"\nScale check:")
    print(f"  max |U| = {np.max(np.abs(U))}, bits needed (signed) = {int(np.max(np.abs(U))).bit_length() + 1}")
    # Check ratio U / (-(delta / (32*d^2)))
    u_true = delta.astype(np.float64) / (16.0 * d.astype(np.float64) ** 2)
    mask = np.abs(u_true) > 1e-4
    ratios = U[mask] / (-0.5 * u_true[mask])
    print(f"  U / (-u/2): min={ratios.min():.1f}, max={ratios.max():.1f}, log2={np.log2(np.median(ratios)):.4f}")

if __name__ == "__main__":
    main()
