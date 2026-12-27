"""check_ho_bit8_h5_3m.py — Check 1-Carry Bit-8 HO (NO g0/g1, NO b_za 160-Tof, ~57 fwd + ~115 undo = ~172 Tof!)
for BOTH:
  (A) Cont-Root (pairs:14:H5 with p(6,8) + optional p(1,13))
  (B) DIV1=delta/d (F1=5, F2=1)
Also prints exact 3-word `F_11(H8')` formula for our current stage_ho_c18.py AND for Bit-8 HO!
"""
from __future__ import annotations

import gc
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_3m_lp import solve_lp_exact


def signed_z(P: np.ndarray):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 20):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_bit8_ho(P: np.ndarray, cube_bits: int = 5, inc_p1_13: bool = False, inc_p68: bool = True, off: int = 0):
    """Ultra-compact Bit-8 HO (`57` Tof fwd, `~115` Tof undo!):
      - Zone A (reads ONLY H8=N[12..19] and M4=N[8..11], ZERO N[0..7] reads! Only 9+2 bits total!):
          wa1 (4b) = p(4,9) + 2*p(3,9) + 4*p(2,9) + 8*p(1,9)
          wa2 (3b) = p(3,10) + 2*p(2,10) + 4*p(1,10)
          wa3 (2b) = p(2,11) + 2*p(1,11) + p(1,12)
          h_za     = (p(5,9) + p(4,10) + p(3,11) + p(2,12) [+ p(1,13)] + 1) >> 1
          D_za = wa1 + wa2 + wa3 + h_za  in [0, 29] -> added into N[0..7] (carry c_8 into N[8..11], c_12a into H8)!
      - Zone B (reads ONLY H8 = N[12..19]!):
          All 1<=i<j<=8 with i+j<=13 + (p(6,8)/2 if inc_p68) + CUBE_{cube_bits} + base_const!
    """
    z = signed_z(P)
    def p(i, j): return 1 - (z[i] ^ z[j])

    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h_sum = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12)
    if inc_p1_13:
        h_sum = h_sum + p(1, 13)
    if inc_p68:
        # Note p(6,8) ONLY depends on H8 — keep it in h_sum or round separately? Putting p(6,8) in h_sum costs 0 extra wires
        # OR putting 0.5*p(6,8) into Zone B via floor(cube + 0.5*p(6,8))! Let's include p(6,8) in h_sum (still reads ONLY H8+M4!)
        h_sum = h_sum + p(6, 8)
    D_za = wa1 + wa2 + wa3 + ((h_sum + 1) >> 1)

    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)

    # Exact cube from top `cube_bits` signed digits:
    sh = 19 - cube_bits
    Hc = P >> sh
    Pc = (Hc << sh) + (1 << (sh - 1))
    cube_v = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)

    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr ** 2 - tcr ** 3)
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    # exact mean of h_sum rounding:
    n_h = 4 + int(inc_p1_13) + int(inc_p68)
    base_c = 2048 - sum_w - (n_h // 2)  # exact integer!
    D_zb = zb_pairs + cube_v + base_c + off
    return D_za, D_zb, C_id


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))

    print("=== 1. SCREEN BIT-8 HO VARIANTS ON ALL 447,323 REACHABLE P19 ===", flush=True)
    good = []
    for cb in (4, 5, 6):
        for inc13 in (False, True):
            D_za, D_zb, C_id = eval_bit8_ho(uP, cube_bits=cb, inc_p1_13=inc13, inc_p68=True, off=0)
            mb = int(round(float(np.mean(C_id - (D_za + D_zb)))))
            D_zb = D_zb + mb
            for off in (-1, 0):
                C = D_za + D_zb + off
                err = C - C_id
                raw = 2 * uP + C
                wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
                coll = len(uP) - len(np.unique(raw))
                # Check exact c_8 recovery (bit-8 split if not inc13, bit-7 split if inc13):
                N0 = (2 * uP) & ((1 << 20) - 1)
                bs = 7 if inc13 else 8
                mask_lo = (1 << bs) - 1
                lo = N0 & mask_lo
                hi_m = (N0 >> bs) & ((1 << (12 - bs)) - 1)
                H8 = (N0 >> 12) & 255
                s_lo = lo + D_za
                lo_m = s_lo & mask_lo
                c_lo = s_lo >> bs
                s_m = hi_m + c_lo
                m_m = s_m & ((1 << (12 - bs)) - 1)
                co0 = s_m >> (12 - bs)
                P_post = ((H8 << 11) | (m_m << (bs - 1)) | (lo_m >> 1))
                P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
                D_za_post, _, _ = eval_bit8_ho(P_post, cube_bits=cb, inc_p1_13=inc13, inc_p68=True, off=0)
                c_pred = np.where(co0 == 1, 1, (lo_m < D_za_post).astype(np.int64))
                c_mis = int(np.count_nonzero(c_pred != c_lo))
                # Check c_12 separability from (H8', L_out):
                sh_b = max(0, -int((D_zb + off).min()))
                D_zb_pos = D_zb + off + sh_b
                D_za_adj = D_za - sh_b  # wait: keep D_za >= 0 -> check min(D_zb+off)!
                print(
                    f"  H{cb} p1_13={int(inc13)} off={off:+d} (mb={mb:+d}): D_za=[{D_za.min()},{D_za.max()}] D_zb=[{(D_zb+off).min()},{(D_zb+off).max()}] "
                    f"err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll} c{bs}_mis={c_mis}",
                    flush=True,
                )
                if wr == 0 and coll == 0 and c_mis == 0:
                    good.append((cb, inc13, off, mb))

    # Run full 3.13M LP on ALL passing Bit-8/Bit-7 candidates!
    print("\n=== 2. FULL 3,133,452-INPUT LP ON PASSING BIT-8 / BIT-7 HO CANDIDATES ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()

    for cb, inc13, off, mb in good:
        if cb == 4 and off == -1: continue  # run key ones
        D_za, D_zb, _ = eval_bit8_ho(P19, cube_bits=cb, inc_p1_13=inc13, inc_p68=True, off=off)
        raw_N = 2 * P19 + D_za + D_zb + mb
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del D_za, D_zb, raw_N, N20, y_m; gc.collect()
        sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
        sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
        del W; gc.collect()
        print(
            f"  BIT-{7 if inc13 else 8} H{cb} p1_13={int(inc13)} off={off:+d}: "
            f"32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
