"""design_ho_deltad_vs_cr.py — Fast comparison of exact buildable pair-sum HO architectures for
DIV1 = delta/d (F1=5, F2=1 & F1=4, F2=1) vs continued-root across ALL 3,133,452 inputs!
Tests exact pair-sum truncation S = 13, 14, 15 (for 1.5*P^2/2^25 + 2.5*P^3/2^51) with:
  - exact coll == 0 & wr == 0 over ALL reachable P19,
  - exact bit-level carry structure (NO Zone A / single carry at bit 8 or 12!),
  - exact 3.13M LP margin & C_rot at 32r & 33r!
"""
from __future__ import annotations

import gc
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from test_deltad_3m_lp import solve_lp_exact


def signed_digit_z(P: np.ndarray) -> list[np.ndarray]:
    """Extract signed digits z[1..19] from 19-bit signed P = -2^18*z1 + sum_{j=2..19} (1-z_j)*2^(19-j)."""
    # In two's complement 19-bit: bit 18 is z1, bit (19-j) is (1 - z_j) for j=2..19!
    Pu = P & ((1 << 19) - 1)
    z = [None]
    z.append(((Pu >> 18) & 1).astype(np.int64))
    for j in range(2, 20):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_deltad_ho_pairs(P: np.ndarray, S_main: int = 14, S_half: int = 12, cube_bits: int = 4, off: int = -1):
    """Exact buildable pair-sum HO for DIV1 = delta/d:
      C_ideal ≈ 1.5 * (P^2 / 2^25) + 2.5 * (P^3 / 2^51) + 4.375 * (P^4 / 2^77)
    Since P^2 / 2^25 = 2048 - sum_{i<j} (z_i ^ z_j) * 2^(13 - i - j)
                     = const + sum_{i<j} p(i, j) * 2^(13 - i - j)   [where p(i,j) = 1 - (z_i ^ z_j)]
    We compute:
      term1 = sum_{i<j, i+j <= S_main} p(i, j) * 2^(S_main - i - j)   [at scale 2^(13 - S_main)]
      term2 = sum_{i<j, i+j <= S_half} p(i, j) * 2^(S_half - i - j)   [at scale 2^(12 - S_half)]
      cube  = round(2.5 * (P_c / 2^25)^3 * 2^27 + 4.375 * (P_c / 2^25)^4 * 2^27)  [from top `cube_bits` digits!]
    Wait: let's compute exact integer C = floor(term1 * 2^(13-S_main) + term2 * 2^(12-S_half) + cube + bias) + off!
    """
    z = signed_digit_z(P)
    # Accumulate scaled by 2^2 (= 4) so S up to 15 is exact integer!
    acc4 = np.zeros_like(P, dtype=np.int64)
    n_pairs_1 = 0
    for i in range(1, 16):
        for j in range(i + 1, 19):
            if i + j <= S_main:
                pij = 1 - (z[i] ^ z[j])
                # weight in C is 2^(13 - i - j) -> weight in 4*C is 2^(15 - i - j)
                acc4 += pij << (15 - i - j)
                n_pairs_1 += 1
    n_pairs_2 = 0
    for i in range(1, 16):
        for j in range(i + 1, 19):
            if i + j <= S_half:
                pij = 1 - (z[i] ^ z[j])
                # weight in 0.5*P^2/2^25 is 2^(12 - i - j) -> in 4*C is 2^(14 - i - j)
                acc4 += pij << (14 - i - j)
                n_pairs_2 += 1

    # Top `cube_bits` signed value for cube + quartic:
    # P_top uses z[1..cube_bits] centered!
    sh = 19 - cube_bits
    H_c = P >> sh
    P_c = (H_c << sh) + (1 << (sh - 1))
    tc = -P_c.astype(np.float64) / (1 << 25)
    c34 = np.floor((1 << 27) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)

    # Constant base: exact mean offset against ideal C!
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    C_raw = (acc4 >> 2) + c34
    base_const = int(round(float(np.mean(C_id - C_raw))))
    C = C_raw + base_const + off
    return C, C_id, n_pairs_1, n_pairs_2


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)

    for F1, F2 in [(5, 1), (4, 1)]:
        print(f"\n================ DIV1=delta/d F1={F1} F2={F2} ================", flush=True)
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ (k >= 8).astype(np.int64)), 19)
        del s1; gc.collect()
        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()

        uP = np.unique(P19)
        for S_main, S_half, cb in [(14, 13, 6), (14, 14, 6), (15, 13, 6), (15, 14, 6), (15, 14, 7)]:
            Cu, Cidu, np1, np2 = eval_deltad_ho_pairs(uP, S_main, S_half, cb, off=-1)
            err = Cu - Cidu
            for off in (-1, 0):
                raw_u = 2 * uP + (Cu + (off + 1))
                wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
                coll = len(uP) - len(np.unique(raw_u))
                if wr > 0 or coll > 0:
                    print(f"  S=({S_main},{S_half}) c={cb} off={off:+d} ({np1}+{np2}p): err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll} (SKIP)", flush=True)
                    continue
                C_all, _, _, _ = eval_deltad_ho_pairs(P19, S_main, S_half, cb, off=off)
                raw_N = 2 * P19 + C_all
                N20 = imodel._wrap(raw_N ^ ((k == 9) | (k == 10)).astype(np.int64), 20)
                y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
                W = imodel.end_word(k, y_m, digits=26, junk=True)
                del C_all, raw_N, N20, y_m; gc.collect()
                sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
                sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
                del W; gc.collect()
                print(
                    f"  S=({S_main},{S_half}) c={cb} off={off:+d} ({np1}+{np2}p): err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} coll=0 wr=0 | "
                    f"33r={sl33:11.0f} (C~{cr33:.1f}) | 32r={sl32:11.0f} (C~{cr32:.1f})",
                    flush=True,
                )
        del P19, uP; gc.collect()


if __name__ == "__main__":
    main()
