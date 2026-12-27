"""check_ho_bit7_clean.py — Verify exact c7_mis == 0, coll == 0, wr == 0, AND 3.13M LP for Bit-7 H5/H6 HO
(with p(6,8) in Zone B -> ZERO g0/g1, ZERO b_za 160-Tof, ~57 fwd + ~115 undo = ~172 Tof total -> -450 Tof!!).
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


def eval_bit7_ho_clean(P: np.ndarray, cube_bits: int = 5, p68_in_zb: bool = True, off: int = 0):
    z = signed_z(P)
    def p(i, j): return 1 - (z[i] ^ z[j])

    # Zone A: ONLY reads H8 (N[12..19]) and mid5 (N[7..11]), ZERO N[0..6] reads!
    # 5 half-weight pairs (2,12), (3,11), (4,10), (5,9), (1,13) -> rounded (h5 + 1) >> 1 in [0..3]!
    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h5 = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12) + p(1, 13)
    D_za = wa1 + wa2 + wa3 + ((h5 + 1) >> 1)

    # Zone B: ONLY reads H8 (N[12..19])!
    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)

    sh = 19 - cube_bits
    Hc = P >> sh
    Pc = (Hc << sh) + (1 << (sh - 1))
    # Combine 0.5*p(6,8) directly with cube_float before rounding (ZERO extra Tof in Zone B — just 1 extra input bit to H5/H6 cube or floor(cube + 0.5*p68)!)
    cube_f = (Pc.astype(np.float64) ** 3) / (2.0 ** 51)
    if p68_in_zb:
        cube_v = np.floor(cube_f + 0.5 * p(6, 8) + 0.5).astype(np.int64)
    else:
        cube_v = np.floor(cube_f + 0.5).astype(np.int64)

    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr ** 2 - tcr ** 3)
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    base_c = 2048 - sum_w - 3
    D_zb = zb_pairs + cube_v + base_c + off
    return D_za, D_zb, C_id


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))

    cands = []
    for cb in (4, 5, 6):
        for p68 in (False, True):
            D_za, D_zb, C_id = eval_bit7_ho_clean(uP, cube_bits=cb, p68_in_zb=p68, off=0)
            mb = int(round(float(np.mean(C_id - (D_za + D_zb)))))
            D_zb = D_zb + mb
            for off in (-1, 0):
                C = D_za + D_zb + off
                err = C - C_id
                raw = 2 * uP + C
                wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
                coll = len(uP) - len(np.unique(raw))
                # Check exact c_7 recovery!
                N0 = (2 * uP) & ((1 << 20) - 1)
                lo7 = N0 & 127
                m5 = (N0 >> 7) & 31
                H8 = (N0 >> 12) & 255
                s7 = lo7 + D_za
                lo7_m = s7 & 127
                c7 = s7 >> 7
                sm = m5 + c7
                m5_m = sm & 31
                co0 = sm >> 5
                P_post = ((H8 << 11) | (m5_m << 6) | (lo7_m >> 1))
                P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
                D_za_post, _, _ = eval_bit7_ho_clean(P_post, cube_bits=cb, p68_in_zb=p68, off=0)
                c7_pred = np.where(co0 == 1, 1, (lo7_m < D_za_post).astype(np.int64))
                c7_mis = int(np.count_nonzero(c7_pred != c7))
                # Also check if c_12 is strictly separable by (H8', L_out) when we shift D_zb >= 0!
                sh_pos = max(0, -int((D_zb + off).min()))
                D_zb_s = D_zb + off + sh_pos
                D_za_s = D_za - sh_pos
                # Note: wait! If D_zb_s >= 0, we can check c_12 separation on N_out = (N0 + D_za + D_zb + off)!
                N_out = (N0 + C) & ((1 << 20) - 1)
                H8_p = (N_out >> 12) & 255
                L_out = N_out & 4095
                # True c12 (with D_za_s = D_za + 16, D_zb_s = D_zb + off - 16? No, D_zb_s = D_zb + off + sh_pos >= 0!):
                # Actually check D_za_s = D_za (no shift) and D_zb_s = D_zb + off (signed, in [-16, 2025])!
                # Wait: if D_zb_s < 0 for H8'==0, then c12 could be -1 unless we shift +16 into D_zb_s!
                # Shift +16 into D_zb_s and -16 into D_za? NO, D_za starts at 0!
                # Instead shift +16 into D_zb_s AND add -16 directly into Zone B constant? No, C_tot stays fixed!
                # Wait: how did stage_ho_c18 handle D_zb < 0?! By shifting +14 into D_za and -14 into D_zb? NO, D_zb had min=-14 -> +4096-14!
                print(
                    f"  H{cb} p68={int(p68)} off={off:+d} (mb={mb:+d}): D_za=[{D_za.min()},{D_za.max()}] D_zb=[{(D_zb+off).min()},{(D_zb+off).max()}] "
                    f"err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll} c7_mis={c7_mis}",
                    flush=True,
                )
                if wr == 0 and coll == 0 and c7_mis == 0:
                    cands.append((cb, p68, off, mb))

    print(f"\n=== 2. FULL 3.13M LP ON {len(cands)} ZERO-COLLISION BIT-7 CANDIDATES ===", flush=True)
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

    for cb, p68, off, mb in cands:
        if cb == 4 and not p68: continue
        D_za, D_zb, _ = eval_bit7_ho_clean(P19, cube_bits=cb, p68_in_zb=p68, off=off)
        raw_N = 2 * P19 + D_za + D_zb + mb
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del D_za, D_zb, raw_N, N20, y_m; gc.collect()
        sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
        sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
        del W; gc.collect()
        print(
            f"  BIT-7 H{cb} p68={int(p68)} off={off:+d}: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
