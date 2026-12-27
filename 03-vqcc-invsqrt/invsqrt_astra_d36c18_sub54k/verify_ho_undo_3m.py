"""verify_ho_undo_3m.py — Exact 3.13M check of HO_FWD + HO_UNDO (c_12 via 2-bit borrow of B1..B4, c_6 via D_za)!"""
from __future__ import annotations

import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from design_ho_c18_exact import CUBE_H4

def eval_2zone_ho_h4_local(P19: np.ndarray, off: int = 0, za_shift: int = 2):
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H4 = (M >> 14) & 15
    z = {1: s}
    for j in range(2, 20):
        z[j] = 1 - ((P19 >> (19 - j)) & 1)
    A_za = np.zeros_like(P19); A_zb = np.zeros_like(P19)
    om = 0.0; za_max = 0
    for i in range(1, 20):
        for j in range(i + 1, 20):
            if i + j <= 15:
                p_idx = 15 - i - j
                if j >= 9 or i + j >= 14:
                    A_za += (z[i] ^ z[j]) << p_idx; za_max += (1 << p_idx)
                else:
                    A_zb += (z[i] ^ z[j]) << (p_idx - 2)
            else:
                om += 0.5 * (2.0 ** (13 - i - j))
    const_g = int(round((2048.0 - om) * 4.0))
    za_base = ((za_max + 3) >> 2) << 2
    rem_g = (const_g + za_shift) & 3
    D_za = ((za_base + rem_g) - A_za) >> 2
    cube = np.where(s == 0, CUBE_H4[H4], -CUBE_H4[H4])
    zb_const = (const_g >> 2) - (za_base >> 2) + off
    D_zb = zb_const - A_zb + cube
    C_tot = D_za + D_zb
    return 2 * P19 + C_tot, C_tot, D_za, D_zb, {}

def main():
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    u_P = np.unique(P19)

    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    raw_N_all, C_all, Dza_all, Dzb_all, meta = eval_2zone_ho_h4_local(P_all, off=0, za_shift=2)
    idx_e0 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
    Dza_e0 = Dza_all[idx_e0]
    Dzb_e0 = Dzb_all[idx_e0]

    # Check exact signed diff `L_out - Dzb(H8')` on all 447,323 reachable u_P!
    raw_N = raw_N_all[u_P + (1 << 18)]
    C_val = C_all[u_P + (1 << 18)]
    Dza_val = Dza_all[u_P + (1 << 18)]
    c12_t = (((2 * (u_P & 2047)) + C_val) >> 12) & 1
    H8_p = raw_N >> 12
    L_out = raw_N & 4095
    Dzb_p = Dzb_e0[H8_p + 128]
    Dza_p = Dza_e0[H8_p + 128]

    diff = L_out - Dzb_p
    c12_exact_iff = (diff < Dza_p).astype(np.int64)
    print(f"Exact IFF (L_out - Dzb(H8') < Dza(H8',0)) on ALL 447,323 reachable u_P: errors = {int(np.count_nonzero(c12_exact_iff != c12_t))}!")
    print(f"  diff range = [{diff.min()}, {diff.max()}]")
    print(f"  diff < 0 count = {int(np.sum(diff < 0))}, 0 <= diff < Dza_p count = {int(np.sum((diff >= 0) & (diff < Dza_p)))}, diff >= 4096 count = {int(np.sum(diff >= 4096))}")

    # Check: if we move +shift from Dzb into Dza (shift in [0, 14]):
    for sh in (0, 6, 8, 14):
        Dza_s = Dza_all + sh
        Dzb_s = Dzb_all - sh
        Dza_s_e0 = Dza_s[idx_e0]
        Dzb_s_e0 = Dzb_s[idx_e0]
        diff_s = L_out - Dzb_s_e0[H8_p + 128]
        e12 = int(np.count_nonzero((diff_s < Dza_s_e0[H8_p + 128]).astype(np.int64) != c12_t))
        # Check c_6 recovery on reachable u_P!
        c6_t = ((2 * (u_P & 31) + Dza_s[u_P + (1 << 18)]) >> 6) & 1
        lo6_p = (2 * (u_P & 31) + Dza_s[u_P + (1 << 18)]) & 63
        eh6 = (u_P >> 5) & 63
        co_0 = ((eh6 + c6_t) >> 6) & 1
        eh6_p = (eh6 + c6_t) & 63
        H8 = u_P >> 11
        Dza_g = Dza_s[((H8 << 11) | (eh6_p << 5)) + (1 << 18)]
        c6_rec = np.where(co_0 == 1, 1, (lo6_p < Dza_g).astype(np.int64))
        e6 = int(np.count_nonzero(c6_rec != c6_t))
        # Also check simpler c6_rec WITHOUT co_0 (if we just use L_rem >= 4096? Note L_rem = (L_out + 4096*c12_t) - Dzb_s(H8)!):
        L_rem = (L_out + 4096 * c12_t) - Dzb_s_e0[H8 + 128]
        c6_rec2 = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < Dza_g).astype(np.int64))
        e6_2 = int(np.count_nonzero(c6_rec2 != c6_t))
        print(f"  shift=+{sh:2d}: diff_s=[{diff_s.min():5d},{diff_s.max():4d}], e12={e12}, e6(co0)={e6}, e6(Lrem)={e6_2}, L_rem=[{L_rem.min()},{L_rem.max()}]")

if __name__ == "__main__":
    main()
