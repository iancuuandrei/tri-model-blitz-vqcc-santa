"""check_ho_s14_vs_s15.py — Compare 2-Zone pairs:14:H4 vs pairs:15:H4 exact Toffoli count + 3.13M LP margin!"""
from __future__ import annotations

import os, sys, math, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from solve_d36a_wordlib import build_exact_wordlib_word

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
import wordlib

CUBE_H4 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)


def eval_2zone_ho(P19: np.ndarray, S: int, off: int = 0, za_shift: int = 0):
    g = S - 13  # 1 for S=14, 2 for S=15
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H4 = (M >> 14) & 15
    z = {1: s}
    for j in range(2, 20):
        z[j] = 1 - ((P19 >> (19 - j)) & 1)

    A_za = np.zeros_like(P19)
    A_zb = np.zeros_like(P19)
    om = 0.0
    za_max = 0
    for i in range(1, 20):
        for j in range(i + 1, 20):
            if i + j <= S:
                p_idx = S - i - j
                if j >= 9 or i + j >= 14:
                    A_za += (z[i] ^ z[j]) << p_idx
                    za_max += (1 << p_idx)
                else:
                    A_zb += (z[i] ^ z[j]) << (p_idx - g)
            else:
                om += 0.5 * (2.0 ** (13 - i - j))

    const_g = int(round((2048.0 - om) * (1 << g)))
    za_base = ((za_max + (1 << g) - 1) >> g) << g
    rem_g = (const_g + za_shift) & ((1 << g) - 1)
    za_q = (za_base + rem_g) - A_za
    D_za = za_q >> g
    cube = np.where(s == 0, CUBE_H4[H4], -CUBE_H4[H4])
    zb_const = (const_g >> g) - (za_base >> g) + off
    D_zb = zb_const - A_zb + cube
    C_tot = D_za + D_zb
    return 2 * P19 + C_tot, C_tot, D_za, D_zb, dict(g=g, const_g=const_g, za_max=za_max, za_base=za_base, rem_g=rem_g, const_za=za_base+rem_g-za_max, zb_const=zb_const)


def main():
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    u_P = np.unique(P19)
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)

    for S in (14, 15):
        g = S - 13
        for za_shift in range(1 << g):
            for off in (-1, 0):
                raw_N_all, C_all, Dza_all, Dzb_all, meta = eval_2zone_ho(P_all, S=S, off=off, za_shift=za_shift)
                raw_N = raw_N_all[P19 + (1 << 18)]
                C_val = C_all[P19 + (1 << 18)]
                Dza_val = Dza_all[P19 + (1 << 18)]
                Dzb_val = Dzb_all[P19 + (1 << 18)]
                coll_u = len(u_P) - len(np.unique(raw_N_all[u_P + (1 << 18)]))
                wr_u = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
                min_lo = int((2 * (P19 & 2047) + C_val).min())
                max_lo = int((2 * (P19 & 2047) + C_val).max())

                c12_t = (((2 * (P19 & 2047)) + C_val) >> 12) & 1
                H8_p = raw_N >> 12; L_out = raw_N & 4095
                idx_e0 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
                C_e0 = C_all[idx_e0]; Dzb_e0 = Dzb_all[idx_e0]
                c12_r = (L_out < C_e0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
                c12_err = int(np.count_nonzero(c12_r != c12_t))

                H8_r = H8_p - c12_r
                L_rem = (L_out + 4096 * c12_r) - Dzb_e0[np.clip(H8_r + 128, 0, 255)]
                c6_t = ((2 * (P19 & 31) + Dza_val) >> 6) & 1
                eh6_p = np.clip(L_rem >> 6, 0, 63)
                Dza_g = Dza_all[((H8_r << 11) | (eh6_p << 5)) + (1 << 18)]
                c6_r = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < Dza_g).astype(np.int64))
                c6_err = int(np.count_nonzero(c6_r != c6_t))

                # Also check: after subtracting D_zb(H8') from L_out, how often is b_zb != c12_t on actual 3.13M?
                Dzb_p = Dzb_e0[np.clip(H8_p + 128, 0, 255)]
                b_zb = (L_out < Dzb_p).astype(np.int64)
                L_1 = (L_out - Dzb_p) & 4095
                Dza_e0 = Dza_all[idx_e0]
                c12_from_sub = b_zb ^ ((1 - b_zb) & (L_1 < Dza_e0[np.clip(H8_p + 128, 0, 255)]))
                c12_sub_err = int(np.count_nonzero(c12_from_sub != c12_t))

                if coll_u == 0 and wr_u == 0 and c12_err == 0 and c6_err == 0 and c12_sub_err == 0 and min_lo >= 0:
                    N20 = imodel._wrap(raw_N ^ f9, 20)
                    y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
                    W = imodel.end_word(k, y_m, digits=26, junk=True)
                    res_s = []
                    for nr in (33, 32):
                        wd = build_exact_wordlib_word(xs_all, W, n_rots=nr)
                        _, dev, _, _ = wordlib.solve_angles(wd, verbose=False)
                        ang_u = {r.j: r.nominal_units() + int(round(dev[r.j])) for r in wd.rots}
                        marg = wd.tol.astype(np.int64) - np.abs(wd.error_units(ang_u).astype(np.int64))
                        mm = int(marg.min()); nf = int(np.count_nonzero(marg < 0))
                        if mm > 0:
                            eps = math.pi * (mm * (2.0 ** -64)) / nr
                            c_rot = nr * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
                        else:
                            c_rot = 9999.0
                        res_s.append(f"{nr}r:fail={nf},m={mm/1e6:.1f}M,C={c_rot:.2f}")
                    print(f"PASS S={S} sh={za_shift} off={off:+d}: const_za={meta['const_za']} lo=[{min_lo},{max_lo}] c12sub_err={c12_sub_err} | " + " | ".join(res_s), flush=True)
                else:
                    print(f"SKIP S={S} sh={za_shift} off={off:+d}: coll={coll_u} wr={wr_u} lo=[{min_lo},{max_lo}] c12e={c12_err} c6e={c6_err} sub_e={c12_sub_err}", flush=True)


if __name__ == "__main__":
    main()
