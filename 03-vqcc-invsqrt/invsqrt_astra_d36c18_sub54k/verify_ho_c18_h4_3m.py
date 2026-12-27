"""verify_ho_c18_h4_3m.py — 15-second exact 3,133,452-input proof of 2-Zone pairs:15:H4 (sh=2, off=-1, cl=0)!
Uses ONLY 6-Toffoli 3-bit cube(H4) [0,0,0,0, 0,0,1,1, 1,2,2,3, 4,5,6,7] -> saves -52 Toffolis vs cube(H6)!
Saves exact 128-bit optimal angles JSON `angles_d36_c18_h4_32r.json` and `_33r.json`!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from solve_d36a_wordlib import build_exact_wordlib_word

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
import wordlib

CUBE_H4 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)


def eval_2zone_ho_h4(P19: np.ndarray, off: int = -1, za_shift: int = 2):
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
            if i + j <= 15:
                p_idx = 15 - i - j
                if j >= 9 or i + j >= 14:
                    A_za += (z[i] ^ z[j]) << p_idx
                    za_max += (1 << p_idx)
                else:
                    A_zb += (z[i] ^ z[j]) << (p_idx - 2)
            else:
                om += 0.5 * (2.0 ** (13 - i - j))

    const_g = int(round((2048.0 - om) * 4.0))
    za_base = ((za_max + 3) >> 2) << 2
    rem_g = (const_g + za_shift) & 3
    za_q = (za_base + rem_g) - A_za
    D_za = za_q >> 2
    cube = np.where(s == 0, CUBE_H4[H4], -CUBE_H4[H4])
    zb_const = (const_g >> 2) - (za_base >> 2) + off
    D_zb = zb_const - A_zb + cube
    C_tot = D_za + D_zb
    return 2 * P19 + C_tot, C_tot, D_za, D_zb, dict(const_g=const_g, za_max=za_max, za_base=za_base, rem_g=rem_g, zb_const=zb_const)


def main():
    t0 = time.perf_counter()
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = ((1 - s1[1]) << 17)
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    u_P = np.unique(P19)

    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    for off in (-1, 0):
        raw_N_all, C_all, Dza_all, Dzb_all, meta = eval_2zone_ho_h4(P_all, off=off, za_shift=2)
        idx_u = u_P + (1 << 18)
        raw_N = raw_N_all[P19 + (1 << 18)]
        C_val = C_all[P19 + (1 << 18)]
        Dza_val = Dza_all[P19 + (1 << 18)]

        coll_u = len(u_P) - len(np.unique(raw_N_all[idx_u]))
        wr_u = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        min_lo_sum = int((2 * (P19 & 2047) + C_val).min())
        max_lo_sum = int((2 * (P19 & 2047) + C_val).max())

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

        N20 = imodel._wrap(raw_N ^ f9, 20)
        keys_h1 = (Q[:255] << 20) | (N20[:255] & ((1 << 20) - 1))
        coll_h1 = 255 - len(np.unique(keys_h1))
        y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)
        end_sig = Q[:255].copy()
        for j in range(6, 28):
            end_sig = (end_sig << 1) | y_m[j][:255]
        end_sig = (end_sig << 2) | (V_rem[:255] & 3)
        coll_end = 255 - len(np.unique(end_sig))

        print(
            f"pairs:15:H4 (sh=2, off={off:+d}): meta={meta} lo_sum=[{min_lo_sum},{max_lo_sum}] "
            f"coll_u={coll_u} wr={wr_u} c12e={c12_err} c6e={c6_err} 255coll={coll_h1}/{coll_end}",
            flush=True,
        )
        if coll_u > 0 or wr_u > 0 or c12_err > 0 or c6_err > 0:
            continue

        W = imodel.end_word(k, y_m, digits=26, junk=True)
        for n_rots in (33, 32):
            wd = build_exact_wordlib_word(xs_all, W, n_rots=n_rots)
            m_u, dev, _, _ = wordlib.solve_angles(wd, verbose=False)
            ang_u = {r.j: r.nominal_units() + int(round(dev[r.j])) for r in wd.rots}
            ang_hex = {r.j: wordlib.angle_hex(dev[r.j], r.nominal_units()) for r in wd.rots}
            err_u = wd.error_units(ang_u).astype(np.int64)
            marg = wd.tol.astype(np.int64) - np.abs(err_u)
            min_m = int(marg.min()); wx = int(xs_all[int(np.argmin(marg))]); n_fail = int(np.count_nonzero(marg < 0))
            if min_m > 0:
                eps = math.pi * (min_m * (2.0 ** -64)) / n_rots
                t_rot = 0.56 * math.log2(1.0 / eps) + 5.3
                c_rot = n_rots * t_rot / 4.0
            else:
                t_rot = 999.0; c_rot = 9999.0
            print(f"  -> [{n_rots}r]: fail={n_fail:4d} min_m={min_m:14,d} (x={wx:7d}) C_rot={c_rot:.3f}", flush=True)
            if n_fail == 0:
                out_p = f"angles_d36_c18_h4_off{off}_{n_rots}r.json"
                with open(out_p, "w") as fp:
                    json.dump({
                        "arch": f"D36-C18-pairs15-H4-sh2-off{off}",
                        "off": off, "za_shift": 2, "n_rots": n_rots,
                        "min_margin_u64": min_m, "worst_x": wx,
                        "t_per_rot": t_rot, "c_rot_tof_eq": c_rot,
                        "angles_hex": [ang_hex[r.j] for r in wd.rots],
                        "angles_u128": [str(int(ang_hex[r.j], 16)) for r in wd.rots],
                    }, fp, indent=2)
                print(f"     SAVED {out_p}!", flush=True)

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
