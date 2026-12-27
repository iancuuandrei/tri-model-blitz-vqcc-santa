"""check_c18_vs_b18_3m.py — Exact 3,133,452-input verification of ARCH D36-C18 (Continued-Root DIV1 + DIV2 (18r & 17r)
+ 2-Zone Reversible pairs:14:H6 / pairs:15:H6 HO + 24w MAIN + 32r DROP7 / 33r END)!
Checks exact 0-collision, 0-wrap, 0-c12_err, 0-c6_err on ALL 3,133,452 inputs (x=1..3,133,452),
and solves exact 128-bit LP angles via wordlib.solve_angles!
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
from verify_d36c18_ho_exact import eval_2zone_ho

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
import wordlib


def main():
    t0 = time.perf_counter()
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Use OUR clean Gray-code NORM (NO x=1,2,3 special cases!) + exact ROOT/CENTRE!
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    # Continued-Root DIV1 (exact imodel.div1, 17 rows!)
    s1, U1 = imodel.div1(Q, delta, rows=17)
    # Build 18-bit dividend with OUR Gray-code f8 folded onto LSB s1[18]!
    D_div2 = ((1 - s1[1]) << 17)
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = D_div2 + (s1[18] ^ f8)
    D_div2 = imodel._wrap(D_div2, 18)

    # Check 255-row f8 injectivity at DIV2_UNDO!
    keys_d2 = (f9[:255] << 26) | (Q[:255] << 18) | (D_div2[:255] & ((1 << 18) - 1))
    coll_d2 = 255 - len(np.unique(keys_d2))
    print(f"DIV1 done ({time.perf_counter()-t0:.1f}s), 255-row f8 coll_d2={coll_d2}", flush=True)

    for rows2 in (18,):
        z2, V2 = imodel.div2(Q, D_div2, rows=rows2)
        pat, P19 = imodel.quotient(z2)
        u_P = np.unique(P19)
        print(f"\n=== DIV2 rows={rows2}: P19 in [{P19.min()}, {P19.max()}], unique P19 = {len(u_P):,d} ===", flush=True)

        for S_cut in (15,):
            for za_shift in (0, 1, 2, 3):
                for off in (-1, 0):
                    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
                    raw_N_all, C_all, Dza_all, Dzb_all, _, _ = eval_2zone_ho(P_all, S_cut=S_cut, off=off, za_shift=za_shift)
                    idx_u = u_P + (1 << 18)
                    max_N_u = int(raw_N_all[idx_u].max())
                    cl_amt = max(0, max_N_u - ((1 << 19) - 1))
                    if cl_amt > 0:
                        s_a = (P_all < 0).astype(np.int64)
                        H7_a = (np.where(s_a == 1, -P_all - 1, P_all) >> 11) & 127
                        adj = np.where(s_a == 0, np.maximum(0, H7_a - (127 - cl_amt)), 0)
                        C_all = C_all - adj
                        Dzb_all = Dzb_all - adj
                        raw_N_all = 2 * P_all + C_all

                    raw_N = raw_N_all[P19 + (1 << 18)]
                    C_val = C_all[P19 + (1 << 18)]
                    Dza_val = Dza_all[P19 + (1 << 18)]

                    coll_u = len(u_P) - len(np.unique(raw_N_all[idx_u]))
                    wr_u = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))

                    c12_t = (((2 * (P19 & 2047)) + C_val) >> 12) & 1
                    H8_p = raw_N >> 12
                    L_out = raw_N & 4095
                    idx_e0 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
                    C_e0 = C_all[idx_e0]
                    Dzb_e0 = Dzb_all[idx_e0]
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
                        f"  r2={rows2} pairs:{S_cut}:H6 sh={za_shift} off={off:+d} cl={cl_amt}: "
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
                        min_m = int(marg.min())
                        wx = int(xs_all[int(np.argmin(marg))])
                        n_fail = int(np.count_nonzero(marg < 0))
                        if min_m > 0:
                            eps = math.pi * (min_m * (2.0 ** -64)) / n_rots
                            t_rot = 0.56 * math.log2(1.0 / eps) + 5.3
                            c_rot = n_rots * t_rot / 4.0
                        else:
                            t_rot = 999.0; c_rot = 9999.0
                        print(
                            f"    -> [{n_rots}r]: fail={n_fail:5d} min_m={min_m:14,d} (x={wx:7d}) C_rot={c_rot:.3f}",
                            flush=True,
                        )
                        if n_fail == 0:
                            out_p = f"angles_d36_c18_r2_{rows2}_p{S_cut}_sh{za_shift}_off{off}_{n_rots}r.json"
                            with open(out_p, "w") as fp:
                                json.dump({
                                    "arch": f"D36-C18-r2={rows2}-pairs{S_cut}-sh{za_shift}-off{off}",
                                    "rows2": rows2, "S_cut": S_cut, "za_shift": za_shift, "off": off, "cl": cl_amt,
                                    "n_rots": n_rots, "min_margin_u64": min_m, "worst_x": wx,
                                    "t_per_rot": t_rot, "c_rot_tof_eq": c_rot,
                                    "angles_hex": [ang_hex[r.j] for r in wd.rots],
                                    "angles_u128": [str(int(ang_hex[r.j], 16)) for r in wd.rots],
                                }, fp, indent=2)
                            print(f"       SAVED {out_p}!", flush=True)

    print(f"\nAll done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
