"""15-second EXACT 3,133,452-input wordlib.solve_angles verification of OUR FINAL CHAMPION:
  D36-B18 (Q = 36):
    - DIV1: r1=18, F1=5, 1and (128 Tof fwd, Theorem 39 2-bit rebuild = 12 Tof undo!)
    - f8  : Gray-code [k in {8, 9}] folded onto D_int[0] -> 0/0/0 collisions on x=1..255!
    - DIV2: r2=18, F2=1, 1and (121 Tof fwd, Theorem 36 1-bit rebuild = 5 Tof undo!)
    - H1  : Theorem 37 Centered Algebraic H1 (0/524,288 collisions, 0 c12_err, 0 L2_err, 0 wraps!)
    - f9  : Gray-code [k in {9, 10}] folded onto N_reg20[0]
    - MAIN: 24-wire exact 19ac division (top=18, tail=7)
    - END : 32 rotations (DROP7!) & 33 rotations — saves exact 128-bit angles JSON!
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
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from fast_b35_d36 import div2_clean
from solve_d36a_wordlib import build_exact_wordlib_word
from diag_d36a_3m import eval_t37_centered

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
import wordlib


def main():
    t0 = time.perf_counter()
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
    f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)

    for rule1 in ("1and", "0and"):
        t1 = time.perf_counter()
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=18, F1=5, rule=rule1)
        D_int_f = _wrap((-(Q1 + 1)) ^ f8, 19)
        keys_d2 = (f9[:255] << 28) | (Q7[:255] << 20) | (D_int_f[:255] & ((1 << 19) - 1))
        coll_d2 = 255 - len(np.unique(keys_d2))

        z2, P19, d2, ovf = div2_clean(Q7, Q1, np.where(f8 == 1, 8, 0), rows1=18, rows2=18, F2=1, fold_k8=True)
        raw_N, _, _, _ = eval_t37_centered(P19, off=0)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        if wr > 0:
            # Clamp ONLY at s==0, H7==127 by exact excess!
            cl = int(raw_N.max()) - ((1 << 19) - 1)
            s_p = (P19 < 0).astype(np.int64)
            H7_p = (np.where(s_p == 1, -P19 - 1, P19) >> 11) & 127
            raw_N = raw_N - np.where((s_p == 0) & (H7_p == 127), cl, 0)
            wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        else:
            cl = 0
        N20 = _wrap(raw_N ^ f9, 20)
        keys_h1 = (Q7[:255] << 21) | (N20[:255] & ((1 << 20) - 1))
        coll_h1 = 255 - len(np.unique(keys_h1))

        y_m, V_rem = imodel.main_div(Q7, N20, tail=7, top=18)
        end_sig = Q7[:255].copy()
        for j in range(6, 28):
            end_sig = (end_sig << 1) | y_m[j][:255]
        end_sig = (end_sig << 2) | (V_rem[:255] & 3)
        coll_end = 255 - len(np.unique(end_sig))

        W = imodel.end_word(k7, y_m, digits=26, junk=True)
        print(f"\n=== D36-B18 ({rule1}) r1=18 F1=5 | r2=18 F2=1 | T37-Centered(cl={cl}) (d1={d1}, d2={d2}, ovf={ovf}, wr={wr}, 255-coll={coll_d2}/{coll_h1}/{coll_end}) ===", flush=True)

        for n_rots in (33, 32):
            wd = build_exact_wordlib_word(xs_all, W, n_rots=n_rots)
            m_units, dev, _, info = wordlib.solve_angles(wd, verbose=False)
            ang_units = {r.j: r.nominal_units() + int(round(dev[r.j])) for r in wd.rots}
            ang_hex = {r.j: wordlib.angle_hex(dev[r.j], r.nominal_units()) for r in wd.rots}
            err = wd.error_units(ang_units).astype(np.int64)
            abs_err = np.abs(err)
            marg = wd.tol.astype(np.int64) - abs_err
            min_m = int(marg.min())
            wx = int(xs_all[int(np.argmin(marg))])
            worst_r = float(np.max(abs_err.astype(np.float64) / wd.tol.astype(np.float64)))
            n_fail = int(np.count_nonzero(marg < 0))
            if min_m > 0:
                eps = math.pi * (min_m * (2.0 ** -64)) / n_rots
                t_per_rot = 0.56 * math.log2(1.0 / eps) + 5.3
                c_rot = n_rots * t_per_rot / 4.0
            else:
                t_per_rot = 999.0; c_rot = 9999.0
            print(
                f"  [{n_rots}r]: fail={n_fail:6d} | min_m={min_m:14,d} (x={wx:7d}) | "
                f"worst_r={worst_r:.6f} | T/rot={t_per_rot:.4f} | C_rot={c_rot:.3f} [{time.perf_counter()-t1:.1f}s]",
                flush=True,
            )
            if n_fail == 0:
                out_json = {
                    "arch": f"D36-B18-{rule1}",
                    "r1": 18, "F1": 5, "rule1": rule1, "r2": 18, "F2": 1, "cl": cl,
                    "n_rots": n_rots,
                    "min_margin_u64": min_m,
                    "worst_x": wx,
                    "worst_ratio": worst_r,
                    "t_per_rot": t_per_rot,
                    "c_rot_tof_eq": c_rot,
                    "angles_hex": [ang_hex[r.j] for r in wd.rots],
                    "angles_u128": [str(int(ang_hex[r.j], 16)) for r in wd.rots],
                }
                p = f"angles_d36_b18_{rule1}_{n_rots}r.json"
                with open(p, "w") as fp:
                    json.dump(out_json, fp, indent=2)
                print(f"    -> SAVED {p}!", flush=True)

    print(f"\nAll done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
