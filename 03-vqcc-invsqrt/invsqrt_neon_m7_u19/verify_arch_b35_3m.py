"""Verify FULL 3,133,452-input ARCH B-35 (Q=35, m=7, delta/d + 17-row DIV2 + Theorem 35 H1 with H8=+127 clamp)
INCLUDING x = 1..63, and save exact LP angles for BOTH 33 rotations and 32 rotations (DROP7)!
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, div2_from_q1_trunc_fixed, _wrap
from test_theorem35_h1 import build_t35_h1_tables


def eval_t35_clamped(P18: np.ndarray, y0: np.ndarray, slope: np.ndarray, b_l: int = 5):
    """Theorem 35 H1 with top bin H8=+127 clamped by -1 (y0[255] -= 1) so 2*P18 + D_val <= 262,143 (0 wraps!)."""
    y0_c = y0.copy()
    sl_c = slope.copy()
    y0_c[255] -= 1  # shifts ONLY top bin P18 >= 130048 by -1 => max N = 262,143 < 2^18!
    H8 = P18 >> 10
    idx = H8 + 128
    ell = P18 & 1023
    ell_hi = ell >> (10 - b_l)
    d_sl = (sl_c[idx] * ell_hi + (1 << (b_l - 1))) >> b_l
    D_val = y0_c[idx] + d_sl
    raw_N = 2 * P18 + D_val
    return raw_N, D_val


def main():
    t0 = time.perf_counter()
    y0, slope = build_t35_h1_tables()

    # 1. Verify 0 collisions & 0 c_11 errors on ALL 2^18 with H8=127 clamp!
    P_all = np.arange(-(1 << 17), 1 << 17, dtype=np.int64)
    reach = (P_all >= -130_815) & (P_all <= 130_308)
    raw_all, D_all = eval_t35_clamped(P_all, y0, slope, b_l=5)
    wr_rch = int(np.count_nonzero((raw_all[reach] < -(1 << 18)) | (raw_all[reach] >= (1 << 18))))
    coll_rch = int(np.sum(reach)) - len(np.unique(raw_all[reach]))
    y0_c = y0.copy(); y0_c[255] -= 1
    c11 = (((2 * (P_all & 1023)) + D_all) >> 11) & 1
    H8p = raw_all >> 11
    Lp = raw_all & 2047
    c11_rec = (Lp < y0_c[np.clip(H8p + 128, 0, 255)]).astype(np.int64)
    c11_err = int(np.count_nonzero(c11_rec[reach] != c11[reach]))
    print(f"T35 CLAMPED CHECK (reach): wr={wr_rch}, coll={coll_rch}, c11_err={c11_err}!", flush=True)

    # 2. Full 3,133,452 inputs INCLUDING x=1..63!
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    for r1, F1, F2 in [(18, 5, 1), (18, 4, 1), (18, 4, 2)]:
        s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule="1and")
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=r1, rows2=17, F2=F2, fold_k8=True)
        raw_N, D_val = eval_t35_clamped(P18, y0, slope, b_l=5)
        wr = int(np.count_nonzero((raw_N < -(1 << 18)) | (raw_N >= (1 << 18))))
        # Check BOTH with k==9 XORed on bit 0 AND without (remember x=4..15 only 12 inputs!):
        Nreg = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 19)
        y_bm, _ = f.bm_u19_fast(Q7, Nreg, tail=8, mode="1wire_frac")
        n_y2 = int(np.count_nonzero(y_bm[2] != 0))
        W = f.build_word_36(k7, y_bm, digits=26)
        r33 = eval_word_and_lp(xs_all, W, n_rots=33, max_iter=15)
        r32 = eval_word_and_lp(xs_all, W, n_rots=32, max_iter=15)
        print(
            f"  FULL 3.13M ALL-x (r1={r1} F1={F1} F2={F2} d1={tof1} d2={tof2}): wr={wr} y2={n_y2} raw={r33['raw_r']:.3f}(x={r33['raw_wx']}) | "
            f"33r: f={r33['fail']} m={r33['m']:12,.0f}(x={r33['wx']}) C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
            flush=True,
        )
    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
