"""Blazing-fast (<10s) exact check of ALL Theorem-36-clean configs for ARCH B-35 (Q=35) and ARCH D-36 (Q=36)!"""
from __future__ import annotations

import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from test_b35_d36_clean import bm_u19_0frac_r25, eval_t35_h1_generic

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def div2_clean(Q: np.ndarray, Q1: np.ndarray, k: np.ndarray, rows1: int, rows2: int, F2: int, fold_k8: bool = True):
    d = 2 * Q + 1
    D_int = -(Q1 + 1)
    if fold_k8:
        D_int = _wrap(D_int ^ (k >= 8).astype(np.int64), rows1 + 1)
    # V in units of 2^{-F2} of D_int; exact top bit width after row j is (rows1 + 2 - j + F2) when F2=0?
    # Check: |V_0| <= 0.501 * 2^{rows1 + F2}. After j rows, |V_j| < d * 2^{rows1 - 9 - j + F2} < 2^{rows1 - j + F2}.
    # Signed integer in (-2^b, +2^b) needs (b + 1) bits => (rows1 + 1 - j + F2) bits!
    # For j >= 10 when truncated + cin can touch +-2^{b}, check wrap vs no-wrap!
    V = ((2 * D_int + 1).astype(np.int64) << (F2 - 1)) if F2 >= 1 else D_int.astype(np.int64).copy()
    z = {1: (V < 0).astype(np.int64)}
    z_ref = None
    fwd_tof = 0
    sh_top_D = rows1 - 10
    ovf_cnt = 0
    for j in range(1, rows2 + 1):
        sh = sh_top_D + 1 - j
        zj = z[j]
        if sh >= -F2:
            T = d << (sh + F2)
            cin = 0
            p = sh
            fwd_tof += 8
        else:
            p = -F2
            i_lo = p - sh
            T = (d >> i_lo) << (p + F2)
            n_var = max(0, 8 - i_lo)
            if i_lo == 1:
                cin = zj; fwd_tof += n_var + 1
            elif i_lo == 2:
                cin = 1 - zj; z_ref = zj; fwd_tof += n_var + 1
            else:
                d_m1 = (d >> (i_lo - 1)) & 1 if (i_lo - 1) <= 8 else 0
                d_m2 = (d >> (i_lo - 2)) & 1 if (i_lo - 2) <= 8 else 0
                if i_lo <= 7:
                    cin = np.where(zj == z_ref, d_m2, d_m1); fwd_tof += n_var + 2
                else:
                    cin = d_m1; fwd_tof += n_var + 1
        V = V - (1 - 2 * zj) * (T + (cin << (p + F2)))
        w_need = max(rows1 + 1 - j + F2, 1)
        ovf_cnt += int(np.count_nonzero((V < -(1 << (w_need - 1))) | (V >= (1 << (w_need - 1)))))
        V = _wrap(V, w_need)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P, fwd_tof, ovf_cnt


def fast_eval(xs, W, label):
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    r_err = 1.0 - xf * (y0 * y0)
    ph = ((-W) & ((np.int64(1) << 36) - 1)).astype(np.float64) * (2.0 ** -36)
    dt = ph - y0 - 0.5 * y0 * r_err
    dt -= np.round(dt)
    rr = np.abs(dt) / (y0 * (2.0 ** -24))
    max_r = float(rr.max())
    wx = int(xs[int(np.argmax(rr))])
    if max_r > 2.5:
        print(f"  {label} | RAW FAIL max_r={max_r:.3f} at x={wx} (skip LP)", flush=True)
        return
    r33 = eval_word_and_lp(xs, W, n_rots=33, max_iter=8)
    r32 = eval_word_and_lp(xs, W, n_rots=32, max_iter=8)
    print(
        f"  {label} | raw={max_r:.3f} | "
        f"33r: f={r33['fail']:2d} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
        f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)

    print("=== 1. ARCH B-35 (Q=35, P18 -> N_reg19, 23-wire 0frac MAIN!) ===", flush=True)
    for tag, r1, F1, r2, F2, inc8 in [
        ("B35-A r1=17 F1=4 | r2=17 F2=1 (1+1 XOR) t8", 17, 4, 17, 1, True),
        ("B35-B r1=18 F1=4 | r2=17 F2=0 (0+1 XOR) t8", 18, 4, 17, 0, True),
        ("B35-C r1=18 F1=5 | r2=17 F2=0 (1+1 XOR) t8", 18, 5, 17, 0, True),
        ("B35-D r1=18 F1=4 | r2=17 F2=1 (0+2w)    t8", 18, 4, 17, 1, True),
        ("B35-E r1=18 F1=5 | r2=17 F2=1 (1+2w)    t8", 18, 5, 17, 1, True),
        ("B35-A r1=17 F1=4 | r2=17 F2=1 (1+1 XOR) t7", 17, 4, 17, 1, False),
    ]:
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule="1and")
        z2, P18, d2, ovf = div2_clean(Q7, Q1, k7, rows1=r1, rows2=r2, F2=F2, fold_k8=True)
        raw_N, _, _, _ = eval_t35_h1_generic(P18, bits_P=18, b_l=5, clamp_top=0)
        ex_hi = int(raw_N.max()) - ((1 << 18) - 1)
        clamp = max(0, ex_hi)
        raw_N, _, _, _ = eval_t35_h1_generic(P18, bits_P=18, b_l=5, clamp_top=clamp)
        wr = int(np.count_nonzero((raw_N < -(1 << 18)) | (raw_N >= (1 << 18))))
        Nreg = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 19)
        y_bm, _ = bm_u19_0frac_r25(Q7, Nreg, include_t8=inc8)
        W = f.build_word_36(k7, y_bm, digits=26)
        fast_eval(xs_samp, W, f"{tag} (d1={d1},d2={d2},ovf={ovf},cl={clamp},wr={wr})")

    print("\n=== 2. ARCH D-36 (Q=36, P19 -> N_reg20, 24-wire MAIN!) ===", flush=True)
    for tag, r1, F1, r2, F2 in [
        ("D36-0 r1=18 F1=4 | r2=18 F2=0 (0+0 XOR!)", 18, 4, 18, 0),
        ("D36-A r1=18 F1=4 | r2=18 F2=1 (0+1 XOR!)", 18, 4, 18, 1),
        ("D36-B r1=18 F1=5 | r2=18 F2=1 (1+1 XOR!)", 18, 5, 18, 1),
        ("D36-C r1=17 F1=4 | r2=18 F2=1 (1+0 XOR!)", 17, 4, 18, 1),
    ]:
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule="1and")
        z2, P19, d2, ovf = div2_clean(Q7, Q1, k7, rows1=r1, rows2=r2, F2=F2, fold_k8=True)
        raw_N, _, _, _ = eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=0)
        ex_hi = int(raw_N.max()) - ((1 << 19) - 1)
        clamp = max(0, ex_hi)
        raw_N, _, _, _ = eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=clamp)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        N20 = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 20)
        y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
        W = f.build_word_36(k7, y_m, digits=26)
        fast_eval(xs_samp, W, f"{tag} (d1={d1},d2={d2},ovf={ovf},cl={clamp},wr={wr})")

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
