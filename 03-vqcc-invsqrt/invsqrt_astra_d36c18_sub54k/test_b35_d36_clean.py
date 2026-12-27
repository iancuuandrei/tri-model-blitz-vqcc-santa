"""Fast (<20s) exact check of ALL Theorem-36-clean (<=1 pure-XOR bottom wire per stage!) configs for:
  1. ARCH B-35 (Q=35, m=7, delta/d DIV1 + 17-row DIV2 -> P18 -> T35 H1 -> N_reg19 -> 23-wire 0frac MAIN!)
  2. ARCH D-36 (Q=36, m=7, delta/d DIV1 + 18-row DIV2 -> P19 -> T35 H1 -> N_reg20 -> 24-wire 0frac MAIN!)
Tests both 33 rotations and 32 rotations (DROP7), plus exact 0-wrap clamping and small-x folding!
"""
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
from test_theorem28_arch_b35 import div1_delta_d_trunc, div2_from_q1_trunc_fixed, _wrap
from test_theorem35_h1 import build_t35_h1_tables

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def bm_u19_0frac_r25(Q: np.ndarray, Nreg19: np.ndarray, include_t8: bool = True):
    """Exact 23-wire (0 fractional wires!) MAIN for N = 2^26 + N_reg19 (top = 17, tail = 7 or 8).
    Uses exact 19ac00a3612d / r25 tail carry rules at pos = 0 (ZERO fractional wires, L = 23 wires -> Q = 35!):
      t = 17..0: exact (18 rows: y1=y2=0, y3..y5 early-sign, t=12..0 = 13 full rows of 8 Tof)
      t = -1: cin = y
      t = -2: cin = 1 - y, yref = y
      t = -3, -4: cin = d[-2-t] if y == yref else d[-1-t]
      t = -5: cin = d[-1-t] | (y ^ yref ^ d[-2-t])
      t = -6: cin = d[-1-t]
      t = -7: cin = d[-t] (into pos 1)
      (and if include_t8: t = -8: 1-bit sign from pos 1..2? Wait: t=-7 already gives y[26], t=-8 gives y[27]!)
    """
    d = 2 * Q + 1
    V = (np.int64(1) << 26) + Nreg19.astype(np.int64)
    y = {1: np.zeros(len(V), dtype=np.int64)}
    j = 1
    for t in range(17, -1, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)

    def dbit(i: int):
        if i < 0 or i > 8:
            return np.zeros_like(Q)
        return (d >> i) & 1

    # Tail t = -1 .. -8 on pos >= 0 (0 fractional wires!)
    yref = None
    tail = 8 if include_t8 else 7
    for t in range(-1, -1 - tail, -1):
        sp = 10 + t  # t=-1 -> 9 (pos 0..8), ..., t=-7 -> 3 (pos 0..2), t=-8 -> 2 (pos 0..1)
        p = 1 if t == -8 else 0
        yc = y[j]
        if t == -2:
            yref = yc
        i_lo = p - t
        T = (d >> i_lo) << p
        if t == -1:
            cin = yc
        elif t == -2:
            cin = 1 - yc
        elif t in (-3, -4):
            cin = np.where(yc == yref, dbit(-2 - t), dbit(-1 - t))
        elif t == -5:
            cin = dbit(-1 - t) | (yc ^ yref ^ dbit(-2 - t))
        elif t == -6:
            cin = dbit(-1 - t)
        elif t == -7:
            cin = dbit(-1 - t)
        else:  # t == -8, p == 1
            cin = dbit(-t)  # bit at pos 0 = d[8] = 1
        V = _wrap(V - (1 - 2 * yc) * (T + (cin << p)), max(sp, 1))
        j += 1
        y[j] = (V < 0).astype(np.int64)
    if not include_t8:
        y[27] = np.zeros_like(Q)
    return y, V


def eval_t35_h1_generic(P: np.ndarray, bits_P: int, b_l: int = 5, clamp_top: int = 2):
    """Theorem 35 piecewise-linear H1 for BOTH P18 (bits_P=18, N=2^26+N_reg19) and P19 (bits_P=19, N=2^27+N_reg20).
    H8 = P >> (bits_P - 8) in [-128..127], ell = P & ((1 << (bits_P - 8)) - 1).
    """
    sh_lo = bits_P - 8  # 10 for P18, 11 for P19
    scale_N = float(1 << (bits_P + 8))  # 2^26 for P18, 2^27 for P19
    H_vals = np.arange(-128, 128, dtype=np.int64)
    step_2P = 1 << (sh_lo + 1)  # 2048 for P18, 4096 for P19

    def d_cont(twoP_plus_1):
        Pf = twoP_plus_1.astype(np.float64)
        eps = -2.0 * Pf / scale_N
        return scale_N * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    y0 = np.floor(d_cont(step_2P * H_vals + 1) + 0.5).astype(np.int64)
    y1 = np.floor(d_cont(step_2P * (H_vals + 1) + 1) + 0.5).astype(np.int64)
    slope = y1 - y0
    y0[255] -= clamp_top
    slope[255] = max(0, slope[255] - clamp_top)

    H8 = P >> sh_lo
    idx = H8 + 128
    ell = P & ((1 << sh_lo) - 1)
    ell_hi = ell >> (sh_lo - b_l)
    d_sl = (slope[idx] * ell_hi + (1 << (b_l - 1))) >> b_l
    D_val = y0[idx] + d_sl
    raw_N = 2 * P + D_val
    return raw_N, D_val, y0, slope


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)

    print("=== 1. ARCH B-35 (Q=35, STRICT THEOREM-36 CLEAN: <=1 PURE-XOR WIRE PER STAGE, 0FRAC 23-WIRE MAIN!) ===", flush=True)
    # Test:
    #   (A) r1=17 F1=4 (19w -> 18s + 1 pure-XOR) + r2=17 F2=1 (19w -> 18s + 1 pure-XOR)
    #   (B) r1=18 F1=4 (19w -> 19s + 0 leftover!) + r2=17 F2=0 (19w -> 18s + 1 pure-XOR)
    #   (C) r1=18 F1=5 (20w -> 19s + 1 pure-XOR) + r2=17 F2=0 (19w -> 18s + 1 pure-XOR)
    # Also test BOTH 0frac MAIN (L=23 wires -> Q=35!) and 1wire_frac MAIN (reference)!
    for label, r1, F1, r2, F2, clamp_top in [
        ("B35-A: r1=17 F1=4 | r2=17 F2=1 (1+1 XOR)", 17, 4, 17, 1, 3),
        ("B35-B: r1=18 F1=4 | r2=17 F2=0 (0+1 XOR)", 18, 4, 17, 0, 3),
        ("B35-C: r1=18 F1=5 | r2=17 F2=0 (1+1 XOR)", 18, 5, 17, 0, 2),
        ("B35-ref: r1=18 F1=5 | r2=17 F2=1 (2w DIV2)", 18, 5, 17, 1, 2),
    ]:
        s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule="1and")
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=r1, rows2=r2, F2=F2, fold_k8=True)
        raw_N, _, _, _ = eval_t35_h1_generic(P18, bits_P=18, b_l=5, clamp_top=clamp_top)
        wr = int(np.count_nonzero((raw_N < -(1 << 18)) | (raw_N >= (1 << 18))))
        Nreg = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 19)
        for bm_lbl, inc8 in [("0frac_t8(Q35)", True), ("0frac_t7(Q35)", False)]:
            y_bm, _ = bm_u19_0frac_r25(Q7, Nreg, include_t8=inc8)
            W = f.build_word_36(k7, y_bm, digits=26)
            r33 = eval_word_and_lp(xs_samp, W, n_rots=33, max_iter=10)
            r32 = eval_word_and_lp(xs_samp, W, n_rots=32, max_iter=10)
            print(
                f"  {label} | {bm_lbl} (d1={tof1:3d},d2={tof2:3d}) wr={wr} | "
                f"33r: f={r33['fail']:3d} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
                f"32r: f={r32['fail']:3d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
                flush=True,
            )

    print("\n=== 2. ARCH D-36 (Q=36, STRICT THEOREM-36 CLEAN: <=1 PURE-XOR WIRE PER STAGE, 24-WIRE MAIN!) ===", flush=True)
    #   (A) r1=18 F1=4 (19w -> 19s + 0 leftover!) + r2=18 F2=0 (19w -> 19s + 0 leftover!!)
    #   (B) r1=18 F1=4 (19w -> 19s + 0 leftover!) + r2=18 F2=1 (20w -> 19s + 1 pure-XOR)
    #   (C) r1=18 F1=5 (20w -> 19s + 1 pure-XOR) + r2=18 F2=1 (20w -> 19s + 1 pure-XOR)
    for label, r1, F1, r2, F2, clamp_top in [
        ("D36-0: r1=18 F1=4 | r2=18 F2=0 (0+0 XOR!)", 18, 4, 18, 0, 5),
        ("D36-A: r1=18 F1=4 | r2=18 F2=1 (0+1 XOR)",  18, 4, 18, 1, 4),
        ("D36-B: r1=18 F1=5 | r2=18 F2=1 (1+1 XOR)",  18, 5, 18, 1, 3),
    ]:
        s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule="1and")
        z2, P19, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=r1, rows2=r2, F2=F2, fold_k8=True)
        raw_N, _, _, _ = eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=clamp_top)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        N20 = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 20)
        y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
        W = f.build_word_36(k7, y_m, digits=26)
        r33 = eval_word_and_lp(xs_samp, W, n_rots=33, max_iter=10)
        r32 = eval_word_and_lp(xs_samp, W, n_rots=32, max_iter=10)
        print(
            f"  {label} (d1={tof1:3d},d2={tof2:3d}) wr={wr} | "
            f"33r: f={r33['fail']:3d} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']:3d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
            flush=True,
        )

    print(f"\nDone in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
