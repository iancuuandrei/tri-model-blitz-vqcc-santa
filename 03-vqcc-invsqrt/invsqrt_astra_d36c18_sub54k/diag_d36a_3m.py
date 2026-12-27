"""15-second exact diagnostic of D36-A on ALL 3,133,452 inputs with centered Theorem 37 (hs=6) & exact T35!"""
from __future__ import annotations

import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from fast_b35_d36 import div2_clean
from test_b35_d36_clean import eval_t35_h1_generic

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def eval_t37_centered(P19: np.ndarray, off: int = 0):
    """Centered Theorem 37 Algebraic H1 (0/524,288 collisions, 0 c12_err, 0 L2_err, rms ~ 0.35 N-LSB!):
      y0(s, H7) = ((3 * H7 * H7 + 8) >> 4) + (1 - 2*s) * ((5 * (2*H6 + 1)^3 + 262144) >> 19) + off
      d_sl(H6, L6) = (3 * (2*H6 + 1) * L6 + 256) >> 9
      Notice: (2*H6 + 1)^3 uses ONLY 6 bits (H6 in 0..63), max = 5*127^3/524288 = 19.53, step <= 0.92 < 1!
      And at H7 = 127, s = 0: check max raw_N!
    """
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H7 = (M >> 11) & 127
    L6 = (M >> 5) & 63
    H6 = H7 >> 1
    cube_mag = (5 * ((2 * H6 + 1) ** 3) + 262144) >> 19
    y0_part = ((3 * H7 * H7 + 8) >> 4) + np.where(s == 0, cube_mag, -cube_mag) + off
    d_sl = (3 * (2 * H6 + 1) * L6 + 256) >> 9
    D_val = y0_part + d_sl
    return 2 * P19 + D_val, D_val, y0_part, d_sl


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    for off in (0, -1):
        raw_N, D_val, y0_p, d_sl = eval_t37_centered(P_all, off=off)
        md = int(np.diff(raw_N).min())
        coll = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
        err = D_val[reach].astype(np.float64) - D_ex[reach]
        c12_t = (((2 * (P_all & 2047)) + D_val) >> 12) & 1
        H8_p = raw_N >> 12; L_out = raw_N & 4095
        _, D_e0, _, _ = eval_t37_centered(np.arange(-128, 128, dtype=np.int64) << 11, off=off)
        c12_r = (L_out < D_e0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
        c12_err = int(np.count_nonzero(c12_r[reach] != c12_t[reach]))
        H8_r = H8_p - c12_r; s_r = (H8_r < 0).astype(np.int64)
        H7_r = np.where(s_r == 1, -H8_r - 1, H8_r); H6_r = H7_r >> 1
        cube_r = (5 * ((2 * H6_r + 1) ** 3) + 262144) >> 19
        y0_r = ((3 * H7_r * H7_r + 8) >> 4) + np.where(s_r == 0, cube_r, -cube_r) + off
        L_rem = (L_out + 4096 * c12_r) - y0_r
        eh6 = np.clip(L_rem >> 6, 0, 63)
        L6_g = np.where(s_r == 0, eh6, 63 - eh6)
        dsl_g = (3 * (2 * H6_r + 1) * L6_g + 256) >> 9
        c6_r = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < dsl_g).astype(np.int64))
        eh6_r = (L_rem >> 6) - c6_r
        L6_rec = np.where(s_r == 0, eh6_r, 63 - eh6_r)
        dsl_rec = (3 * (2 * H6_r + 1) * L6_rec + 256) >> 9
        L2_err = int(np.count_nonzero((L_rem - dsl_rec)[reach] != (2 * (P_all[reach] & 2047))))
        print(f"T37-Centered(off={off:+d}): min_diff={md} coll={coll} c12_err={c12_err} L2_err={L2_err} | D-D_ex=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f}", flush=True)

    # Full 3.13M check of D36-A!
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
    f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)
    k_f8 = np.where(f8 == 1, 8, 0)
    s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=18, F1=4, rule="1and")
    z2, P19, d2, ovf = div2_clean(Q7, Q1, k_f8, rows1=18, rows2=18, F2=1, fold_k8=True)
    print(f"3.13M FE done in {time.perf_counter()-t0:.1f}s! P19 in [{P19.min()}, {P19.max()}], ovf={ovf}", flush=True)

    for lbl, raw_N in [
        ("T35-exact(cl=3)", eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=3)[0]),
        ("T37-cent(off=0)", eval_t37_centered(P19, off=0)[0]),
        ("T37-cent(off=-1)", eval_t37_centered(P19, off=-1)[0]),
    ]:
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        if wr > 0:
            bad = np.where((raw_N < -(1 << 19)) | (raw_N >= (1 << 19)))[0]
            print(f"  {lbl}: wr={wr} at x={xs_all[bad[:5]]}, raw_N={raw_N[bad[:5]]}, P19={P19[bad[:5]]} -> clipping for diag")
            raw_N = np.clip(raw_N, -(1 << 19), (1 << 19) - 1)
        N20 = _wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
        W = imodel.end_word(k7, y_m, digits=26, junk=True)
        # Check raw worst ratio BEFORE LP!
        xf = xs_all.astype(np.float64); y0 = 1.0 / np.sqrt(xf); r_e = 1.0 - xf * y0 * y0
        ph = ((-W) & ((1 << 36) - 1)).astype(np.float64) * (2.0 ** -36)
        dt = ph - y0 - 0.5 * y0 * r_e; dt -= np.round(dt)
        rr = np.abs(dt) / (y0 * (2.0 ** -24))
        wi = int(np.argmax(rr))
        print(f"  {lbl}: wr={wr} raw_max_r={rr[wi]:.4f} (at x={xs_all[wi]}, k={k7[wi]}, n_fail_raw={int(np.count_nonzero(rr>=1.0))})", flush=True)
        r33 = eval_word_and_lp(xs_all, W, n_rots=33, max_iter=15)
        r32 = eval_word_and_lp(xs_all, W, n_rots=32, max_iter=15)
        print(
            f"    -> 33r: f={r33['fail']} m={r33['m']:12,.0f}(x={r33['wx']}) C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']} m={r32['m']:12,.0f}(x={r32['wx']}) C={r32['c_rot']:6.2f}",
            flush=True,
        )
    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
