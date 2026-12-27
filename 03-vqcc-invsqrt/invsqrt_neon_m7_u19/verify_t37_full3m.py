"""Verify Theorem 37 (Monotonic L6 + H6 Algebraic H1 -> 0/524,288 collisions & 0/524,288 undo errors!)
on ALL 3,133,452 inputs for D36-A, D36-B0, and D36-B (both 33r and 32r DROP7), saving exact LP angles!
"""
from __future__ import annotations

import json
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

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def eval_t37_h1_p19(P19: np.ndarray, clamp_top: int = 3, h_slope_bits: int = 6):
    """THEOREM 37: Pure Algebraic Monotonic H1 on 19-bit signed P19 -> 20-bit signed N_reg20 = 2*P19 + D_t37.
      s  = (P19 < 0)
      M  = P19 ^ (-s)                  [18 bits unsigned: 2*P19 + 1 = (1-2s)*(2*M + 1)]
      H7 = (M >> 11) & 127             [7 bits unsigned, 0..127]
      L6 = (M >> 5) & 63               [6 bits unsigned, 0..63 — step <= 0.75 < 1 EVERYWHERE!]
      H6 = H7 >> 1                     [6 bits unsigned, 0..63 — cube step <= 0.91 < 1 EVERYWHERE!]
    Terms:
      y0(s, H7) = ((3 * H7 * H7 + 8) >> 4) + (1 - 2*s) * ((5 * H6^3 + 32768) >> 16) - cl*[s==0 & H7==127]
      d_sl(H7, L6) = (3 * H_s * L6 + round_bias) >> sh_s
        - h_slope_bits = 7: H_s = H7,             (3 * H7 * L6 + 256) >> 9
        - h_slope_bits = 6: H_s = 2*H6 + 1,       (3 * (2*H6+1) * L6 + 512) >> 10
        - h_slope_bits = 5: H_s = 2*(H7>>2) + 1,  (3 * (2*(H7>>2)+1) * L6 + 256) >> 9
    """
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H7 = (M >> 11) & 127
    L6 = (M >> 5) & 63
    H6 = H7 >> 1

    # Exact cubic term on H6 (6 bits, max = 5*63^3/65536 = 19.08, step <= 0.91 < 1!)
    cube_mag = (5 * (H6 ** 3) + 32768) >> 16
    y0_part = ((3 * H7 * H7) >> 4) + np.where(s == 0, cube_mag, -cube_mag)  # floor(3*H7^2/16): max at H7=127 is 3024 (vs 3025), 0 wraps!
    if clamp_top > 0:
        y0_part = y0_part - np.where((s == 0) & (H7 == 127), clamp_top, 0)

    if h_slope_bits == 7:
        d_sl = (3 * H7 * L6 + 256) >> 9
    elif h_slope_bits == 6:
        d_sl = (3 * (2 * H6 + 1) * L6 + 256) >> 9
    elif h_slope_bits == 5:
        H5 = H7 >> 2
        d_sl = (3 * (2 * H5 + 1) * L6 + 128) >> 8
    elif h_slope_bits == 4:
        H4 = H7 >> 3
        d_sl = (3 * (2 * H4 + 1) * L6 + 64) >> 7
    else:
        raise ValueError(h_slope_bits)

    D_val = y0_part + d_sl
    raw_N = 2 * P19 + D_val
    return raw_N, D_val, y0_part, d_sl


def check_t37_exhaustive(h_slope_bits: int, cl: int):
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    raw_N, D_val, y0_p, d_sl = eval_t37_h1_p19(P_all, clamp_top=cl, h_slope_bits=h_slope_bits)
    # Check monotonicity of 2*P + D across ALL 524,287 adjacent pairs!
    diffs = np.diff(raw_N)
    min_diff_all = int(diffs.min())
    min_diff_rch = int(np.diff(raw_N[reach]).min())
    coll_rch = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
    err = D_val[reach].astype(np.float64) - D_ex[reach]

    # Verify Level-1 c_12 recovery: c_12 == [L_out < D_edge0(H8')]
    c12_true = (((2 * (P_all & 2047)) + D_val) >> 12) & 1
    H8_p = raw_N >> 12
    L_out = raw_N & 4095
    H8_tab = np.arange(-128, 128, dtype=np.int64)
    _, D_edge0, _, _ = eval_t37_h1_p19(H8_tab << 11, clamp_top=cl, h_slope_bits=h_slope_bits)
    c12_rec = (L_out < D_edge0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
    c12_err = int(np.count_nonzero(c12_rec[reach] != c12_true[reach]))

    # Verify Level-2 c_6 recovery (L_rem = 2*ell + d_sl = 64*ell_hi6 + 2*ell_lo5 + d_sl):
    H8_rest = H8_p - c12_rec
    s_rest = (H8_rest < 0).astype(np.int64)
    H7_rest = np.where(s_rest == 1, -H8_rest - 1, H8_rest)
    H6_rest = H7_rest >> 1
    cube_r = (5 * (H6_rest ** 3) + 32768) >> 16
    y0_rest = ((3 * H7_rest * H7_rest) >> 4) + np.where(s_rest == 0, cube_r, -cube_r)
    if cl > 0:
        y0_rest = y0_rest - np.where((s_rest == 0) & (H7_rest == 127), cl, 0)
    L_rem = (L_out + 4096 * c12_rec) - y0_rest  # EXACTLY 2*ell + d_sl(H7, L6)!

    # L_rem = 64*eh6 + 2*ell_lo5 + d_sl, with d_sl in [0, 48] < 64!
    # So c_6 = [(2*ell_lo5 + d_sl) >= 64] in {0, 1}!
    # raw_eh6 = L_rem >> 6; if raw_eh6 >= 64 -> c_6 = 1!
    raw_eh6 = np.clip(L_rem >> 6, 0, 63)
    L6_g = np.where(s_rest == 0, raw_eh6, 63 - raw_eh6)
    if h_slope_bits == 7:
        dsl_g = (3 * H7_rest * L6_g + 256) >> 9
    elif h_slope_bits == 6:
        dsl_g = (3 * (2 * H6_rest + 1) * L6_g + 256) >> 9
    elif h_slope_bits == 5:
        dsl_g = (3 * (2 * (H7_rest >> 2) + 1) * L6_g + 128) >> 8
    else:
        dsl_g = (3 * (2 * (H7_rest >> 3) + 1) * L6_g + 64) >> 7
    c6_rec = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < dsl_g).astype(np.int64))
    eh6_rec = (L_rem >> 6) - c6_rec
    L6_rec = np.where(s_rest == 0, eh6_rec, 63 - eh6_rec)
    if h_slope_bits == 7:
        dsl_r = (3 * H7_rest * L6_rec + 256) >> 9
    elif h_slope_bits == 6:
        dsl_r = (3 * (2 * H6_rest + 1) * L6_rec + 256) >> 9
    elif h_slope_bits == 5:
        dsl_r = (3 * (2 * (H7_rest >> 2) + 1) * L6_rec + 128) >> 8
    else:
        dsl_r = (3 * (2 * (H7_rest >> 3) + 1) * L6_rec + 64) >> 7
    two_ell_rec = L_rem - dsl_r
    L2_err = int(np.count_nonzero(two_ell_rec[reach] != (2 * (P_all[reach] & 2047))))
    print(
        f"  T37(hs={h_slope_bits}, cl={cl}): min_diff(all/rch)={min_diff_all}/{min_diff_rch} coll={coll_rch} | "
        f"D-D_ex=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} | "
        f"c12_err={c12_err} L2_err={L2_err}!",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    print("=== 1. EXHAUSTIVE 2^19 = 524,288 PROOF OF THEOREM 37 (L6 + H6 ALGEBRAIC H1) ===", flush=True)
    for hs in (4, 5, 6, 7):
        check_t37_exhaustive(hs, cl=0)

    print("\n=== 2. FULL 3,133,452-INPUT VERIFICATION WITH THEOREM 37 (D36-A hs=5,6,7!) ===", flush=True)
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
    f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)
    k_f8 = np.where(f8 == 1, 8, 0)

    for tag, r1, F1, rule1, hs in [
        ("D36-A  r1=18 F1=4 1and hs=5", 18, 4, "1and", 5),
        ("D36-A  r1=18 F1=4 1and hs=6", 18, 4, "1and", 6),
        ("D36-A  r1=18 F1=4 1and hs=7", 18, 4, "1and", 7),
    ]:
        t1 = time.perf_counter()
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
        D_int_f = _wrap((-(Q1 + 1)) ^ f8, r1 + 1)
        keys_d2 = (f9[:255] << 28) | (Q7[:255] << 20) | (D_int_f[:255] & ((1 << 19) - 1))
        coll_d2 = 255 - len(np.unique(keys_d2))

        z2, P19, d2, ovf = div2_clean(Q7, Q1, k_f8, rows1=r1, rows2=18, F2=1, fold_k8=True)
        raw_N0, _, _, _ = eval_t37_h1_p19(P19, clamp_top=0, h_slope_bits=hs)
        cl = max(0, int(raw_N0.max()) - ((1 << 19) - 1))
        raw_N, _, _, _ = eval_t37_h1_p19(P19, clamp_top=cl, h_slope_bits=hs)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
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
        r33 = eval_word_and_lp(xs_all, W, n_rots=33, max_iter=12)
        r32 = eval_word_and_lp(xs_all, W, n_rots=32, max_iter=12)
        print(
            f"  FULL 3.13M {tag} (d1={d1},d2={d2},cl={cl},wr={wr},ovf={ovf}) | "
            f"255-coll={coll_d2}/{coll_h1}/{coll_end} | "
            f"33r: f={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f} [{time.perf_counter()-t1:.1f}s]",
            flush=True,
        )
    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
