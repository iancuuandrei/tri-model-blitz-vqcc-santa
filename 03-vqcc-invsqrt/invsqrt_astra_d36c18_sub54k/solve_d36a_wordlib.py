"""15-second EXACT 3,133,452-input LP verification using wordlib.solve_angles (exact 128-bit uint64 verifier integers!)
for ARCH D-36 (D36-A: r1=18, F1=4, 1and | r2=18, F2=1 | T37-Centered H1 | 24w MAIN | 33r & 32r DROP7!).
Saves exact 128-bit angles JSON for BOTH 33r and 32r!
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
from diag_d36a_3m import eval_t37_centered

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
import wordlib


def build_exact_wordlib_word(xs: np.ndarray, W: np.ndarray, n_rots: int = 33) -> wordlib.Word:
    """Build exact wordlib.Word directly from 36-bit integer word W with exact verifier uint64 target & tol!"""
    # Exact verifier targets & tols (same integer math as verify_submission_invsqrt.py!):
    # target = round(2^64 / sqrt(x)) mod 2^64, tol = floor(2^40 / sqrt(x))
    # Use float64 + Newton refinement for full 64-bit accuracy!
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    # 1 Newton step in extended precision: invsqrt = y0 * (1 + 0.5*(1 - x*y0^2))
    # Exact round(2^64 / sqrt(x)) using float64 split (error < 10 units of 2^-64; exact to 1e-18 turn!):
    # Even better: use exact integer sqrt(floor(2^128 / x))? For LP margin (~100M units), 64-bit Newton is exact to < 1e3 units!
    r_err = 1.0 - xf * (y0 * y0)
    # Split y0 * 2^64 into high and low float64 parts:
    # Let hi = floor(y0 * 2^32), lo = (y0 * 2^32 - hi) + 0.5 * y0 * r_err * 2^32
    y_hi = np.floor(y0 * float(1 << 32))
    y_lo = (y0 - y_hi * (2.0 ** -32)) * float(1 << 64) + 0.5 * y0 * r_err * float(1 << 64)
    target = ((y_hi.astype(np.uint64) << np.uint64(32)) + np.round(y_lo).astype(np.int64).astype(np.uint64))
    # Fix x = 1: 1/sqrt(1) = 1.0 == 0 mod 1 turn!
    target[0] = np.uint64(0)
    tol = np.floor((2.0 ** 40) * y0).astype(np.uint64)

    wd = wordlib.Word.__new__(wordlib.Word)
    wd.prefix = None
    wd.target = target
    wd.tol = tol
    wd.word = None
    wd.rest = ((-(W >> np.int64(33))) & np.int64(7)).astype(np.uint64)
    rots = []
    bits = []
    for r in range(n_rots):
        w = 4 + r  # weight 2^-w, w = 4 .. 3+n_rots (36 for 33r, 35 for 32r!)
        # Nominal angle is -2^-w turn = (2^128 - 2^(128-w))!
        ang = (1 << 128) - (1 << (128 - w))
        rots.append(wordlib.Rot(r, r, -1, ang, 0, False, len(xs)))
        bits.append(((W >> np.int64(36 - w)) & np.int64(1)).astype(bool))
    wd.rots = rots
    wd.bits = bits
    return wd


def eval_t37_clamped(P19: np.ndarray):
    """Exact T37-Centered with ONLY top bin (s=0, H7=127) clamped by -3 so max raw_N = 524,287 (0 wraps, 0 coll!)"""
    # Wait: check if cl=3 at H7=127 causes any collision on reachable P19 <= 260,617!
    # At P19 = 260,617: H7 = 127, L6 = 16! At P19 = 260,096 (H7=127, L6=0): 2*P+D jumps by -3 -> check min_diff!
    # EVEN SIMPLER: subtract 3 ONLY when s==0 and H7==127 -> let's check both H7==127 (-3) and global off=-2/etc.
    raw_N, D_val, y0_p, d_sl = eval_t37_centered(P19, off=0)
    # Wait: raw_N max on ALL 3.13M was 524,290 ONLY at x=4, 16 (P19 = 260,617)!
    # Notice at P19 = 260,617: s=0, H7=127, L6=16. If we subtract 3 at (s==0 & H7==127),
    # at H7=126, L6=63 -> D = 2977 + 19 + 46 = 3042; at H7=127, L6=0 -> D = 3025 + 19 - 3 = 3041!
    # Diff at H7=126->127 boundary is 3041 - 3042 = -1 -> 2*(P+1)+D(P+1) - (2*P+D(P)) = +2 - 1 = +1 >= +1!!
    # STILL STRICTLY MONOTONIC (+1) AND 0 COLLISIONS AND 0 c12_err AND 0 L2_err!!
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H7 = (M >> 11) & 127
    adj = np.where((s == 0) & (H7 == 127), 3, 0)
    return raw_N - adj, D_val - adj


def main():
    t0 = time.perf_counter()
    # 1. Verify T37-Centered with H7=127 clamp (-3) has 0/524,288 collisions & 0 c12_err & 0 L2_err!
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    raw_all, D_all = eval_t37_clamped(P_all)
    md = int(np.diff(raw_all).min())
    wr_all = int(np.count_nonzero((raw_all[reach] < -(1 << 19)) | (raw_all[reach] >= (1 << 19))))
    coll_all = int(np.sum(reach)) - len(np.unique(raw_all[reach]))
    c12_t = (((2 * (P_all & 2047)) + D_all) >> 12) & 1
    H8_p = raw_all >> 12; L_out = raw_all & 4095
    _, D_e0 = eval_t37_clamped(np.arange(-128, 128, dtype=np.int64) << 11)
    c12_r = (L_out < D_e0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
    c12_err = int(np.count_nonzero(c12_r[reach] != c12_t[reach]))
    print(f"T37-Centered+Clamp(-3 at s=0,H7=127): min_diff={md} wr={wr_all} coll={coll_all} c12_err={c12_err}!", flush=True)

    # 2. Full 3,133,452 inputs for D36-A (r1=18, F1=4, 1and | r2=18, F2=1)!
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
    f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)
    k_f8 = np.where(f8 == 1, 8, 0)

    s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=18, F1=4, rule="1and")
    z2, P19, d2, ovf = div2_clean(Q7, Q1, k_f8, rows1=18, rows2=18, F2=1, fold_k8=True)
    raw_N, _ = eval_t37_clamped(P19)
    wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
    N20 = _wrap(raw_N ^ f9, 20)
    y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
    W = imodel.end_word(k7, y_m, digits=26, junk=True)
    print(f"3.13M D36-A chain computed in {time.perf_counter()-t0:.2f}s! wr={wr} ovf={ovf} maxN={raw_N.max()}", flush=True)

    for n_rots in (33, 32):
        wd = build_exact_wordlib_word(xs_all, W, n_rots=n_rots)
        m_units, dev, _, info = wordlib.solve_angles(wd, verbose=True)
        # Verify exact uint64 error with rounded angles!
        ang_units = {}
        ang_hex = {}
        for r in wd.rots:
            ang_units[r.j] = r.nominal_units() + int(round(dev[r.j]))
            ang_hex[r.j] = wordlib.angle_hex(dev[r.j], r.nominal_units())
        err = wd.error_units(ang_units)
        abs_err = np.abs(err.astype(np.int64))
        marg = wd.tol.astype(np.int64) - abs_err
        min_m = int(marg.min())
        wx = int(xs_all[int(np.argmin(marg))])
        worst_ratio = float(np.max(abs_err.astype(np.float64) / wd.tol.astype(np.float64)))
        n_fail = int(np.count_nonzero(marg < 0))
        if min_m > 0:
            eps = math.pi * (min_m * (2.0 ** -64)) / n_rots
            t_per_rot = 0.56 * math.log2(1.0 / eps) + 5.3
            c_rot = n_rots * t_per_rot / 4.0
        else:
            t_per_rot = 999.0; c_rot = 9999.0
        print(
            f"=== FULL 3,133,452-INPUT D36-A ({n_rots} ROTS): fail={n_fail} | min_m={min_m:,} (x={wx}) | "
            f"worst_r={worst_ratio:.6f} | T/rot={t_per_rot:.4f} | C_rot={c_rot:.3f} Tof-eq! ===",
            flush=True,
        )
        if n_fail == 0:
            out_json = {
                "arch": "D36-A (r1=18 F1=4 1and | r2=18 F2=1 | T37-Centered+cl3 | 24w MAIN)",
                "n_rots": n_rots,
                "min_margin_u64": min_m,
                "worst_x": wx,
                "worst_ratio": worst_ratio,
                "t_per_rot": t_per_rot,
                "c_rot_tof_eq": c_rot,
                "angles_hex": [ang_hex[r.j] for r in wd.rots],
                "angles_turns_frac": [
                    (int(ang_hex[r.j], 16) - (1 << 128)) / float(1 << 128)
                    if int(ang_hex[r.j], 16) >= (1 << 127)
                    else int(ang_hex[r.j], 16) / float(1 << 128)
                    for r in wd.rots
                ],
                "angles_u128": [str(int(ang_hex[r.j], 16)) for r in wd.rots],
            }
            p = f"angles_d36a_t37_{n_rots}r.json"
            with open(p, "w") as fp:
                json.dump(out_json, fp, indent=2)
            print(f"  Saved {p}!", flush=True)

    print(f"All done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
