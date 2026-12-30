# SPDX-License-Identifier: Apache-2.0
"""Probe 2: Exact 3,133,452-input screen of ALL BM_TAIL approximations (j3=dm1, j6_low=1, j3+j6,
all 32 affine cin3 choices) on CR_a15 (skip / q36_front_mid) via exact_lp_3m.py!"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
U19 = ARCH / "q35_q36_u19"
M7D = ARCH / "q35_m7_div12"
for _p in (HERE, U19, M7D, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exact_lp_3m import solve_lp_3m_exact  # noqa: E402
from numeric import reference  # noqa: E402
from exception import adjust_pre_div2, offset  # noqa: E402
from folded import correction  # noqa: E402
from router import observable as skip_observable  # noqa: E402
import bm_opt  # noqa: E402
from main_opt_q36 import bm_tail_oracle  # noqa: E402


def main():
    t0 = time.time()
    print("=== Loading ALL 3,133,452 inputs for CR_a15 (skip / q36_front_mid) ===", flush=True)
    x = np.arange(1, 3133453, dtype=np.int64)
    ref_cache = SKIP / "tmp" / "reference.npz"
    if ref_cache.exists():
        npz = np.load(ref_cache)
        target, tol = npz["target"], npz["tol"]
    else:
        target, tol = reference(x)
    k_route, q_in, P, _, _ = adjust_pre_div2(x)
    u = 2 * P + correction()[(P >> 7) + 2048]
    off_units = offset(x).astype(np.uint64) << np.uint64(61)
    fb = bm_opt.folded_bit(q_in, u, k_route, taps=bm_opt.DEFAULT_TAPS)
    print(f"Loaded in {time.time()-t0:.2f}s", flush=True)

    # Test baseline + j3=dm1 + j6_low=1 + j3+j6 (both with DEFAULT_TAPS and with relaxed 2-bit u_0)
    for label, j3m, j6l, dt_arith in [
        ("baseline (j3=mux, j6=0)", "mux", 0, 0.00),
        ("j3=dm1, j6=0 (-2.50 T)", "dm1", 0, -2.50),
        ("j3=mux, j6=1 (-2.00 T)", "mux", 1, -2.00),
        ("j3=dm1, j6=1 (-4.50 T)", "dm1", 1, -4.50),
    ]:
        y, _ = bm_tail_oracle(q_in, u ^ fb, j3_mode=j3m, j6_low=j6l)
        w = skip_observable(y, k_route)
        m, wx, d_full, b_int, lp_m, it = solve_lp_3m_exact(w, k_route, target, tol, off_units=off_units)
        # Also compute RELAXED (oracle u^0 vs u^1) upper bound!
        y0, _ = bm_tail_oracle(q_in, u, j3_mode=j3m, j6_low=j6l)
        y1, _ = bm_tail_oracle(q_in, u ^ 1, j3_mode=j3m, j6_low=j6l)
        w0 = skip_observable(y0, k_route)
        w1 = skip_observable(y1, k_route)
        # Evaluate slack under d_full on best of w0, w1
        def eval_sl(ww):
            err = ((ww.astype(np.uint64) << 28) + off_units - target).view(np.int64) + b_int
            for j in range(33):
                if d_full[j]:
                    err += ((ww >> j) & 1) * d_full[j]
            return tol - np.abs(err)
        sl0 = eval_sl(w0)
        sl1 = eval_sl(w1)
        rel_lb = int(np.minimum(np.maximum(sl0, sl1), 10**18).min())
        bad_both = int(np.sum((sl0 <= 0) & (sl1 <= 0)))
        print(
            f"  {label:28s}: PHYS(def_taps)={m:13,d} (wx={wx+1:7d}, it={it:2d}) | "
            f"rel_min_sl={rel_lb:13,d}, both<=0={bad_both:5d}",
            flush=True,
        )

    # Also test exact relaxed LP (choosing best of u^0, u^1 via iterative best-choice) for j3=dm1!
    print("\n--- Testing relaxed oracle LP for j3=dm1 (can ANY taps rescue j3=dm1 on CR_a15?) ---", flush=True)
    y0, _ = bm_tail_oracle(q_in, u, j3_mode="dm1", j6_low=0)
    y1, _ = bm_tail_oracle(q_in, u ^ 1, j3_mode="dm1", j6_low=0)
    w0 = skip_observable(y0, k_route)
    w1 = skip_observable(y1, k_route)
    # Solve true relaxed LP over all 3.13M? Just alternate picking better of (w0, w1) for current (d, b)!
    w_cur = np.where(fb == 1, w1, w0)
    for rnd in range(5):
        m, wx, d_full, b_int, lp_m, it = solve_lp_3m_exact(w_cur, k_route, target, tol, off_units=off_units)
        # Re-evaluate w0, w1
        def eval_sl2(ww):
            err = ((ww.astype(np.uint64) << 28) + off_units - target).view(np.int64) + b_int
            for j in range(33):
                if d_full[j]:
                    err += ((ww >> j) & 1) * d_full[j]
            return tol - np.abs(err)
        sl0 = eval_sl2(w0)
        sl1 = eval_sl2(w1)
        w_cur = np.where(sl1 > sl0, w1, w0)
        n_forced = int(np.sum((sl0 <= 0) ^ (sl1 <= 0)))
        n_imp = int(np.sum((sl0 <= 0) & (sl1 <= 0)))
        print(f"  j3=dm1 alt rnd={rnd}: m={m:13,d}, forced={n_forced:6d}, imp={n_imp:5d}", flush=True)


if __name__ == "__main__":
    main()
