# SPDX-License-Identifier: Apache-2.0
"""Test whether refitting 0-T idle.py TAPS (pure CNOTs onto reg[0]!) makes:
  1. mux_stop = 2 (-2.50 T!) pass ALL 3,133,452 inputs with existing (or refit) angles!
  2. j = 6 low = 1 (-2.00 T!) pass ALL 3,133,452 inputs!
  3. BOTH mux_stop = 2 + j = 6 low = 1 (-4.50 T!) pass ALL 3,133,452 inputs!
Key check first: for EVERY failing x of mux_stop=2 (only 40 inputs out of 3,133,452!),
does flipping U[0] (u -> u ^ 1) make x PASS with big positive slack?!
"""
import os, sys, time, math
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import reference
from idle import folded_bit
from router import observable
from angles import fit as angles_fit
from probe_bm_tail_lp import sim_main_general

def check_flippability(label, mux_stop=2, low_from=7):
    t0 = time.time()
    N = 3133452
    h = correction()
    fit = angles_fit()
    bias_u = np.uint64(fit["bias"] % (1 << 64))
    deltas = [int(d) for d in fit["delta"]]

    def eval_slack(xs, k_r, y):
        obs = observable(y, k_r)
        phase = (obs.astype(np.uint64) << 28) + (offset(xs).astype(np.uint64) << 61) + bias_u
        for j, d_ in enumerate(deltas):
            phase += (((obs >> j) & 1) * d_).astype(np.uint64)
        target, tol = reference(xs)
        err = np.abs((phase - target).view(np.int64))
        return tol - err

    impossible = []      # BOTH u^0 and u^1 fail!
    forced_0 = []        # ONLY u_base^0 passes (u_base^1 fails)!
    forced_1 = []        # ONLY u_base^1 passes (u_base^0 fails)!
    both_tight = []      # max(s0, s1) < 38.67M!
    min_best_slack = 1 << 62
    worst_x = -1

    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xs = np.arange(lo, hi, dtype=np.int64)
        k_r, q_i, P_i, _, _ = adjust_pre_div2(xs)
        u_raw = 2 * P_i + h[(P_i >> 7) + 2048]
        # Test BOTH parity choices of U[0]: b=0 (u_raw & ~1) and b=1 (u_raw | 1)!
        y0, _ = sim_main_general(q_i, u_raw & ~1, mux_stop=mux_stop, low_from=low_from)
        y1, _ = sim_main_general(q_i, u_raw | 1,  mux_stop=mux_stop, low_from=low_from)
        s0 = eval_slack(xs, k_r, y0)
        s1 = eval_slack(xs, k_r, y1)
        best = np.maximum(s0, s1)
        mn = int(best.min())
        if mn < min_best_slack:
            min_best_slack = mn
            worst_x = int(xs[int(best.argmin())])
        bad_both = np.flatnonzero(best <= 0)
        for bi in bad_both:
            impossible.append((int(xs[bi]), int(k_r[bi]), int(s0[bi]), int(s1[bi])))
        # Inputs where one choice fails (<= 0) and the other passes (> 0):
        f0 = np.flatnonzero((s0 > 0) & (s1 <= 0))
        f1 = np.flatnonzero((s1 > 0) & (s0 <= 0))
        forced_0.extend((int(xs[i]), int(s0[i]), int(s1[i])) for i in f0)
        forced_1.extend((int(xs[i]), int(s0[i]), int(s1[i])) for i in f1)
        # Tight inputs where best < 38.67M:
        bt = np.flatnonzero((best > 0) & (best < 38669880))
        both_tight.extend((int(xs[i]), int(s0[i]), int(s1[i])) for i in bt)

    print(f"\n=== {label} (mux_stop={mux_stop}, low_from={low_from}) [{time.time()-t0:.1f}s] ===", flush=True)
    print(f"  IMPOSSIBLE (both U[0]=0,1 fail): {len(impossible)}  first 8: {impossible[:8]}", flush=True)
    print(f"  Forced U[0]=0: {len(forced_0)}, Forced U[0]=1: {len(forced_1)} (total forced={len(forced_0)+len(forced_1)})", flush=True)
    print(f"  Best-parity min_slack = {min_best_slack} at x={worst_x}, tight(<38.67M)={len(both_tight)}", flush=True)

if __name__ == "__main__":
    check_flippability("baseline (mux=3, low=7)", mux_stop=3, low_from=7)
    check_flippability("mux_stop=2 (-2.50 T)",    mux_stop=2, low_from=7)
    check_flippability("j=6 low=1 (-2.00 T)",     mux_stop=3, low_from=6)
    check_flippability("mux=2 + j=6 low=1 (-4.5)",mux_stop=2, low_from=6)
