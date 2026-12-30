# SPDX-License-Identifier: Apache-2.0
"""Quick check of Track 3 (SMALL_N / END 2-AND patch) with full angle-LP slack!
Computes exact valid window [lo, hi] for x=1,2,3 (accounting for full remaining margin of q36_back_end's LP)
and checks if relaxing angles unlocks ANY 2-AND SMALL_N (saving -2.00 T) or 2-AND END patch (saving -2.00 T)!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
BE = ARCH / "q36_back_end"
for p in (str(BE), str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import angles as ang
import bm_opt
from numeric import observable, exact, norm_root

def main():
    t0 = time.time()
    # Exact tolerance for x = 1, 2, 3!
    # Check exact(x) and observable(y, k) scaling for x = 1, 2, 3!
    # Remember: full phase budget is |err(x)| < MAX_ERR = 2^52? Check exact bound from angles.py!
    print("angles.py constants:", {k: getattr(ang, k) for k in dir(ang) if k.isupper()})
    for x in (1, 2, 3):
        ex = exact(x)
        # Check exact phase of skip's SMALL_N at k=8!
        n_skip = (4194301, 1527887, 1600561)[x - 1]
        y_skip = bm_opt.main_model(n_skip, 8) if hasattr(bm_opt, "main_model") else None
        print(f"  x={x}: exact={ex}, n_skip={n_skip}")

    # Check how much freedom a 1/4-turn or arbitrary angle shift on (k=8 or k=9) has!
    # In skip, endpoints use phase angles indexed by high bits of y (bit 25..19 -> 7 bits + k-dependent shift).
    # Wait: for x=1,2,3, the ONLY angle slack is the global LP margin (~4.0e7 out of 2^52? No, check!).
    # Let's check actual margin in angles.py!
    from numeric import exact as ex_fn
    # Read angle_check from bm_opt / angles!
    # Wait: in skip/angles.py, tolerance is TOL = 2^52? Let's print error of skip's SMALL_N!
    import angles as ang_mod
    print("Checking skip's SMALL_N errors via bm_opt:")
    # Load taps from build_q36_back_end
    import build_q36_back_end as bqe
    taps = bqe.TAPS
    # Compute exact y for SMALL_N
    for idx, n in enumerate((4194301, 1527887, 1600561), start=1):
        # Compute q, u from n
        q = int(np.isqrt(n)) >> 3
        u = n - (8 * q + 4) ** 2
        y = bm_opt.adjusted(q, u, 8, taps=taps)
        obs = observable(y, 8)
        # Check distance to exact(idx) mod 2^61 (1/8 turn)!
        diff = (obs - exact(idx)) & ((1 << 64) - 1)
        if diff >= (1 << 63): diff -= (1 << 64)
        # Nearest multiple of 2^61
        octant = round(diff / (1 << 61)) & 7
        rem = diff - ((octant if octant < 4 else octant - 8) << 61)
        print(f"  x={idx} (n={n}): y={y}, oct={octant}, |rem|={abs(rem):,} (vs 2^51={1<<51:,})")

    # WAIT A SECOND!! Look at the size of |rem| vs 2^51!
    # Earlier we tested margin = 40,032,813 against 2^51 (or whatever exact bound is — let's check!)
    # Check what exact target bound is in skip/endpoint.py or skip/angles.py!
    import endpoint
    print("endpoint constants:", {k: getattr(endpoint, k) for k in dir(endpoint) if k.isupper()})
    # Check MAX_ERR across all 3.13M inputs? No, just print TOL / LIMIT from angles.py!
    with open(SKIP / "angles.py", "r") as f:
        for i, ln in enumerate(f, 1):
            if i <= 40:
                print(f"  angles.py:{i:2d}: {ln.rstrip()}")
    print(f"Elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
