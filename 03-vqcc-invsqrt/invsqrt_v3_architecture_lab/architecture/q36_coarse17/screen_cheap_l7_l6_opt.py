# SPDX-License-Identifier: Apache-2.0
"""Fast 3.13M screen of ULTRA-CHEAP bitgen `FIVE` curves (S13_fast 5-MAJ, S14_fast 9-AND)
x (w0_6 0-AND, oct4 3-AND, 4and 4-AND, m5ex) on BOTH L = 7 AND L = 6 across D2_dm1 / m16 / m17 / m18!
Uses exact reachable-bin LP with overflow constraints (from screen_sandwich_opt.py).
"""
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
PAIRCOST = ARCH / "paircost"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, PAIRCOST, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute
import screen_sandwich_opt as sso


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")

    # Test D2_dm1 (472.0 T!), D2_m16 (485.0 T!), D2_m17 (487.0 T!), D2_m18 (489.0 T!)
    for mu2, m2_mode, fcost in [
        (0,  "dm1", 472.0),
        (16, "mux", 485.0),
        (17, "mux", 487.0),
        (18, "mux", 489.0),
    ]:
        P_raw, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, m2_mode, "1ms", mu2)
        assert not w2
        P = P_raw ^ code_k
        print(f"\n=== F5_dm1 + D2_{m2_mode}{mu2 if m2_mode=='mux' else ''} ({fcost:.1f} T) ===", flush=True)
        for L in (7, 6):
            binfo = sso.get_bins_info(P, L)
            B = 19 - L; half = 1 << (B - 1)
            for sm, cm in [
                ("S13_fast", "oct4"),
                ("S13_fast", "4and"),
                ("S14_fast", "w0_6"),
                ("S14_fast", "oct4"),
                ("S14_fast", "4and"),
            ]:
                if m2_mode == "dm1" and L == 7:
                    continue
                hP, mx, rms, spec = sso.build_hw_sandwich(L, sm, cm, binfo, extra_shift_u=0.0)
                if int(hP.min()) < 0:
                    # Clip negative bins outside reach or report
                    pass
                hv = hP[(P >> L) + half]
                H = P + hv
                if int(H.max()) > 262143 or int(H.min()) < -262144 or int(np.sum((H ^ P) < 0)) > 0:
                    print(f"  OVF  L={L} {sm:9s}+{cm:4s} Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                    continue
                U = (H << 1) | ((P >> L) & 1)
                y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
                y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                bud = 1611.1111 - (738.75 + fcost + ch) if mr > 0 else -999.0
                tag = "WIN!" if mr > 40e6 else ("PASS" if mr > 0 else "FAIL")
                print(
                    f"  {tag} L={L} {sm:9s}+{cm:4s} max={mx:.2f}U rms={rms:.2f}U | "
                    f"R33={mr/1e6:+6.1f}M ({ch:5.1f}T) | F+Ph={fcost+ch:6.1f}T | BUD_58k={bud:+6.1f}T | spec={spec}",
                    flush=True,
                )
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
