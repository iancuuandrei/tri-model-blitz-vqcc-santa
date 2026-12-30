# SPDX-License-Identifier: Apache-2.0
"""Check exact error of x=4..3,133,452 and CODE permutations on m=8 (and m=9)!"""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import (
    load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, MAX_X
)
from phase1_clean_sweep import observable_std, solve_lp_fast

target, tol = load_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
k8, n8, q8, dl8 = norm_root_m(x, 8)
d8 = 2 * q8 + 1

# Quick check: what happened on x=4..300 for m=8?
_, D8, _ = div1_fast(q8, dl8, 8, F1=5, adapt_upto=14)

print("=== Testing CODE permutations on F1=5_au14 + F2=1_mux17, L=8, d=11, sh=-3, none ===")
for code in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (0, 0, 0)]:
    D_c = D8 ^ np.array(code, dtype=np.int64)[np.clip(k8 - 7, 0, 2)]
    _, P, _ = div2_fast(q8, D_c, 8, F2=1, mux_upto=17)
    h = h_spec_m(8, 8, 11, shift=-3, cubic_mode="none")
    u = 2 * P + h[(P >> 8) + 512]
    y, _, w_bm = main_m(q8, u, 8, mux_stop=3)
    w = observable_std(y, k8)
    # Check x>=4 AND x>=5 AND x>=256
    m4, c4, wx4 = solve_lp_fast(w, target, tol, n_rot=33, skip_low_x=4)
    m5, c5, wx5 = solve_lp_fast(w, target, tol, n_rot=33, skip_low_x=5)
    m256, c256, wx256 = solve_lp_fast(w, target, tol, n_rot=33, skip_low_x=256)
    print(f"  CODE={code}: x>=4 M33={m4/1e6:+8.2f}M (wx={wx4:7d}) | x>=5 M33={m5/1e6:+8.2f}M (wx={wx5:7d}) | x>=256 M33={m256/1e6:+8.2f}M ({c256:6.2f}T, wx={wx256:7d})", flush=True)
    # Print worst 5 x in x=4..255 for CODE=(0,1,2) and (0,0,0)
    if code in ((0, 1, 2), (0, 0, 0)):
        err = ((w.astype(np.uint64) << 28) - target).view(np.int64)
        sl = tol - np.abs(err)
        worst = np.argsort(sl[3:256])[:6] + 4
        print("    worst in 4..255:", [(int(xi), int(k8[xi-1]), int(D8[xi-1]), int(D_c[xi-1]), int(y[xi-1]), f"{sl[xi-1]/1e6:+.1f}M") for xi in worst], flush=True)
