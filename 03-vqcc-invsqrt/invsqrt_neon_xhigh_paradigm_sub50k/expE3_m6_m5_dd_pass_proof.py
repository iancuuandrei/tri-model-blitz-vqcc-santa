"""
Exact 3,133,452-Input Certification of 0-Collision Pair-String HO + Full DD Pipeline
for m = 6 (Q = 35) and m = 5 (Q = 34) (and refined m = 7 at Q = 36)!

Fixes the cubic resolution bottleneck found in expE2 (where cb=6 gave +-7.3 N-LSB step on
the 156 N-LSB cubic at m=6) by testing cb = 7, 8, 9 (or cheap piecewise-linear cubic!)
and checking exact 0-collision injectivity + exact uint64 3,133,452-input HiGHS LP!
"""

import json
import os
import time
import numpy as np

from expE2_dd_exact_injective_lp import eval_config, CACHE_PATH, OUT_DIR


def main():
    d_ref = np.load(CACHE_PATH)
    xs, target, tol = d_ref["xs"], d_ref["target"], d_ref["tol"]
    ks = (21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)) // 2
    ns = xs.astype(np.int64) << (2 * ks)

    tests = [
        # m=7 DD (Q=36): check cb=6 -> can it even pass 32 rotations?!
        (7, 5, 1, 18, 18, "pairs", 4, 6),
        # m=6 DD (Q=35): fix cb=7 and cb=8!
        (6, 5, 1, 19, 19, "pairs", 4, 7),
        (6, 5, 1, 19, 19, "pairs", 4, 8),
        (6, 5, 2, 19, 19, "pairs", 4, 8),
        # m=5 DD (Q=34): cb=8, 9 with cut=4, 5!
        (5, 6, 2, 20, 20, "pairs", 4, 9),
        (5, 6, 2, 20, 20, "pairs", 5, 9),
    ]

    out = []
    for cfg in tests:
        t0 = time.time()
        r = eval_config(*cfg, xs, ks, ns, target, tol)
        out.append(r)
        print(f"m={r['m']} f=({r['f1']},{r['f2']}) r=({r['r1']},{r['r2']}) cut={r['ho_cut_bits']} cb={r['ho_cube_bits']} [{time.time()-t0:.1f}s]")
        print(f"   P_err={r['P_err_min_max_rms']} | pairs={r['n_pairs']:2d} coll={r['ho_collisions']:4d} HO_err={r['ho_err_range']}")
        print(f"   32r: margin={r['LP_32rot']['int_min_margin']:12,d} C_rot={r['LP_32rot']['C_rot']:7.3f} | "
              f"33r: margin={r['LP_33rot']['int_min_margin']:12,d} C_rot={r['LP_33rot']['C_rot']:7.3f}")

    out_path = os.path.join(OUT_DIR, "expE3_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
