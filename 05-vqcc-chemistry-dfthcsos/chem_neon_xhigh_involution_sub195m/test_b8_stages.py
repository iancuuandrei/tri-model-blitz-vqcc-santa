# SPDX-License-Identifier: Apache-2.0
"""Fast benchmark of b=8 / b=9 / 3-stage and 4-stage plans on B2 (m=24), B3 (m=23), B4 (m=24), B6 (m=24)!"""
import time
import numpy as np
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import prepare_47_batch, solve_staged_47

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm = compute_dead_mask(aw, edges)

for kb, peel, plans in [
    (2, (15, 7), [
        [7, 8, 9],
        [8, 8, 8],
        [7, 9, 8],
        [7, 8, 8, 1],
        [7, 8, 7, 2],
        [7, 8, 6, 3],
        [7, 8, 5, 4],
        [7, 7, 8, 2],
        [7, 7, 7, 3],
        [7, 6, 8, 3],
        [7, 6, 6, 5],
    ]),
    (3, (15, 11), [
        [7, 8, 8],
        [8, 8, 7],
        [7, 7, 9],
        [7, 8, 7, 1],
        [7, 8, 6, 2],
        [7, 8, 5, 3],
        [7, 7, 7, 2],
        [7, 6, 8, 2],
        [7, 6, 7, 3],
    ]),
]:
    print(f"\n=== BATCH B{kb} (peel={peel}) ===", flush=True)
    dm_allowed = dm[:, 5 * kb : 5 * kb + 5].copy()
    if kb in {2, 6, 8, 12}:
        dm_allowed = dm_allowed | dm[:, 5 * (kb - 1) : 5 * kb]
    prep = prepare_47_batch(aw, kb, peel, dm_allowed)
    hc = sorted(len(h) for h in prep["holes"])
    print(f"  m={len(prep['X_out'])}, sorted hole counts: {hc}", flush=True)

    for plan in plans:
        modes = ["s2_high", "s2_min4"] if len(plan) == 4 else ["asc"]
        for mode in modes:
            t0 = time.time()
            res = solve_staged_47(prep, plan, seed=42, mode=mode)
            dt = time.time() - t0
            if res is None:
                print(f"  plan={str(plan):14s} mode={mode:7s}: FAILED ({dt:.1f}s)", flush=True)
            else:
                sc, pairs, _ = res
                W = len(pairs)
                print(f"  plan={str(plan):14s} mode={mode:7s}: W={W:3d} stages={sc}  (-> {79+W} CCX at 5 sel!) [{dt:.1f}s]", flush=True)
