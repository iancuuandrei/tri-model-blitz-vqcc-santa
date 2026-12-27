# SPDX-License-Identifier: Apache-2.0
"""Fast benchmark of upgraded compiler_47.py (exact dh/dh2 + s1_top b=8 + n_paths=18) on all 10 followers!"""
import time
import numpy as np
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import prepare_47_batch, solve_staged_47

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm = compute_dead_mask(aw, edges)

FOLLOWERS = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
PREV_IS_38 = {2, 6, 8, 12}
REL_W = {2: 131, 3: 126, 4: 133, 6: 133, 8: 129, 9: 128, 10: 128, 12: 129, 13: 127, 14: 127}
REL_CCX = {2: 210, 3: 205, 4: 213, 6: 212, 8: 209, 9: 207, 10: 207, 12: 208, 13: 206, 14: 206}

tot_W_new = 0
tot_W_old = 0
for kb in FOLLOWERS:
    t0 = time.time()
    dm_allowed = dm[:, 5 * kb : 5 * kb + 5].copy()
    if kb in PREV_IS_38:
        dm_allowed = dm_allowed | dm[:, 5 * (kb - 1) : 5 * kb]
    dm_grid = dm_allowed[:1216].reshape(76, 16, 5)
    ranked = sorted([(l, int(dm_grid[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
    peel_cands = list(dict.fromkeys([(ranked[-1][0], ranked[-2][0]), (ranked[-1][0], ranked[-3][0]), (ranked[0][0], ranked[1][0])]))

    best = None
    for peel2 in peel_cands:
        prep = prepare_47_batch(aw, kb, list(peel2), dm_allowed)
        m = len(prep["ind_cols"])
        plans_4 = {
            24: [[7, 6, 6, 5], [7, 6, 7, 4], [7, 7, 6, 4], [7, 8, 6, 3], [7, 8, 5, 4]],
            23: [[7, 6, 6, 4], [7, 6, 5, 5], [7, 6, 7, 3], [7, 7, 6, 3]],
        }[m]
        plans_s1 = {
            24: [[7, 8, 6, 3], [7, 8, 5, 4], [7, 8, 8, 1]],
            23: [[7, 8, 8], [7, 8, 6, 2], [7, 8, 5, 3]],
        }[m]
        for s_off in range(2):
            sd = 42 + 131 * s_off + 7 * kb
            for mode in ("s2_min4", "s2_high"):
                for pl in plans_4:
                    r = solve_staged_47(prep, pl, seed=sd, mode=mode)
                    if r is not None:
                        w = sum(r[0])
                        if best is None or w < best[0]:
                            best = (w, r[0], peel2, pl, mode, sd)
            for pl in plans_s1:
                r = solve_staged_47(prep, pl, seed=sd, mode="s1_top")
                if r is not None:
                    w = sum(r[0])
                    if best is None or w < best[0]:
                        best = (w, r[0], peel2, pl, "s1_top", sd)
    w, sc, peel2, pl, mode, sd = best
    tot_W_new += w; tot_W_old += REL_W[kb]
    diff = w - REL_W[kb]
    print(f"B{kb:2d} (m={m}): W={w:3d} (was {REL_W[kb]:3d}, delta={diff:+d}) -> ~{79+w} CCX (@5sel, was {REL_CCX[kb]}) | stages={sc} plan={pl} mode={mode} peel={peel2} sd={sd} [{time.time()-t0:.1f}s]", flush=True)

print(f"\n==> TOTAL W: {tot_W_new} vs {tot_W_old} (delta={tot_W_new-tot_W_old:+d}) -> ~{790+tot_W_new} CCX (@5sel vs 2,083 in release/!)", flush=True)
