# SPDX-License-Identifier: Apache-2.0
"""Fast pure-scalar hint optimizer for the 10 4+7 followers (strictly <= release/ on every batch!)."""
import json
import time
from pathlib import Path
import numpy as np
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import prepare_47_batch, solve_staged_47

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm = compute_dead_mask(aw, edges)

rel_manifest = json.loads(Path("release/manifest.json").read_text())
rel_hints = {int(k): v for k, v in rel_manifest["scalar_hints"].items()}

FOLLOWERS = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
PREV_IS_38 = {2, 6, 8, 12}

out_hints = {}
tot_W_new = 0
tot_W_old = 0

for kb in FOLLOWERS:
    t0 = time.time()
    dm_allowed = dm[:, 5 * kb : 5 * kb + 5].copy()
    if kb in PREV_IS_38:
        dm_allowed = dm_allowed | dm[:, 5 * (kb - 1) : 5 * kb]

    # Candidate 0: exact release/ scalar hint!
    rh = rel_hints[kb]
    prep0 = prepare_47_batch(aw, kb, list(rh["peel"]), dm_allowed)
    m = len(prep0["ind_cols"])
    r0 = solve_staged_47(prep0, list(rh["plan"]), seed=int(rh["seed"]), mode=str(rh["mode"]))
    assert r0 is not None
    w0 = sum(r0[0])
    best = (w0, list(rh["peel"]), list(rh["plan"]), str(rh["mode"]), int(rh["seed"]), list(r0[0]))

    # Search focused high-ROI candidates for batches with headroom (B2, B4, B6, B9, B10, B13, B14)!
    if kb in (2, 4, 6, 9, 10, 13, 14):
        dm_grid = dm_allowed[:1216].reshape(76, 16, 5)
        ranked = sorted([(l, int(dm_grid[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
        peel_cands = list(dict.fromkeys([
            tuple(rh["peel"]),
            (ranked[-1][0], ranked[-2][0]),
            (ranked[-1][0], ranked[-3][0]),
            (ranked[0][0], ranked[1][0]),
        ]))
        cands_24 = [
            ([7, 6, 6, 5], "s2_high"),
            ([7, 6, 6, 5], "s2_min4"),
            ([7, 6, 7, 4], "s2_high"),
            ([7, 6, 7, 4], "s2_min4"),
            ([7, 8, 6, 3], "s1_top"),
        ]
        cands_23 = [
            ([7, 8, 8], "s1_top"),
            ([7, 6, 7, 3], "s2_min4"),
            ([7, 6, 7, 3], "s2_high"),
            ([7, 6, 6, 4], "s2_min4"),
        ]
        cands = cands_24 if m == 24 else cands_23
        target_w = 129 if m == 24 else 126
        done_early = False
        for peel2 in peel_cands:
            if done_early: break
            prep = prepare_47_batch(aw, kb, list(peel2), dm_allowed)
            for s_off in range(3):
                if done_early: break
                sd = 42 + 131 * s_off + 7 * kb
                for pl, md in cands:
                    r = solve_staged_47(prep, pl, seed=sd, mode=md)
                    if r is not None:
                        w = sum(r[0])
                        if w < best[0]:
                            best = (w, list(peel2), list(pl), md, sd, list(r[0]))
                            if w <= target_w:
                                done_early = True
                                break

    w_b, p_b, pl_b, md_b, sd_b, sc_b = best
    tot_W_new += w_b
    tot_W_old += rh["W"]
    out_hints[str(kb)] = {"peel": p_b, "plan": pl_b, "mode": md_b, "seed": sd_b}
    print(f"B{kb:2d} (m={m}): W={w_b:3d} (rel={rh['W']:3d}, dW={w_b-rh['W']:+d}) -> ~{79+w_b} CCX (@5sel) | peel={p_b} plan={pl_b} mode={md_b} seed={sd_b} stages={sc_b} [{time.time()-t0:.1f}s]", flush=True)

Path("v2_scalar_hints.json").write_text(json.dumps(out_hints, indent=2) + "\n")
print(f"\n==> SAVED v2_scalar_hints.json! Total W = {tot_W_new} vs {tot_W_old} (dW={tot_W_new-tot_W_old:+d}), est 10-follower CCX (@5sel) = {790+tot_W_new} (was 2,083!)", flush=True)
