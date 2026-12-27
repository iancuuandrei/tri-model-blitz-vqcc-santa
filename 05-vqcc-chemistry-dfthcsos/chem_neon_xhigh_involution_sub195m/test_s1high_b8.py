# SPDX-License-Identifier: Apache-2.0
"""Test s1_high (giving Stage 1 the TOP-hole outputs so b1=8 fires fl=(all1,)!) on all 10 4+7 followers."""
import time
import numpy as np
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import prepare_47_batch, solve_best_pairs_for_stage, _def_c_int

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm = compute_dead_mask(aw, edges)

def solve_staged_s1high(prep, stage_plan, seed=42, mode="s1_top"):
    X_out = prep["X_out"]
    holes = prep["holes"]
    active_lows = prep["active_lows"]
    c_76 = prep["c_76"]
    need_init = prep["need_init"]
    L = len(active_lows)
    m = len(X_out)
    c_75_int = 0
    for h1 in range(75):
        if c_76[h1 + 1]: c_75_int |= 1 << h1

    rng = np.random.default_rng(seed)
    asc = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    if len(stage_plan) == 3:
        b0, b1, b2 = stage_plan
        s0 = asc[:b0]
        if mode == "s1_top":
            s1 = asc[m - b1:]
            s2 = asc[b0 : m - b1]
        else:
            s1 = asc[b0 : b0 + b1]
            s2 = asc[b0 + b1:]
        stages = [s0, s1, s2]
    elif len(stage_plan) == 4:
        b0, b1, b2, b3 = stage_plan
        s0 = asc[:b0]
        if mode == "s1_top":
            # Give s1 the ABSOLUTE TOP b1 holes, s3 the next highest b3, s2 the middle b2!
            s1 = asc[m - b1:]
            rest = asc[b0 : m - b1]
            s2 = rest[:b2]
            s3 = rest[b2:]
            stages = [s0, s1, s2, s3]
        elif mode == "s1_top_s3_mid":
            # Give s1 the TOP b1, s2 the NEXT highest b2, s3 the lowest remaining b3!
            s1 = asc[m - b1:]
            rest = asc[b0 : m - b1]
            s3 = rest[:b3]
            s2 = rest[b3:]
            stages = [s0, s1, s2, s3]
        else:
            rest = asc[b0:]; s2 = rest[:b2]; hp = rest[b2:]
            stages = [s0, hp[b3:], s2, hp[:b3]]
    else:
        raise ValueError(stage_plan)

    all1 = (1 << L) - 1
    prev_prods = []
    stage_counts = []
    all_pairs = []

    for st_i, sl in enumerate(stages):
        d_out = len(sl)
        if st_i >= 1:
            sl = sorted(sl, key=lambda o: -len(holes[o]))
        min_h = min(len(holes[o]) for o in sl)
        n_prev = len(prev_prods)
        f_opts = [()]
        if n_prev + min_h >= 75:
            f_opts.insert(0, (all1,))
        if n_prev + min_h >= 150:
            f_opts.insert(0, (all1, all1 ^ 1))
            f_opts.insert(1, (all1, all1 ^ 2))

        def ex_fn(fl):
            out = [((), 0)]
            if st_i >= 1 and d_out >= 3:
                for nf in range(d_out - 1, 1, -1):
                    min_h_nf = min(len(holes[o]) for o in sl[:nf])
                    if n_prev + min_h_nf >= 75 * (len(fl) + 2) + 2:
                        v1 = (all1 if len(fl) == 0 else (all1 ^ (1 << ((st_i + nf) % L))))
                        v2 = (all1 ^ (1 << ((st_i + nf + 3) % L)))
                        if v1 not in fl and v2 not in fl and v1 != v2:
                            out.insert(0, ((v1, v2), nf))
                            break
                for nf in range(d_out - 1, 1, -1):
                    min_h_nf = min(len(holes[o]) for o in sl[:nf])
                    if n_prev + min_h_nf >= 75 * (len(fl) + 1) + 2:
                        v_ex = (all1 if len(fl) == 0 else (all1 ^ (1 << ((st_i + nf) % L))))
                        if v_ex not in fl:
                            out.insert(0, ((v_ex,), nf))
                        break
            return out

        align_v = all1 if st_i <= 1 else 0
        res = solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, True, align_v, c_75_int, need_init, max_cap_hint=56)
        if res is None:
            return None
        pairs_lifted, chosen_masks, chosen_holes = res
        stage_counts.append(len(pairs_lifted))
        n_prev_cur = len(prev_prods)
        for j_local, (o_idx, cmask, Hj) in enumerate(zip(sl, chosen_masks, chosen_holes)):
            mm = cmask
            while mm:
                lb = mm & -mm; pi = lb.bit_length() - 1; mm ^= lb
                if pi < n_prev_cur:
                    ym0, zm0, fh0, gh0, sfull0 = all_pairs[pi]
                    all_pairs[pi] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
        for (ym, zm, fh, gh, s_m) in pairs_lifted:
            s_full = 0
            for j_local, o_idx in enumerate(sl):
                if (s_m >> j_local) & 1: s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))
    return stage_counts, len(all_pairs)

PEELS = {
    2: (15, 7), 3: (15, 11), 4: (7, 6), 6: (8, 10), 8: (15, 6),
    9: (8, 4), 10: (10, 4), 12: (10, 3), 13: (6, 13), 14: (4, 8),
}
PREV38 = {2, 6, 8, 12}

tot_best = 0
for kb in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
    dm_allowed = dm[:, 5 * kb : 5 * kb + 5].copy()
    if kb in PREV38:
        dm_allowed = dm_allowed | dm[:, 5 * (kb - 1) : 5 * kb]
    prep = prepare_47_batch(aw, kb, PEELS[kb], dm_allowed)
    m = len(prep["X_out"])
    hc = sorted(len(h) for h in prep["holes"])
    plans = (
        [([7, 8, 8], "s1_top"), ([7, 8, 7, 1], "s1_top"), ([7, 8, 6, 2], "s1_top"), ([7, 8, 5, 3], "s1_top"), ([7, 7, 6, 3], "s1_top")]
        if m == 23 else
        [([7, 8, 8, 1], "s1_top"), ([7, 8, 7, 2], "s1_top"), ([7, 8, 6, 3], "s1_top"), ([7, 8, 5, 4], "s1_top"), ([7, 7, 8, 2], "s1_top"), ([7, 6, 8, 3], "s1_top")]
    )
    best_W = 999; best_info = ""
    for plan, mode in plans:
        res = solve_staged_s1high(prep, plan, seed=42, mode=mode)
        if res is not None:
            sc, W = res
            if W < best_W:
                best_W = W; best_info = f"plan={plan} stages={sc}"
    tot_best += 79 + best_W
    print(f"B{kb:2d} (m={m}, top8_min_h={hc[-8]:2d}, top6_min_h={hc[-6]:2d}): BEST W={best_W:3d} -> {79+best_W:3d} CCX (@5sel) [{best_info}]", flush=True)
print(f"\n==> TOTAL 10 FOLLOWERS (@5sel, 1 seed only!) = {tot_best} CCX (was 2,083 in release/!)", flush=True)
