"""Test high-hole Stage-2/Stage-4 ordering + multi-seed + exact per-slot dead-cell audit
on L=13 across all 10 4+7 followers!
"""
import time
import numpy as np

from test_end_to_end_peel import prepare_batch
from audit_all15_and_2tier import get_enhanced_dead_mask, FOLLOWERS
from bench_L13_crush import solve_best_pairs_for_stage

def solve_batch_stage2_opt(k_b, peeled_lows, stage_plan, use_dead=True, seed=42, mode="s2_high"):
    X_out, ind_cols, active_lows, D, M_all, _ = prepare_batch(k_b, list(peeled_lows))
    L = len(active_lows)
    m = len(ind_cols)
    dm = get_enhanced_dead_mask(k_b)

    holes = []
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        if bit_b in (2, 3, 4, 5):
            h_list = []
            for a in np.flatnonzero(dm[:1216, slot_j]):
                h_i = int(a // 16); l_i = int(a % 16)
                if h_i >= 1 and l_i in active_lows:
                    h_list.append((h_i - 1, active_lows.index(l_i)))
            holes.append(h_list)
        else:
            holes.append([])

    rng = np.random.default_rng(seed)
    asc = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    if mode == "s2_high" and len(stage_plan) == 4:
        # Put lowest-hole in Stage 0, HIGHEST-hole in Stage 1 (to fire force_lows early!) and Stage 3 (2 force_lows!),
        # and medium/low-hole in Stage 2 (where prev_prods alone already fires force_lows!)
        b0, b1, b2, b3 = stage_plan
        s0 = asc[:b0]
        rest = asc[b0:]  # ascending
        s2 = rest[:b2]   # lowest of remaining go to Stage 2!
        high_pool = rest[b2:]  # highest-hole outputs!
        # Split high_pool between Stage 1 (needs >=38 holes) and Stage 3 (needs >=50 holes for 2 force_lows!)
        # Put highest b3 in Stage 3, next highest b1 in Stage 1 (or vice-versa)
        s1 = high_pool[:b1]
        s3 = high_pool[b1:]
        stages = [s0, s1, s2, s3]
    elif mode == "s2_highest" and len(stage_plan) == 4:
        b0, b1, b2, b3 = stage_plan
        s0 = asc[:b0]
        rest = asc[b0:]
        s2 = rest[:b2]
        high_pool = rest[b2:]
        s3 = high_pool[:b3]
        s1 = high_pool[b3:]  # absolute highest in Stage 1!
        stages = [s0, s1, s2, s3]
    else:
        stages = []
        off = 0
        for d_out in stage_plan:
            stages.append(asc[off:off+d_out])
            off += d_out

    all1 = (1 << L) - 1
    prev_prods = []
    stage_counts = []
    all_pairs = []
    for st_i, sl in enumerate(stages):
        d_out = len(sl)
        if st_i >= 1:
            sl = sorted(sl, key=lambda o: -len(holes[o]))
        min_h = min(len(holes[o]) for o in sl) if use_dead else 0
        n_prev = len(prev_prods)

        f_opts = [()]
        if n_prev + min_h >= 76:
            f_opts.insert(0, (all1,))
        if n_prev + min_h >= 152:
            f_opts.insert(0, (all1, all1 ^ 1))
            f_opts.insert(1, (all1, all1 ^ 2))

        def ex_fn(fl):
            out = [((), 0)]
            if st_i >= 1 and d_out >= 4:
                for nf in [min(4, d_out - 1), min(3, d_out - 1)]:
                    min_h_nf = min(len(holes[o]) for o in sl[:nf]) if use_dead else 0
                    if n_prev + min_h_nf >= 75 * (len(fl) + 1) + 4:
                        v_ex = (all1 if len(fl) == 0 else (all1 ^ (1 << ((st_i + nf) % L))))
                        if v_ex not in fl:
                            out.insert(0, ((v_ex,), nf))
                        break
            return out

        align_v = all1 if st_i <= 1 else 0
        res = solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, use_dead, align_v)
        if res is None:
            return None
        pairs_lifted, chosen_masks, chosen_holes = res
        stage_counts.append(len(pairs_lifted))
        n_prev_cur = len(prev_prods)
        for j_local, (o_idx, cmask) in enumerate(zip(sl, chosen_masks)):
            mm = cmask
            while mm:
                lsb = mm & -mm
                pi = lsb.bit_length() - 1
                mm ^= lsb
                if pi < n_prev_cur:
                    ym0, zm0, fh0, gh0, sfull0 = all_pairs[pi]
                    all_pairs[pi] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
        for (ym, zm, fh, gh, s_m) in pairs_lifted:
            s_full = 0
            for j_local, o_idx in enumerate(sl):
                if (s_m >> j_local) & 1: s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))
    return stage_counts, all_pairs

if __name__ == "__main__":
    print("=== PER-SLOT DEAD AUDIT & STAGE-2 HIGH-HOLE SWAP ON L=13 ===")
    kirill = {2: 204, 3: 199, 4: 204, 6: 204, 8: 204, 9: 198, 10: 198, 12: 204, 13: 198, 14: 198}
    tot = 0
    for k_b in FOLLOWERS:
        dm = get_enhanced_dead_mask(k_b)[:1216].reshape(76, 16, 5)
        slot_cnts = [int(dm[:, :, j].sum()) for j in range(5)]
        ranked = sorted([(l, int(dm[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
        peel2 = (ranked[0][0], ranked[1][0])
        _, ind_cols, _, _, _, _ = prepare_batch(k_b, list(peel2))
        m = len(ind_cols)
        plans = {
            24: [[7, 6, 7, 4], [7, 7, 6, 4], [7, 7, 5, 5], [7, 7, 7, 3], [6, 6, 6, 6]],
            23: [[7, 6, 7, 3], [7, 7, 6, 3], [7, 6, 6, 4], [7, 7, 5, 4]],
        }[m]
        best_w = 999; best_info = ""
        t0 = time.time()
        for mode in ["s2_high", "s2_highest"]:
            for pl in plans:
                r = solve_batch_stage2_opt(k_b, peel2, pl, use_dead=True, seed=42, mode=mode)
                if r and sum(r[0]) < best_w:
                    best_w = sum(r[0])
                    best_info = f"{mode} {pl} -> W={best_w} {r[0]}"
        est_sels = 4 if (ranked[0][1] >= 25 and ranked[1][1] >= 25) else 5
        est = 74 + est_sels + best_w
        tot += est
        print(f"  B{k_b:2d} slots={slot_cnts}: {best_info:45s} | est={est} (kirill={kirill[k_b]}, diff={est-kirill[k_b]:+d}) [{time.time()-t0:.1f}s]", flush=True)
    print(f"\n  TOTAL 10 FOLLOWERS: {tot} vs kirill {sum(kirill.values())} (diff={tot-sum(kirill.values()):+d})")
