"""Test v*-aligned prev_prods + optimal v_mask selection + comprehensive stage plans
across L=13, 12, 11, 10 on Batch 2 (m=24), Batch 8 (m=24), Batch 9 (m=23), Batch 1 (m=30)!
"""
import ctypes
import time
import numpy as np
from bench_superweapons import (
    lib, aw, edges, dead_mask,
    int_span, int_solve, int_kernel, int_perp, int_mul_basis, odd_par, pack_u128_arr,
    prepare_batch, solve_stage_iter,
)

def find_best_v_mask(prev_prods, L, exclude_masks=(), top_k=4):
    """Find low masks v in 1..(1<<L)-1 maximizing number of active prev_prods (and full rank 75!)."""
    nP = len(prev_prods)
    if nP < 75:
        return []
    # Compute active count for every v in 1..(1<<L)-1 using fast numpy!
    ym = np.array([p[0] for p in prev_prods], dtype=np.uint32)
    zm = np.array([p[1] for p in prev_prods], dtype=np.uint32)
    # Count popcount parity via lookup table for 16-bit ints!
    par16 = np.zeros(1 << L, dtype=np.uint8)
    for i in range(1, 1 << L):
        par16[i] = par16[i >> 1] ^ (i & 1)
    # Sample or enumerate all 2^L - 1 (<= 8191 for L <= 13!)
    best = []
    # Fast vectorized over chunks of v
    all_v = np.arange(1, 1 << L, dtype=np.uint32)
    if exclude_masks:
        ex_piv = int_span(list(exclude_masks))
    else:
        ex_piv = {}
    # Vectorized active count: chunked to keep RAM tiny
    counts = np.zeros(len(all_v), dtype=np.int32)
    for start in range(0, len(all_v), 512):
        vc = all_v[start:start+512, None]  # (B, 1)
        py = par16[vc & ym[None, :]]
        pz = par16[vc & zm[None, :]]
        counts[start:start+512] = (py | pz).sum(axis=1)
    order = np.argsort(-counts)
    out = []
    for idx in order[:64]:
        v = int(all_v[idx])
        c = int(counts[idx])
        if c < 75:
            break
        if ex_piv and int_solve(ex_piv, v) is not None:
            continue
        # Check exact GF(2) rank of active prev_prods on v!
        vecs = []
        for (y_i, z_i, f_i, g_i) in prev_prods:
            val = (f_i if odd_par(y_i & v) else 0) ^ (g_i if odd_par(z_i & v) else 0)
            if val:
                vecs.append(val)
        if len(int_span(vecs)) == 75:
            out.append((v, c))
            if len(out) >= top_k:
                break
    return [v for v, _ in out]

def solve_batch_smart(k_b, peeled_lows, stage_plan, use_dead=False, seed=42):
    X_out, ind_cols, active_lows, D, M_all, holes = prepare_batch(k_b, peeled_lows)
    L = len(active_lows)
    m = len(ind_cols)
    rng = np.random.default_rng(seed)
    order = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    prev_prods = []
    off = 0
    stage_counts = []
    all_pairs = []
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        min_h = min(len(holes[o]) for o in sl) if use_dead else 0
        # Find BEST full-rank v_masks from prev_prods (no longer failing due to 25% vanishing!)
        good_v1 = find_best_v_mask(prev_prods, L, top_k=3) if len(prev_prods) >= 75 else []
        if not good_v1 and len(prev_prods) + min_h >= 78:
            good_v1 = [(1 << L) - 1]
        f_opts = [()]
        for v1 in good_v1[:2]:
            f_opts.insert(0, (v1,))
        if len(prev_prods) + min_h >= 155 and good_v1:
            v1 = good_v1[0]
            good_v2 = find_best_v_mask(prev_prods, L, exclude_masks=(v1,), top_k=2)
            for v2 in good_v2[:1]:
                f_opts.insert(0, (v1, v2))

        min_cap = max(1, min(38, (L * d_out + 1) // 2) - 14)
        max_cap = min(46, (L * d_out + 1) // 2)
        found = None
        for cap_try in range(min_cap, max_cap + 1):
            for fl in f_opts:
                n_low = L - len(fl)
                if n_low * d_out < 2 * cap_try - 1:
                    continue
                if n_low * d_out - 2 * cap_try > 24:
                    continue
                # Also try extra_lows with nfirst=3 when enough prev_prods!
                ex_opts = [((), 0)]
                if len(prev_prods) + min_h >= 75 * (len(fl) + 1) + 4 and d_out >= 5:
                    v_ex = good_v1[1] if (len(fl) == 1 and len(good_v1) >= 2) else int(rng.integers(1, 1 << L))
                    if v_ex not in fl:
                        ex_opts.insert(0, ((v_ex,), min(3, d_out - 1)))
                for ex, nf in ex_opts:
                    for rep in range(3):
                        res = solve_stage_iter(
                            X_out, sl, prev_prods, holes, L, rng,
                            force_lows=fl, extra_lows=ex, nfirst=nf, cap=cap_try, use_dead=use_dead
                        )
                        if res is not None:
                            found = res
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            return None
        pairs_lifted, chosen_masks, chosen_holes = found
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
                if (s_m >> j_local) & 1:
                    s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))
    return stage_counts, all_pairs

if __name__ == "__main__":
    print("=== SMART v_mask + STAGE PLAN EXPLORATION ===")
    cases = [
        (2, 2, [7, 7, 6, 4]),
        (2, 2, [8, 8, 8]),
        (2, 3, [8, 8, 8]),
        (2, 3, [8, 7, 5, 4]),
        (2, 3, [9, 8, 7]),
        (2, 4, [8, 8, 8]),
        (2, 4, [9, 8, 7]),
        (2, 5, [9, 9, 6]),
        (2, 5, [8, 8, 8]),
        (9, 3, [8, 8, 7]),
        (9, 3, [9, 8, 6]),
        (9, 4, [8, 8, 7]),
        (9, 4, [9, 8, 6]),
        (1, 3, [8, 8, 7, 7]),
        (1, 3, [9, 8, 7, 6]),
        (1, 4, [8, 8, 7, 7]),
        (1, 4, [9, 9, 6, 6]),
    ]
    for k_b, kp, plan in cases:
        peeled = list(range(16 - kp, 16))
        t0 = time.time()
        r0 = solve_batch_smart(k_b, peeled, plan, use_dead=False, seed=42)
        r1 = solve_batch_smart(k_b, peeled, plan, use_dead=True, seed=42)
        dt = time.time() - t0
        s0 = f"{sum(r0[0]):3d} {r0[0]}" if r0 else "FAIL"
        s1 = f"{sum(r1[0]):3d} {r1[0]}" if r1 else "FAIL"
        print(f"  B{k_b:2d} L={15-kp:2d} plan={str(plan):15s}: no_dead={s0:21s} | dead={s1:21s} ({dt:.1f}s)", flush=True)
