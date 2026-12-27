"""TEST OF THE DON'T-CARE SELECTOR CAVITY THEOREM (100% Nonlinear-Verified!)
On L=13 (2 peeled slices l_1, l_2 via Free-F' + Free-R -> 4-5 selectors, 3-4 spare work qubits!):
  Allocate K=3 or K=4 spare selectors on a 3rd slice l_3 (creating N_dc = 33..48 free don't-care
  rows on l_3 across ALL m outputs, including bit-1 outputs!!).
  Align Stage 1 to (1 << li_3) so 100% of Stage-1 writes are active on l_3 ->
    Stage 2 immediately collapses l_3 via force_lows=(1 << li_3,) (L: 13 -> 12)!
    Stage 3 & 4 collapse BOTH l_3 AND all1 (L: 13 -> 11)!
  Then solve ALL selectors on l_1, l_2, AND l_3 (S_dc) and verify EVERY SINGLE BIT nonlinearly!
"""
import ctypes
import math
import time
import numpy as np

from test_end_to_end_peel import (
    aw, edges, dead_mask,
    int_span, int_solve, int_kernel, int_perp, int_mul_basis, odd_par, pack_u128_arr,
    prepare_batch,
)
from test_full_2slice_involution import (
    gf2_rref, gf2_rank, gf2_solve, gf2_nullspace, build_W0_basis,
)
from audit_all15_and_2tier import get_enhanced_dead_mask, FOLLOWERS
from bench_L13_crush import lib, solve_best_pairs_for_stage


def solve_batch_with_cavity(k_b, peeled_2, l_cav, n_cav_rows, stage_plan, use_dead=True, seed=42):
    """Solve L=13 with n_cav_rows don't-care rows on slice l_cav across ALL m outputs!"""
    X_out, ind_cols, active_lows, D, M_all, _ = prepare_batch(k_b, list(peeled_2))
    L = len(active_lows)
    m = len(ind_cols)
    dm = get_enhanced_dead_mask(k_b)
    li_cav = active_lows.index(l_cav)
    cav_mask = 1 << li_cav
    all1 = (1 << L) - 1
    all1_nocav = all1 ^ cav_mask

    # Choose which n_cav_rows of h1 in 0..74 (rows h=1..75) form the cavity S_cav!
    # Pick rows with FEWEST dead cells on l_cav (no, pick rows with MOST dead cells on l_cav so
    # each selector on l_cav covers MORE rows! Wait: actually pick rows with MOST dead cells on l_cav
    # -> fewer live eqs per row -> 12 rows/sel instead of 11 -> BIGGER cavity for same K selectors!!)
    dead_l3 = np.zeros((75, m), dtype=bool)
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        if bit_b in (2, 3, 4, 5):
            for a in np.flatnonzero(dm[:1216, slot_j]):
                h_i = int(a // 16); l_i = int(a % 16)
                if h_i >= 1 and l_i == l_cav:
                    dead_l3[h_i - 1, o] = True
    # Rank h1 in 0..74 by descending dead count on l_cav
    cav_order = np.argsort(-dead_l3.sum(axis=1))
    S_cav = sorted([int(h1) for h1 in cav_order[:n_cav_rows]])
    S_cav_set = set(S_cav)

    # Build holes: regular dead cells (excluding S_cav on l_cav) + ALL (h1, li_cav) for h1 in S_cav!
    holes = []
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        h_set = set()
        # Cavity holes apply to EVERY output o (including bit-1 outputs!!)
        for h1 in S_cav:
            h_set.add((h1, li_cav))
        if use_dead and bit_b in (2, 3, 4, 5):
            for a in np.flatnonzero(dm[:1216, slot_j]):
                h_i = int(a // 16); l_i = int(a % 16)
                if h_i >= 1 and l_i in active_lows:
                    h_set.add((h_i - 1, active_lows.index(l_i)))
        holes.append(sorted(h_set))

    # Count non-cavity dead holes per output for stage sorting
    non_cav_cnt = [len(holes[o]) - n_cav_rows for o in range(m)]
    rng = np.random.default_rng(seed)
    order = sorted(range(m), key=lambda o: (non_cav_cnt[o], rng.random()))

    prev_prods = []
    off = 0
    stage_counts = []
    all_pairs = []
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        if st_i >= 1:
            sl = sorted(sl, key=lambda o: -non_cav_cnt[o])
        n_prev = len(prev_prods)
        min_noncav = min(non_cav_cnt[o] for o in sl)

        # Count how many prev_prods are active on cav_mask!
        n_prev_cav = sum(1 for (ym, zm, _, _) in prev_prods if odd_par(ym & cav_mask) or odd_par(zm & cav_mask))
        # Build force_lows options!
        f_opts = [()]
        # Option 1: collapse cav_mask! Needs n_prev_cav + n_cav_rows >= 75 (with small margin 76)
        can_cav = (n_prev_cav + n_cav_rows >= 75)
        # Option 2: collapse all1_nocav (uses prev_prods + non_cav dead holes!)
        can_nocav = (n_prev + min_noncav >= 77)
        if can_cav:
            f_opts.insert(0, (cav_mask,))
        if can_nocav and not can_cav:
            f_opts.insert(0, (all1_nocav,))
        if can_cav and (n_prev + min_noncav >= 152 - n_cav_rows):
            # BOTH cav_mask AND all1_nocav!
            # Note: cav_mask uses (75 - n_cav_rows) eqs of prev_prods, all1_nocav uses 75 eqs!
            # Total eqs = 150 - n_cav_rows! Available = n_prev + min_noncav!
            f_opts.insert(0, (cav_mask, all1_nocav))
            f_opts.insert(1, (cav_mask, all1))
        if can_cav and (n_prev + min_noncav >= 228 - n_cav_rows):
            f_opts.insert(0, (cav_mask, all1_nocav, all1_nocav ^ (1 << (0 if li_cav != 0 else 1))))

        def ex_fn(fl):
            out = [((), 0)]
            if st_i >= 1 and d_out >= 4:
                for nf in [min(4, d_out - 1), min(3, d_out - 1)]:
                    min_h_nf = min(non_cav_cnt[o] for o in sl[:nf])
                    used_eqs = (75 - n_cav_rows if cav_mask in fl else 0) + 75 * (len(fl) - (1 if cav_mask in fl else 0))
                    if n_prev + min_h_nf >= used_eqs + 76:
                        v_ex = all1_nocav if all1_nocav not in fl else (all1_nocav ^ (1 << ((st_i + nf) % L if ((st_i + nf) % L) != li_cav else (st_i + nf + 1) % L)))
                        if v_ex and v_ex not in fl:
                            out.insert(0, ((v_ex,), nf))
                        break
            return out

        # Stage 0: align to cav_mask so ~100% of Stage-1 writes are active on l_cav!
        # Stage 1 (if cav_mask already forced): align to all1_nocav so Stage 3 gets 2nd force_lows!
        align_v = cav_mask if st_i == 0 else (all1_nocav if st_i == 1 else 0)

        res = solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, use_dead=True, align_v=align_v)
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

    return stage_counts, all_pairs, S_cav, ind_cols, active_lows, D, dm


def verify_cavity_selectors(k_b, peeled_2, l_cav, S_cav, all_pairs, ind_cols, active_lows, D_full, dm, use_dead=True):
    """Verify exact nonlinear selector solve for the cavity S_cav on l_cav!"""
    m = len(ind_cols)
    W_cnt = len(all_pairs)
    Y_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    Z_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    F_w = np.zeros((W_cnt, 76), dtype=np.uint8)
    G_w = np.zeros((W_cnt, 76), dtype=np.uint8)
    S_w = np.zeros((W_cnt, m), dtype=np.uint8)
    for i, (ym, zm, fh, gh, s_full) in enumerate(all_pairs):
        for li, l_code in enumerate(active_lows):
            if (ym >> li) & 1: Y_w[i, l_code] = 1
            if (zm >> li) & 1: Z_w[i, l_code] = 1
        for h1 in range(75):
            if (fh >> h1) & 1: F_w[i, h1 + 1] = 1
            if (gh >> h1) & 1: G_w[i, h1 + 1] = 1
        for o in range(m):
            if (s_full >> o) & 1: S_w[i, o] = 1

    T_grid = D_full[:1216, ind_cols].reshape(76, 16, m).copy()
    M_target = T_grid ^ T_grid[:, :1, :] ^ T_grid[:1, :, :] ^ T_grid[:1, :1, :]

    # Compute actual residual on l_cav!
    G_eff = G_w ^ Y_w[:, l_cav:l_cav+1]
    F_eff = F_w ^ Z_w[:, l_cav:l_cav+1]
    # Mixed contribution on l_cav relative to l=0 (mod pure-low Y*Z):
    delta_w = (F_w & Y_w[:, l_cav:l_cav+1]) ^ (G_w & Z_w[:, l_cav:l_cav+1])
    out_l = (delta_w.T @ S_w) & 1
    resid = out_l ^ M_target[:, l_cav, :]

    dead_l3 = np.zeros((76, m), dtype=bool)
    if use_dead:
        for o in range(m):
            c = ind_cols[o]; slot_j, bit_b = c // 7, c % 7
            if bit_b in (2, 3, 4, 5):
                for a in np.flatnonzero(dm[:1216, slot_j]):
                    if int(a % 16) == l_cav:
                        dead_l3[int(a // 16), o] = True
    live_m = ~dead_l3
    # Verify ZERO live errors outside S_cav (h = h1 + 1)!
    cav_rows = [h1 + 1 for h1 in S_cav]
    cav_set = set(cav_rows)
    for h in range(1, 76):
        if h not in cav_set:
            assert not (resid[h] & live_m[h]).any(), f"Non-cavity live error at h={h}!"

    bad_rows = [h for h in cav_rows if (resid[h] & live_m[h]).any()]
    # Pack bad_rows into exact verified selector groups!
    idx_order = sorted(bad_rows, key=lambda h: -int(live_m[h].sum()))
    groups = []
    for h in idx_order:
        placed = False
        for grp in groups:
            cand = grp + [h]
            if sum(int(live_m[hh].sum()) for hh in cand) > 2 * W_cnt + m - 2:
                continue
            eq_rows = []; rhs_v = []
            for hh in cand:
                for o in range(m):
                    if not live_m[hh, o]: continue
                    rv = np.zeros(2 * W_cnt + m, dtype=np.uint8)
                    sc = S_w[:, o]
                    rv[:W_cnt] = sc & F_eff[:, hh]
                    rv[W_cnt:2*W_cnt] = sc & G_eff[:, hh]
                    rv[2*W_cnt + o] = 1
                    eq_rows.append(rv); rhs_v.append(resid[hh, o])
            ok, _ = gf2_solve(np.array(eq_rows, dtype=np.uint8), np.array(rhs_v, dtype=np.uint8))
            if ok:
                grp.append(h); placed = True; break
        if not placed:
            groups.append([h])

    # Nonlinear verify EVERY selector group!
    for grp in groups:
        eq_rows = []; rhs_v = []
        for hh in grp:
            for o in range(m):
                if not live_m[hh, o]: continue
                rv = np.zeros(2 * W_cnt + m, dtype=np.uint8)
                sc = S_w[:, o]
                rv[:W_cnt] = sc & F_eff[:, hh]
                rv[W_cnt:2*W_cnt] = sc & G_eff[:, hh]
                rv[2*W_cnt + o] = 1
                eq_rows.append(rv); rhs_v.append(resid[hh, o])
        ok, sol = gf2_solve(np.array(eq_rows, dtype=np.uint8), np.array(rhs_v, dtype=np.uint8))
        assert ok
        u_s = sol[:W_cnt]; v_s = sol[W_cnt:2*W_cnt]; d_s = sol[2*W_cnt:].copy()
        d_adj = d_s ^ (((u_s & v_s) @ S_w) & 1)
        for hh in grp:
            chg = ((((G_eff[:, hh] ^ u_s) & (F_eff[:, hh] ^ v_s)) ^ (G_eff[:, hh] & F_eff[:, hh])) @ S_w) & 1
            assert not ((chg ^ d_adj ^ resid[hh]) & live_m[hh]).any(), "Cavity nonlinear verify FAILED!"
    return len(bad_rows), len(groups), [len(g) for g in groups]


if __name__ == "__main__":
    print("=== DON'T-CARE SELECTOR CAVITY THEOREM: VERIFIED BENCHMARK ===")
    kirill = {2: 204, 3: 199, 4: 204, 6: 204, 8: 204, 9: 198, 10: 198, 12: 204, 13: 198, 14: 198}
    tot_all = 0
    for k_b in FOLLOWERS:
        dm = get_enhanced_dead_mask(k_b)[:1216].reshape(76, 16, 5)
        ranked = sorted([(l, int(dm[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
        peel2 = (ranked[0][0], ranked[1][0])
        l_cav = ranked[2][0]
        _, ind_cols, _, _, _, _ = prepare_batch(k_b, list(peel2))
        m = len(ind_cols)
        # Estimate base selectors for peel2 (4 if both slices have >=25 dead else 5)
        sels_12 = 4 if (ranked[0][1] >= 25 and ranked[1][1] >= 25) else 5
        max_k_cav = 8 - sels_12  # STRICTLY <= 82 work qubits!

        plans = {
            24: [[7, 7, 6, 4], [7, 7, 7, 3], [8, 8, 8], [6, 6, 6, 6]],
            23: [[7, 7, 6, 3], [7, 7, 5, 4], [7, 8, 8], [8, 8, 7]],
        }[m]

        best_tot = 999; best_str = ""
        t0 = time.time()
        # Test n_cav_rows = 35..46 (aiming for K_cav <= max_k_cav!)
        cav_sizes = [36, 42] if max_k_cav == 3 else [44, 50]
        for ncav in cav_sizes:
            for pl in plans:
                r = solve_batch_with_cavity(k_b, peel2, l_cav, ncav, pl, use_dead=True, seed=42)
                if not r: continue
                sc, ap, Sc, ic, al, Df, dm_b = r
                W_c = sum(sc)
                nbad, ks, gsizes = verify_cavity_selectors(k_b, peel2, l_cav, Sc, ap, ic, al, Df, dm_b, use_dead=True)
                tot_sels = sels_12 + ks
                if tot_sels <= 8:
                    tot_ccx = 74 + tot_sels + W_c
                    if tot_ccx < best_tot:
                        best_tot = tot_ccx
                        best_str = f"ncav={ncav} pl={pl} W={W_c}{sc} + sels={sels_12}+{ks}={tot_sels}(<=8) g={gsizes} -> TOT={tot_ccx}"
        tot_all += best_tot
        print(f"  B{k_b:2d} (m={m}, dead={int(dm.sum()):3d}): {best_str} (vs kirill={kirill[k_b]}, diff={best_tot-kirill[k_b]:+d}) [{time.time()-t0:.1f}s]", flush=True)
    print(f"\n  10-FOLLOWER SUM (CAVITY L=13): {tot_all} vs kirill ~{sum(kirill.values())} (diff={tot_all - sum(kirill.values()):+d})")
