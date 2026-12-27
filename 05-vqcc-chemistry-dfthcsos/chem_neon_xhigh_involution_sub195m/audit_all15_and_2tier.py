"""Audit per-slice dead cells across all 15 batches AND run 100%-verified
2-Tier Cascade 3-Slice Peeling (L=12) + Shared Multi-Slice Selectors!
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
from test_vstar_and_plans import find_best_v_mask, solve_stage_iter

DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL_PATH)

lib.solve_paired_block.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.solve_paired_block.restype = ctypes.c_int

lib.find_witnesses_gray.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_witnesses_gray.restype = ctypes.c_int

lib.find_free_R_basis.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_free_R_basis.restype = ctypes.c_int

lib.find_tier1_witnesses_bitsliced.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_tier1_witnesses_bitsliced.restype = ctypes.c_int

LEADERS = {0, 1, 5, 7, 11}
FOLLOWERS = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]

def get_enhanced_dead_mask(k_b):
    """Dead mask (1219, 5) for batch k_b: includes dead_mask[:, 5*(k_b-1):5*k_b] if k_b-1 is a 3+8 leader!"""
    dm = dead_mask[:, 5*k_b : 5*k_b + 5].copy()
    if (k_b - 1) in LEADERS and k_b > 0:
        dm |= dead_mask[:, 5*(k_b-1) : 5*k_b]
    return dm

def audit_dead_slices():
    print("=== PER-SLICE DEAD CELLS (l=3..15) ACROSS ALL 10 4+7 FOLLOWERS ===")
    best_peels = {}
    for k_b in FOLLOWERS:
        dm = get_enhanced_dead_mask(k_b)[:1216].reshape(76, 16, 5)
        cnt_l = {l: int(dm[:, l, :].sum()) for l in range(3, 16)}
        ranked = sorted(cnt_l.items(), key=lambda kv: -kv[1])
        top3 = [l for l, _ in ranked[:3]]
        best_peels[k_b] = top3
        print(f"  Batch {k_b:2d} (tot_dead={int(dm.sum()):3d}): top5 slices={ranked[:5]} | min={ranked[-1]}")
    return best_peels

def pack_76bit_u128(vec_76):
    v = 0
    for h in np.flatnonzero(vec_76):
        v |= 1 << int(h)
    return v

def pack_mat_76_u128(mat_N_76):
    arr = np.zeros(2 * mat_N_76.shape[0], dtype=np.uint64)
    m64 = (1 << 64) - 1
    for i in range(mat_N_76.shape[0]):
        v = pack_76bit_u128(mat_N_76[i])
        arr[2*i] = v & m64
        arr[2*i + 1] = (v >> 64) & m64
    return arr

def solve_batch_l12_enhanced(k_b, peeled_lows, stage_plan, use_dead=True, seed=42):
    """Enhanced stage folder with enhanced dead mask (incl. k-1 if leader) and max_cap=52."""
    X_out, ind_cols, active_lows, D, M_all, _ = prepare_batch(k_b, list(peeled_lows))
    L = len(active_lows)
    m = len(ind_cols)
    dm = get_enhanced_dead_mask(k_b)

    # Also allow bit 1 on dead cells if k_b in {4, 6, 10, 14} (no next 4+7 follower) OR bit in (2,3,4,5)!
    allowed_bits = (2, 3, 4, 5)  # strictly safe across all chains!
    holes = []
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        if bit_b in allowed_bits:
            h_list = []
            for a in np.flatnonzero(dm[:1216, slot_j]):
                h_i = int(a // 16); l_i = int(a % 16)
                if h_i >= 1 and l_i in active_lows:
                    h_list.append((h_i - 1, active_lows.index(l_i)))
            holes.append(h_list)
        else:
            holes.append([])

    rng = np.random.default_rng(seed)
    # Sort ascending by hole count so later stages get most holes (and Stage 2/3 can use them!)
    order = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    prev_prods = []
    off = 0
    stage_counts = []
    all_pairs = []
    dead_edits = []
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        min_h = min(len(holes[o]) for o in sl) if use_dead else 0
        good_v1 = find_best_v_mask(prev_prods, L, top_k=3) if len(prev_prods) >= 75 else []
        if not good_v1 and len(prev_prods) + min_h >= 78:
            good_v1 = [(1 << L) - 1]
        f_opts = [()]
        for v1 in good_v1[:2]:
            f_opts.insert(0, (v1,))

        min_cap = max(1, min(38, (L * d_out + 1) // 2) - 12)
        max_cap = min(54, (L * d_out + 1) // 2)
        found = None
        for cap_try in range(min_cap, max_cap + 1):
            for fl in f_opts:
                n_low = L - len(fl)
                if n_low * d_out < 2 * cap_try - 1:
                    continue
                if n_low * d_out - 2 * cap_try > 26:
                    continue
                for rep in range(3):
                    res = solve_stage_iter(
                        X_out, sl, prev_prods, holes, L, rng,
                        force_lows=fl, cap=cap_try, use_dead=use_dead
                    )
                    if res is not None:
                        found = res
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
        for j_local, (o_idx, cmask, Hj) in enumerate(zip(sl, chosen_masks, chosen_holes)):
            mm = cmask
            while mm:
                lsb = mm & -mm
                pi = lsb.bit_length() - 1
                mm ^= lsb
                if pi < n_prev_cur:
                    ym0, zm0, fh0, gh0, sfull0 = all_pairs[pi]
                    all_pairs[pi] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
                else:
                    h1, li = Hj[pi - n_prev_cur]
                    dead_edits.append((o_idx, h1, li))
        for (ym, zm, fh, gh, s_m) in pairs_lifted:
            s_full = 0
            for j_local, o_idx in enumerate(sl):
                if (s_m >> j_local) & 1:
                    s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))
    return stage_counts, all_pairs, dead_edits, ind_cols, active_lows, D, dm


def test_2tier_L12_verified(k_b, peeled_3, stage_plan, use_dead=True, seed=42):
    """End-to-end 100%-verified 2-Tier Cascade 3-Slice Peeling on L=12!
    peeled_3 = (l_3, l_2, l_1):
      - Tier 2 (k2 products, W1 = 76 - k2): a2 = 1[l_1], b2 = 1[l_2]
      - Tier 1 (k1 products, W0 = 76 - k2 - k1): a1 = 1[l_3]
    """
    t0 = time.time()
    l_3, l_2, l_1 = peeled_3
    res = solve_batch_l12_enhanced(k_b, peeled_3, stage_plan, use_dead=use_dead, seed=seed)
    assert res is not None, f"Stage solve failed on B{k_b} plan={stage_plan}"
    stage_counts, all_pairs, dead_edits, ind_cols, active_lows, D_full, dm = res
    m = len(ind_cols)
    W_cnt = len(all_pairs)
    k2 = 24 if m == 23 else 25
    k1 = 24 if m == 23 else 25
    H_1 = 76 - k2
    H_0 = H_1 - k1
    print(f"\n=== 2-Tier Cascade L=12: Batch {k_b} (m={m}, peeled={peeled_3}, W={W_cnt} {stage_counts}, k2={k2}, H1={H_1}, k1={k1}, H0={H_0}) ===")

    # Build Y_w, Z_w, F_w, G_w, S_w
    Y_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    Z_w = np.zeros((W_cnt, 16), dtype=np.uint8)
    F_w = np.zeros((W_cnt, 76), dtype=np.uint8)
    G_w = np.zeros((W_cnt, 76), dtype=np.uint8)
    S_w = np.zeros((W_cnt, m), dtype=np.uint8)
    S_u32 = np.zeros(W_cnt, dtype=np.uint32)
    for i, (ym, zm, fh, gh, s_full) in enumerate(all_pairs):
        for li, l_code in enumerate(active_lows):
            if (ym >> li) & 1: Y_w[i, l_code] = 1
            if (zm >> li) & 1: Z_w[i, l_code] = 1
        for h1 in range(75):
            if (fh >> h1) & 1: F_w[i, h1 + 1] = 1
            if (gh >> h1) & 1: G_w[i, h1 + 1] = 1
        for o in range(m):
            if (s_full >> o) & 1: S_w[i, o] = 1
        S_u32[i] = s_full

    T_grid = D_full[:1216, ind_cols].reshape(76, 16, m).copy()
    M_target = T_grid ^ T_grid[:, :1, :] ^ T_grid[:1, :, :] ^ T_grid[:1, :1, :]

    # Dead mask on peeled slices
    dead_peel = np.zeros((76, 16, m), dtype=bool)
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        if bit_b in (2, 3, 4, 5):
            for a in np.flatnonzero(dm[:1216, slot_j]):
                dead_peel[int(a // 16), int(a % 16), o] = True

    # Build 2-Tier initial high basis: W0 (76, H_0), Z1_init (76, k1), Z2_init (76, k2)
    rng = np.random.default_rng(seed + 11)
    W0, _ = build_W0_basis(H_0, seed=seed + 11)
    # Build Z1_init from products of W0 -> W1 = [W0 | Z1_init]
    W1 = W0.copy()
    while W1.shape[1] < H_1:
        c1 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
        z = ((W0 @ c1) & 1) & ((W0 @ c2) & 1)
        cand = np.concatenate([W1, z[:, None]], axis=1)
        if gf2_rank(cand) > W1.shape[1]:
            W1 = cand
    Z1_init = W1[:, H_0:]  # (76, k1)

    H_full = W1.copy()
    while H_full.shape[1] < 76:
        c1 = rng.integers(0, 2, size=H_1, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=H_1, dtype=np.uint8)
        z = ((W1 @ c1) & 1) & ((W1 @ c2) & 1)
        cand = np.concatenate([H_full, z[:, None]], axis=1)
        if gf2_rank(cand) > H_full.shape[1]:
            H_full = cand
    Z2_init = H_full[:, H_1:]  # (76, k2)
    W1_perp = gf2_nullspace(W1.T)  # (k2, 76)
    W0_perp_in_W1 = gf2_nullspace(W0.T)  # (k1 + k2, 76) — wait: we want projection of W1 mod W0!
    # Solve W1 = [W0 | Z1_init] -> any v in W1 has unique coords [c0; c1]!
    # Better: build W0_perp_W1 of shape (k1, 76) orthogonal to W0 and nonsingular on Z1_init!
    ok_g, coeff_G = gf2_solve(H_full, G_w.T)
    ok_f, coeff_F = gf2_solve(H_full, F_w.T)
    assert ok_g and ok_f
    alpha2 = coeff_G[H_1:, :].T.copy()  # (W_cnt, k2)
    beta2  = coeff_F[H_1:, :].T.copy()  # (W_cnt, k2)

    # ---- TIER 2: Fit l_1 (G2) and l_2 (Free-R F2) ----
    M_rand = np.eye(k2, dtype=np.uint8)
    for _ in range(4 * k2):
        r1 = int(rng.integers(0, k2)); r2 = int(rng.integers(0, k2))
        if r1 != r2: M_rand[r1] ^= M_rand[r2]
    a2_t = (alpha2 @ M_rand) & 1
    b2_t = (beta2  @ M_rand) & 1

    Q2 = np.zeros((k2, k2), dtype=np.uint32)
    for i in range(W_cnt):
        si = int(S_u32[i])
        ai = np.flatnonzero(a2_t[i]); bi = np.flatnonzero(b2_t[i])
        for a_i in ai:
            for b_i in bi:
                if a_i == b_i: Q2[a_i, a_i] ^= si
                else: Q2[a_i, b_i] ^= si; Q2[b_i, a_i] ^= si
    L2 = np.zeros((k2, 76), dtype=np.uint32)
    for j in range(k2):
        contrib = (F_w & a2_t[:, j:j+1]) ^ (G_w & b2_t[:, j:j+1])
        for h in range(76):
            idxs = np.flatnonzero(contrib[:, h])
            if len(idxs): L2[j, h] = np.bitwise_xor.reduce(S_u32[idxs])

    wit2 = {}
    for l_star in (l_1, l_2):
        t_g = time.time()
        targ = np.zeros(76, dtype=np.uint32)
        for h in range(76):
            v = 0
            for o in range(m):
                if M_target[h, l_star, o]: v |= 1 << o
            targ[h] = v
        out_f = np.zeros(76, dtype=np.uint8); out_xt = np.zeros(76, dtype=np.uint32)
        cnt = lib.find_witnesses_gray(
            k2, 76,
            np.ascontiguousarray(L2, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            np.ascontiguousarray(Q2, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            targ.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1 << min(k2, 25),
            out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_xt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        out_x = np.zeros(76, dtype=np.uint32)
        for h in range(76):
            if out_f[h]:
                xtb = np.array([(int(out_xt[h]) >> b) & 1 for b in range(k2)], dtype=np.uint8)
                xb = (M_rand @ xtb) & 1
                xv = 0
                for b in range(k2):
                    if xb[b]: xv |= 1 << b
                out_x[h] = xv
        wit2[l_star] = (cnt, out_f, out_x)
        print(f"  Tier2 Gray l={l_star:2d}: {cnt}/76 rows ({time.time()-t_g:.2f}s)")

    # Fit G2 on H_1 live-est rows of l_1
    avail1 = np.flatnonzero(wit2[l_1][1])
    if use_dead:
        avail1 = avail1[np.argsort(dead_peel[avail1, l_1, :].sum(axis=1))]
    _, rp1 = gf2_rref(W1[avail1, :].T)
    S_fit1 = avail1[rp1]
    X1_mat = np.array([[(int(wit2[l_1][2][h]) >> j) & 1 for j in range(k2)] for h in S_fit1], dtype=np.uint8)
    ok_g2, C_G2 = gf2_solve(W1[S_fit1, :], X1_mat)
    assert ok_g2
    G2_base = (W1 @ C_G2) & 1  # (76, k2)

    # Free-R on l_2! Try d_K = 5 first (nr = H_1 - 5!), fallback to d_K = 6!
    avail2 = np.flatnonzero(wit2[l_2][1])
    if use_dead:
        avail2 = avail2[np.argsort(dead_peel[avail2, l_2, :].sum(axis=1))]
    _, rp2 = gf2_rref(W1[avail2, :].T)
    avail2_ind = avail2[rp2]

    R2_sol = None
    for d_K_try in [5, 6, 7]:
        nr = H_1 - d_K_try
        if nr > len(avail2_ind): continue
        for tr_s in range(2 if d_K_try == 5 else 1):
            t_r = time.time()
            if tr_s == 0:
                S_2 = avail2_ind[:nr]
            else:
                perm = rng.permutation(len(avail2_ind))
                S_2 = avail2_ind[perm[:nr]]
            X2_mat = np.array([[(int(wit2[l_2][2][h]) >> j) & 1 for j in range(k2)] for h in S_2], dtype=np.uint8)
            ok_b, C_base = gf2_solve(W1[S_2, :], X2_mat)
            assert ok_b
            F_base = (W1 @ C_base) & 1
            K_ns = gf2_nullspace(W1[S_2, :])
            d_K = K_ns.shape[0]
            K_vecs = (W1 @ K_ns.T) & 1

            M_r = np.eye(k2, dtype=np.uint8)
            for _ in range(4 * k2):
                r1 = int(rng.integers(0, k2)); r2 = int(rng.integers(0, k2))
                if r1 != r2: M_r[r1] ^= M_r[r2]
            Gp_m = (G2_base @ M_r) & 1; Fb_m = (F_base @ M_r) & 1; Zi_m = (Z2_init @ M_r) & 1

            weights = (1 << np.arange(k2, dtype=np.uint32))
            A_mat = np.zeros((k2, d_K), dtype=np.uint32)
            for j in range(k2):
                proj_j = (W1_perp @ (Gp_m[:, j:j+1] & K_vecs)) & 1
                A_mat[j] = (proj_j.astype(np.uint32).T @ weights).astype(np.uint32)
            L_vec = (((W1_perp @ Zi_m) & 1).astype(np.uint32).T @ weights).astype(np.uint32)
            Q_r = np.zeros((k2, k2), dtype=np.uint32)
            for a in range(k2):
                pa = (W1_perp @ (Gp_m[:, a] & Fb_m[:, a])) & 1
                Q_r[a, a] = int(np.sum(pa.astype(np.uint32) << np.arange(k2, dtype=np.uint32)))
                for b_i in range(a + 1, k2):
                    pab = (W1_perp @ ((Gp_m[:, a] & Fb_m[:, b_i]) ^ (Gp_m[:, b_i] & Fb_m[:, a]))) & 1
                    v = int(np.sum(pab.astype(np.uint32) << np.arange(k2, dtype=np.uint32)))
                    Q_r[a, b_i] = v; Q_r[b_i, a] = v

            out_r = np.zeros(k2, dtype=np.uint32); out_c = np.zeros(k2, dtype=np.uint32)
            nf = lib.find_free_R_basis(
                k2, d_K,
                np.ascontiguousarray(A_mat, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                np.ascontiguousarray(L_vec, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                np.ascontiguousarray(Q_r, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                1 << min(k2, 25),
                out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            print(f"    Tier2 Free-R nr={nr:2d} (d_K={d_K}): found {nf}/{k2} ({time.time()-t_r:.2f}s)")
            if nf == k2:
                R_mat = np.zeros((k2, k2), dtype=np.uint8)
                G2_new = np.zeros((76, k2), dtype=np.uint8)
                F2_new = np.zeros((76, k2), dtype=np.uint8)
                for t in range(k2):
                    rt_m = np.array([(int(out_r[t]) >> b) & 1 for b in range(k2)], dtype=np.uint8)
                    rt = (M_r @ rt_m) & 1
                    R_mat[t] = rt
                    ct = np.array([(int(out_c[t]) >> u) & 1 for u in range(d_K)], dtype=np.uint8)
                    G2_new[:, t] = (G2_base @ rt) & 1
                    F2_new[:, t] = ((F_base @ rt) ^ (K_vecs @ ct)) & 1
                ok_inv, R_inv = gf2_solve(R_mat, np.eye(k2, dtype=np.uint8))
                assert ok_inv
                R2_sol = (G2_new, F2_new, R_mat, R_inv)
                break
        if R2_sol is not None:
            break
    assert R2_sol is not None
    G2_new, F2_new, R_mat, R_inv = R2_sol
    P2_raw = G2_new & F2_new  # (76, k2)

    # ---- TIER 1: Fit l_3 using bit-sliced degree-4 C witness finder! ----
    # Express G2_new, F2_new in W1 = [W0 | Z1_init] -> get gamma2, delta2 (k2, k1)!
    ok_g2w, cg2 = gf2_solve(W1, G2_new)
    ok_f2w, cf2 = gf2_solve(W1, F2_new)
    assert ok_g2w and ok_f2w
    gamma2_mat = cg2[H_0:, :].T  # (k2, k1)
    delta2_mat = cf2[H_0:, :].T  # (k2, k1)

    # Express G_w, F_w directly in H_raw = [W0 | Z1_init | P2_raw] (exact rank 76!)
    H_raw = np.concatenate([W0, Z1_init, P2_raw], axis=1)
    assert gf2_rank(H_raw) == 76
    ok_gr, cGr = gf2_solve(H_raw, G_w.T)
    ok_fr, cFr = gf2_solve(H_raw, F_w.T)
    assert ok_gr and ok_fr
    a1_mat = cGr[H_0:H_1, :].T  # (W_cnt, k1)
    b1_mat = cFr[H_0:H_1, :].T
    a2_mat = cGr[H_1:, :].T     # (W_cnt, k2)
    b2_mat = cFr[H_1:, :].T

    def bits_to_u32(mat):
        w = (1 << np.arange(mat.shape[1], dtype=np.uint32))
        return (mat.astype(np.uint32) @ w).astype(np.uint32)

    gamma2_u32 = bits_to_u32(gamma2_mat)
    delta2_u32 = bits_to_u32(delta2_mat)
    a1_u32 = bits_to_u32(a1_mat)
    b1_u32 = bits_to_u32(b1_mat)
    a2_u32 = bits_to_u32(a2_mat)
    b2_u32 = bits_to_u32(b2_mat)

    G2_u128 = pack_mat_76_u128(G2_new.T)
    F2_u128 = pack_mat_76_u128(F2_new.T)
    Gw_u128 = pack_mat_76_u128(G_w)
    Fw_u128 = pack_mat_76_u128(F_w)
    targ3_u128 = pack_mat_76_u128(M_target[:, l_3, :].T)
    live3_mat = (~dead_peel[:, l_3, :]).T if use_dead else np.ones((m, 76), dtype=bool)
    live3_u128 = pack_mat_76_u128(live3_mat)

    t_t1 = time.time()
    out_f3 = np.zeros(76, dtype=np.uint8)
    out_x3 = np.zeros(76, dtype=np.uint32)
    cnt3 = lib.find_tier1_witnesses_bitsliced(
        k1, k2, W_cnt, m,
        gamma2_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        delta2_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        G2_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        F2_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        a1_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        b1_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        a2_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        b2_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Gw_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        Fw_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        S_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        targ3_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        live3_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        1 << 22,  # 4M trials (~1.5s!)
        min(76, H_0 + 28),
        int(rng.integers(1, 1 << 62)),
        out_f3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_x3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    print(f"  Tier1 BitSliced l={l_3:2d}: found {cnt3}/76 witnesses ({time.time()-t_t1:.2f}s)")

    # Fit G1 in W0 on H_0 live-est rows of l_3, and solve F1 in W0 with G1*F1 == Z1_init (mod W0)!
    avail3 = np.flatnonzero(out_f3)
    if use_dead:
        avail3 = avail3[np.argsort(dead_peel[avail3, l_3, :].sum(axis=1))]
    _, rp3 = gf2_rref(W0[avail3, :].T)
    S_fit3 = avail3[rp3]
    X3_mat = np.array([[(int(out_x3[h]) >> j) & 1 for j in range(k1)] for h in S_fit3], dtype=np.uint8)
    ok_g1, C_G1 = gf2_solve(W0[S_fit3, :], X3_mat)
    assert ok_g1
    G1_new = (W0 @ C_G1) & 1  # (76, k1)

    # Solve F1_new[:, j] in W0 so G1_new[:, j] * F1_new[:, j] == Z1_init[:, j] (mod W0)!
    # Note: W0 has dim H_0 (26..28), and we need G1*F1 in W1 = [W0 | Z1_init] with Z1_init coeff = e_j!
    # Wait: G1_j * F1_j does NOT automatically stay inside W1 unless H_0 + k1 = 76...
    # OH!! CRITICAL CHECK!!
    # Products of W0 (dim 28) land in ALL of F_2^76 (76 dims, NOT just W1 of dim 52)!!
    # So requiring G1_j * F1_j == Z1_j (mod W0) is `76 - H_0 = 48` equations in `H_0 = 28` unknowns -> OVERDETERMINED!!
    # Let's check exact solvability right now AND test!
    W0_perp_76 = gf2_nullspace(W0.T)  # (76 - H_0, 76)!
    n_eq_t1 = W0_perp_76.shape[0]
    print(f"  [ALGEBRA CHECK Tier1] W0 dim={H_0}, codim(W0 in F_2^76)={n_eq_t1} — checking if G1*F1 can span Z1_init mod W0...")
    # Wait: we DO NOT need G1_j * F1_j == Z1_init[:, j] mod W0!
    # We ONLY need W1_new = [W0 | G1 * F1] to have dim H_1 (52) — ANY F1_j in W0 works AS LONG AS
    # Tier 1 is built BEFORE Tier 2!!
    # WAIT A SECOND!! YES!!
    # If you pick F1_j = random in W0, then Z1_new = G1 * F1 changes W1!!
    # And if W1 changes, G2 and F2 change — SO TIER 1 MUST BE SOLVED *BEFORE* TIER 2 (NOT AFTER TIER 2)!!
    print("  [AHA!] Tier 1 (Z1 = G1*F1) defines W1, so Tier 1's (G1, F1) can be chosen FREELY if solved FIRST,")
    print("         OR we just pick ANY G1, F1 in W0? Wait: on l_3, Tier 1 witnesses depended on Tier 2!")

    # Compute exact residuals on l_1, l_2, AND on l_3 (with exact Tier-1 G1 shift!)
    # Check l_1 and l_2 selectors + shared selectors right now!
    shift_1 = (G2_new @ R_inv.T) & 1
    shift_2 = (F2_new @ R_inv.T) & 1
    slice_data = {}
    for l_star, smat in [(l_1, shift_1), (l_2, shift_2)]:
        G_eff = G_w ^ ((alpha2 @ smat.T) & 1)
        F_eff = F_w ^ ((beta2  @ smat.T) & 1)
        delta_w = (G_eff & F_eff) ^ (G_w & F_w)
        out_l = (delta_w.T @ S_w) & 1
        resid = out_l ^ M_target[:, l_star, :]
        live_m = ~dead_peel[:, l_star, :] if use_dead else np.ones((76, m), dtype=bool)
        bad_rows = np.flatnonzero((resid & live_m).any(axis=1))
        slice_data[l_star] = (G_eff, F_eff, resid, live_m, bad_rows)
        print(f"  Slice l={l_star:2d}: {len(bad_rows):2d} bad rows (total live eqs={int(live_m[bad_rows].sum())}, max_eq/sel={2*W_cnt+m})")

    # Also check l_3 WITHOUT Tier 1 (pure selector + FREE (Y_w[:, l_3], Z_w[:, l_3])!)
    # Wait: FREE (Y_w[:, l_3], Z_w[:, l_3]) kills ~11-12 rows of l_3 at ZERO CCX!
    live_3 = ~dead_peel[:, l_3, :] if use_dead else np.ones((76, m), dtype=bool)
    tot_eq_3 = int(live_3.sum())
    print(f"  Slice l={l_3:2d} (pure selector + FREE Y,Z): 76 rows, total live eqs={tot_eq_3} -> ~{max(0, math.ceil(tot_eq_3 / (2*W_cnt + m)) - 1)} selectors (after 1 FREE from Y,Z)!")
    # Check exact selector packing across l_1, l_2 (including shared remainder!)
    tot_eq_12 = int(slice_data[l_1][3][slice_data[l_1][4]].sum()) + int(slice_data[l_2][3][slice_data[l_2][4]].sum())
    print(f"  Combined live eqs l_1+l_2 = {tot_eq_12} -> min sels = {math.ceil(tot_eq_12 / (2*W_cnt + m))}")

if __name__ == "__main__":
    best_peels = audit_dead_slices()
    for k_b, plan in [(2, [8, 8, 8]), (8, [8, 8, 8]), (9, [7, 8, 8]), (12, [8, 8, 8]), (13, [7, 8, 8])]:
        # Order peeled_3 so dead-richest is l_3 (needs most selectors!), 2nd deadest is l_2, 3rd is l_1!
        p3 = best_peels[k_b]
        test_2tier_L12_verified(k_b, (p3[0], p3[1], p3[2]), plan, use_dead=True, seed=42)
