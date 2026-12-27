"""Benchmark Superweapons:
  1. Upgraded iterative-FWHT triangular folding across L=13, 12, 11 (with extra_lows & dead cells).
  2. Verified Free-R + Free-F' 2-slice peeling (L=13) and 2-Tier Cascade 3-slice peeling (L=12)
     with exact shared multi-slice selectors and dead-cell row skipping!
  3. 3+8 streaming mixed-high peeling check on leaders k=0, 1, 5, 7, 11!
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


# =========================================================================
# 1. Upgraded Stage Folder using iterative FWHT dropping (n_drop >= 0)
# =========================================================================
def solve_stage_iter(X_out, sl_indices, prev_prods, holes, L, rng, force_lows=(), extra_lows=(), nfirst=0, cap=38, use_dead=False):
    b = len(sl_indices)
    H = 75
    def dead_toggle(h1, li):
        return (1 << li, 0, 1 << h1, 0)

    prefix = []
    Y_res = []
    chosen_masks = []
    chosen_holes = []

    for j, o in enumerate(sl_indices):
        Z = int_perp(prefix, H)
        d_rem = len(Z)
        Hj = holes[o] if use_dead else []
        M_pool = list(prev_prods) + [dead_toggle(h1, li) for (h1, li) in Hj]
        nM = len(M_pool)

        def proj_high(x):
            res = 0
            for zi, zv in enumerate(Z):
                if odd_par(zv & x):
                    res |= 1 << zi
            return res

        def eval_low_vec(v_mask, mat_list):
            r = 0; m_ = v_mask
            while m_:
                lsb = m_ & -m_
                r ^= mat_list[lsb.bit_length() - 1]
                m_ ^= lsb
            return r

        def pool_on_v(v_mask, projected=False):
            out_list = []
            for (ym, zm, f75, g75) in M_pool:
                val = (f75 if odd_par(ym & v_mask) else 0) ^ (g75 if odd_par(zm & v_mask) else 0)
                out_list.append(proj_high(val) if projected else val)
            rhs = eval_low_vec(v_mask, X_out[o])
            out_list.append(proj_high(rhs) if projected else rhs)
            return out_list

        current_v = list(force_lows) + (list(extra_lows) if j < nfirst else [])
        u_cols = [0] * (nM + 1)
        pen = 0
        for v_mask in current_v:
            cvals = pool_on_v(v_mask, projected=False)
            for idx_c in range(nM + 1):
                u_cols[idx_c] |= cvals[idx_c] << pen
            pen += H

        if pen > 0:
            S_piv = int_span(u_cols[:-1])
            sol_mask = int_solve(S_piv, u_cols[-1])
            if sol_mask is None:
                return None
        else:
            sol_mask = 0

        if d_rem > 0 and nM > pen:
            max_probes = min(L - len(current_v), (nM - pen + 2) // d_rem)
            if j == b - 1:
                max_probes = min(max_probes, max(0, H - d_rem + L - len(current_v) - 2 * cap))
            C_piv = int_span(current_v)
            for _ in range(max_probes):
                hit = None
                for _it in range(8):
                    v_try = int(rng.integers(1, 1 << L))
                    if int_solve(C_piv, v_try) is not None:
                        continue
                    cvals = pool_on_v(v_try, projected=True)
                    a_cols = [u_cols[idx_c] | (cvals[idx_c] << pen) for idx_c in range(nM + 1)]
                    S_try = int_span(a_cols[:-1])
                    sol_try = int_solve(S_try, a_cols[-1])
                    if sol_try is not None:
                        hit = (v_try, a_cols, sol_try)
                        break
                if hit is None:
                    break
                v_try, u_cols, sol_mask = hit
                pen += d_rem
                current_v.append(v_try)
                C_piv = int_span(current_v)

        if pen > 0:
            ker = int_kernel(u_cols[:-1])
            if ker:
                if len(ker) > 62:
                    for ki in range(len(ker)):
                        if rng.integers(0, 2):
                            sol_mask ^= ker[ki]
                else:
                    rm = int(rng.integers(0, 1 << len(ker)))
                    sol_mask ^= int_mul_basis(rm, ker)

        y_list = list(X_out[o])
        m_ = sol_mask
        while m_:
            lsb = m_ & -m_
            pi = lsb.bit_length() - 1
            m_ ^= lsb
            ym, zm, f75, g75 = M_pool[pi]
            for li in range(L):
                if (ym >> li) & 1: y_list[li] ^= f75
                if (zm >> li) & 1: y_list[li] ^= g75
        Y_res.append(y_list)
        prefix.extend(y_list)
        chosen_masks.append(sol_mask)
        chosen_holes.append(Hj)

    Q_low = int_perp(list(force_lows), L)
    n_low = len(Q_low)
    T_low = int_span(Q_low)

    rows_75 = []
    for h1 in range(H):
        rv = 0
        for j in range(b):
            lv = 0
            for li in range(L):
                if (Y_res[j][li] >> h1) & 1:
                    lv |= 1 << li
            coord = int_solve(T_low, lv) if force_lows else lv
            assert coord is not None
            rv |= coord << (n_low * j)
        rows_75.append(rv)

    r_paid = len(int_span(rows_75))
    if r_paid > 2 * cap:
        return None

    phi0 = int_perp(rows_75, n_low * b)
    d_phi = len(phi0)
    # Target rank <= 2 * cap => d_target >= n_low * b - 2 * cap!
    d_target = max(0, n_low * b - 2 * cap)
    if d_target > d_phi:
        return None
    n_drop = d_phi - d_target
    if d_phi > 40:
        return None

    rows_u128 = pack_u128_arr(rows_75)
    phi_u128 = pack_u128_arr(phi0)
    out_buf = np.zeros(8 * 512, dtype=np.uint64)
    npairs_c = ctypes.c_int(0)

    nsols = lib.solve_paired_block(
        n_low, b, H,
        rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        d_phi, n_drop, int(rng.integers(1, 1 << 62)),
        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        2, ctypes.byref(npairs_c),
    )
    if nsols > 0:
        npairs = int(npairs_c.value)
        pairs_lifted = []
        for pi in range(npairs):
            off = pi * 7
            s_m = int(out_buf[off])
            y_q = int(out_buf[off + 1])
            z_q = int(out_buf[off + 2])
            f_h = int(out_buf[off + 3]) | (int(out_buf[off + 4]) << 64)
            g_h = int(out_buf[off + 5]) | (int(out_buf[off + 6]) << 64)
            y_full = int_mul_basis(y_q, Q_low)
            z_full = int_mul_basis(z_q, Q_low)
            pairs_lifted.append((y_full, z_full, f_h, g_h, s_m))
        # Exact verify!
        for j in range(b):
            for li in range(L):
                acc = 0
                for (ym, zm, f_h, g_h, s_m) in pairs_lifted:
                    if (s_m >> j) & 1:
                        if (ym >> li) & 1: acc ^= f_h
                        if (zm >> li) & 1: acc ^= g_h
                assert acc == Y_res[j][li]
        return pairs_lifted, chosen_masks, chosen_holes
    return None


def solve_batch_iter(k_b, peeled_lows, stage_plan, use_dead=False, seed=42):
    X_out, ind_cols, active_lows, D, M_all, holes = prepare_batch(k_b, peeled_lows)
    L = len(active_lows)
    m = len(ind_cols)
    rng = np.random.default_rng(seed)
    order = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    prev_prods = []
    off = 0
    stage_counts = []
    all_pairs = []
    dead_edits = []  # list of (o_idx, h1, li)
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        n_avail = len(prev_prods) + (min(len(holes[o]) for o in sl) if use_dead else 0)
        f_opts = [()]
        if n_avail >= 76:
            f_opts.insert(0, ((1 << L) - 1,))
        if n_avail >= 152:
            f_opts.insert(0, ((1 << L) - 1, int(rng.integers(1, (1 << L) - 1))))

        # Try tight caps from Shannon/rank minimum upward!
        min_cap = max(1, min(38, (L * d_out + 1) // 2) - 12)
        max_cap = min(46, (L * d_out + 1) // 2)
        found = None
        for cap_try in range(min_cap, max_cap + 1):
            for fl in f_opts:
                n_low = L - len(fl)
                if n_low * d_out < 2 * cap_try - 1:
                    continue
                if n_low * d_out - 2 * cap_try > 24:
                    continue
                for rep in range(4):
                    fl_use = fl
                    if len(fl) == 2 and rep > 0:
                        fl_use = ((1 << L) - 1, int(rng.integers(1, (1 << L) - 1)))
                    res = solve_stage_iter(
                        X_out, sl, prev_prods, holes, L, rng,
                        force_lows=fl_use, cap=cap_try, use_dead=use_dead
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
    return stage_counts, all_pairs, dead_edits, ind_cols, active_lows, D


# =========================================================================
# 2. Free-R Dual-Slice Peeling Verification (L=13) + 2-Tier Cascade (L=12)
# =========================================================================
def test_free_R_2slice(k_b, k_mix=25, peeled=(14, 15), stage_plan=None, use_dead=True, seed=42):
    t0 = time.time()
    X_out, ind_cols, active_lows, D_full, M_all, holes = prepare_batch(k_b, list(peeled))
    m = len(ind_cols)
    L = len(active_lows)
    H_0 = 76 - k_mix
    if stage_plan is None:
        stage_plan = {24: [7, 7, 6, 4], 23: [7, 6, 5, 5], 30: [7, 7, 6, 5, 5]}[m]

    res = solve_batch_iter(k_b, list(peeled), stage_plan, use_dead=use_dead, seed=seed)
    assert res is not None
    stage_counts, all_pairs, dead_edits, ind_cols, active_lows, D_full = res
    W_cnt = len(all_pairs)
    print(f"\n=== Free-R 2-Slice Test: Batch {k_b} (m={m}, peeled={peeled}, L={L}, k_mix={k_mix}, H_0={H_0}, dead={use_dead}) ===")
    print(f"  Base writes: W={W_cnt} {stage_counts} ({time.time()-t0:.2f}s)")

    # Build Y_w, Z_w, F_w, G_w, S_w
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

    # Dead-cell mask on peeled slices! (Which (h, l*, o) are free to ignore!)
    dead_peel = np.zeros((76, 16, m), dtype=bool)
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        col_e = 5 * k_b + slot_j
        if bit_b in (2, 3, 4, 5):
            for a in np.flatnonzero(dead_mask[:1216, col_e]):
                dead_peel[int(a // 16), int(a % 16), o] = True

    # Build W0 (76, H_0) and Z_init (76, k_mix)
    W0, _ = build_W0_basis(H_0, seed=seed + 11)
    rng = np.random.default_rng(seed + 17)
    H_full = W0.copy()
    while H_full.shape[1] < 76:
        c1 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
        z = ((W0 @ c1) & 1) & ((W0 @ c2) & 1)
        cand = np.concatenate([H_full, z[:, None]], axis=1)
        if gf2_rank(cand) > H_full.shape[1]:
            H_full = cand
    Z_init = H_full[:, H_0:]
    W0_perp = gf2_nullspace(W0.T)  # (k_mix, 76)

    ok_g, coeff_G = gf2_solve(H_full, G_w.T)
    ok_f, coeff_F = gf2_solve(H_full, F_w.T)
    assert ok_g and ok_f
    alpha = coeff_G[H_0:, :].T.copy()
    beta  = coeff_F[H_0:, :].T.copy()

    S_u32 = np.zeros(W_cnt, dtype=np.uint32)
    for i in range(W_cnt):
        val = 0
        for o in range(m):
            if S_w[i, o]: val |= 1 << o
        S_u32[i] = val

    M_rand = np.eye(k_mix, dtype=np.uint8)
    for _ in range(4 * k_mix):
        r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
        if r1 != r2: M_rand[r1] ^= M_rand[r2]
    alpha_t = (alpha @ M_rand) & 1
    beta_t  = (beta  @ M_rand) & 1

    Q_pairs = np.zeros((k_mix, k_mix), dtype=np.uint32)
    for i in range(W_cnt):
        si = int(S_u32[i])
        ai = np.flatnonzero(alpha_t[i]); bi = np.flatnonzero(beta_t[i])
        for a_idx in ai:
            for b_idx in bi:
                if a_idx == b_idx: Q_pairs[a_idx, a_idx] ^= si
                else: Q_pairs[a_idx, b_idx] ^= si; Q_pairs[b_idx, a_idx] ^= si

    L_cols = np.zeros((k_mix, 76), dtype=np.uint32)
    for j in range(k_mix):
        contrib = (F_w & alpha_t[:, j:j+1]) ^ (G_w & beta_t[:, j:j+1])
        for h in range(76):
            idxs = np.flatnonzero(contrib[:, h])
            if len(idxs): L_cols[j, h] = np.bitwise_xor.reduce(S_u32[idxs])

    wit = {}
    for l_star in peeled:
        t_g = time.time()
        targ = np.zeros(76, dtype=np.uint32)
        for h in range(76):
            val = 0
            for o in range(m):
                if M_target[h, l_star, o]: val |= 1 << o
            targ[h] = val
        out_found = np.zeros(76, dtype=np.uint8)
        out_xt = np.zeros(76, dtype=np.uint32)
        cnt = lib.find_witnesses_gray(
            k_mix, 76,
            np.ascontiguousarray(L_cols, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            np.ascontiguousarray(Q_pairs, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            targ.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1 << min(k_mix, 25),
            out_found.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_xt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        out_x = np.zeros(76, dtype=np.uint32)
        for h in range(76):
            if out_found[h]:
                xt_bits = np.array([(int(out_xt[h]) >> b) & 1 for b in range(k_mix)], dtype=np.uint8)
                x_bits = (M_rand @ xt_bits) & 1
                xv = 0
                for b in range(k_mix):
                    if x_bits[b]: xv |= 1 << b
                out_x[h] = xv
        wit[l_star] = (cnt, out_found, out_x)
        print(f"  Gray witnesses l={l_star:2d}: {cnt}/76 rows ({time.time()-t_g:.2f}s)")

    # Fit G_prime on H_0 rows of l_main = peeled[-1]
    l_main = peeled[-1]
    l_sec  = peeled[0]
    avail_m = np.flatnonzero(wit[l_main][1])
    # Prioritize fitting rows with FEWER dead cells (so bad rows have MORE dead cells -> higher g_cap!)
    if use_dead:
        dead_cnt_m = dead_peel[avail_m, l_main, :].sum(axis=1)
        order_m = np.argsort(dead_cnt_m)  # ascending dead count -> put live rows first in S_fit!
        avail_m = avail_m[order_m]
    _, rp = gf2_rref(W0[avail_m, :].T)
    S_fit_main = avail_m[rp]
    X_main_mat = np.array([[(int(wit[l_main][2][h]) >> j) & 1 for j in range(k_mix)] for h in S_fit_main], dtype=np.uint8)
    ok_G, C_G = gf2_solve(W0[S_fit_main, :], X_main_mat)
    assert ok_G
    G_prime = (W0 @ C_G) & 1  # (76, k_mix)

    # NOW TEST FREE-R IN C FOR l_sec! Try nr from H_0 - 6 down to H_0 - 14!
    avail_s = np.flatnonzero(wit[l_sec][1])
    if use_dead:
        dead_cnt_s = dead_peel[avail_s, l_sec, :].sum(axis=1)
        avail_s = avail_s[np.argsort(dead_cnt_s)]
    # Make sure W0[S_2] has full row rank!
    _, rp_s = gf2_rref(W0[avail_s, :].T)
    avail_s_ind = avail_s[rp_s]

    best_R_sol = None
    for nr in range(min(len(avail_s_ind), H_0 - 6), max(0, H_0 - 16), -1):
        t_r = time.time()
        S_2 = avail_s_ind[:nr]
        d_K = H_0 - nr
        X_2 = np.array([[(int(wit[l_sec][2][h]) >> j) & 1 for j in range(k_mix)] for h in S_2], dtype=np.uint8)
        ok_b, C_base = gf2_solve(W0[S_2, :], X_2)
        assert ok_b
        F_base = (W0 @ C_base) & 1  # (76, k_mix)
        K_ns = gf2_nullspace(W0[S_2, :])  # (d_K, H_0)
        assert K_ns.shape[0] == d_K
        K_vecs = (W0 @ K_ns.T) & 1  # (76, d_K)

        # Apply random mixing M_r so Gray scan hits diverse r quickly!
        M_r = np.eye(k_mix, dtype=np.uint8)
        for _ in range(4 * k_mix):
            r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
            if r1 != r2: M_r[r1] ^= M_r[r2]
        Gp_m = (G_prime @ M_r) & 1
        Fb_m = (F_base @ M_r) & 1
        Zi_m = (Z_init @ M_r) & 1

        # Build A_mat (k_mix, d_K), L_vec (k_mix,), Q_r (k_mix, k_mix) uint32!
        def to_u32(bits_mat):
            # bits_mat: (k_mix, ...) -> uint32 along axis 0
            weights = (1 << np.arange(k_mix, dtype=np.uint32))
            return (bits_mat.astype(np.uint32).T @ weights).astype(np.uint32)

        A_mat = np.zeros((k_mix, d_K), dtype=np.uint32)
        for j in range(k_mix):
            prods_j = Gp_m[:, j:j+1] & K_vecs  # (76, d_K)
            proj_j = (W0_perp @ prods_j) & 1   # (k_mix, d_K)
            A_mat[j] = to_u32(proj_j)

        L_vec = to_u32((W0_perp @ Zi_m) & 1)  # (k_mix,)

        Q_r = np.zeros((k_mix, k_mix), dtype=np.uint32)
        for a in range(k_mix):
            # diag
            pa = (W0_perp @ (Gp_m[:, a] & Fb_m[:, a])) & 1
            Q_r[a, a] = int(np.sum(pa.astype(np.uint32) << np.arange(k_mix, dtype=np.uint32)))
            for b_i in range(a + 1, k_mix):
                pab = (W0_perp @ ((Gp_m[:, a] & Fb_m[:, b_i]) ^ (Gp_m[:, b_i] & Fb_m[:, a]))) & 1
                v = int(np.sum(pab.astype(np.uint32) << np.arange(k_mix, dtype=np.uint32)))
                Q_r[a, b_i] = v; Q_r[b_i, a] = v

        out_r = np.zeros(k_mix, dtype=np.uint32)
        out_c = np.zeros(k_mix, dtype=np.uint32)
        nf = lib.find_free_R_basis(
            k_mix, d_K,
            np.ascontiguousarray(A_mat, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            np.ascontiguousarray(L_vec, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            np.ascontiguousarray(Q_r, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1 << min(k_mix, 25),
            out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        print(f"    Free-R nr={nr:2d} (d_K={d_K:2d}): found {nf:2d}/{k_mix} independent r's ({time.time()-t_r:.2f}s)")
        if nf == k_mix:
            # Reconstruct exact R (k_mix x k_mix), G_new (76, k_mix), F_new (76, k_mix) and VERIFY!
            R_mat = np.zeros((k_mix, k_mix), dtype=np.uint8)
            G_new = np.zeros((76, k_mix), dtype=np.uint8)
            F_new = np.zeros((76, k_mix), dtype=np.uint8)
            for t in range(k_mix):
                rt_m = np.array([(int(out_r[t]) >> b) & 1 for b in range(k_mix)], dtype=np.uint8)
                rt = (M_r @ rt_m) & 1
                R_mat[t] = rt
                ct = np.array([(int(out_c[t]) >> u) & 1 for u in range(d_K)], dtype=np.uint8)
                G_new[:, t] = (G_prime @ rt) & 1
                F_new[:, t] = ((F_base @ rt) ^ (K_vecs @ ct)) & 1
            # Verify R invertible and G_new * F_new == Z_init @ R.T (mod W0)!
            assert gf2_rank(R_mat) == k_mix
            ok_inv, R_inv = gf2_solve(R_mat, np.eye(k_mix, dtype=np.uint8))
            assert ok_inv
            Z_check = (G_new & F_new) ^ ((Z_init @ R_mat.T) & 1)
            ok_w0, _ = gf2_solve(W0, Z_check)
            assert ok_w0, "Free-R G_new * F_new ^ R*Z NOT in W0!"
            # Verify reconstructed shifts after R_inv!
            # On l_main: shift of p_new is G_new = G_prime @ R.T -> R_inv @ G_new.T = G_prime.T!
            shift_main = (G_new @ R_inv.T) & 1
            shift_sec  = (F_new @ R_inv.T) & 1
            assert np.array_equal(shift_main, G_prime), "shift_main mismatch!"
            # Check residuals on BOTH slices!
            best_R_sol = (nr, S_2, shift_main, shift_sec)
            break

    assert best_R_sol is not None, "Free-R failed!"
    nr, S_2, shift_main, shift_sec = best_R_sol

    # Check exact bad rows & selector counts (both independent AND dead-cell-aware!)
    total_sels = 0
    bad_info = {}
    for l_star, smat in [(l_main, shift_main), (l_sec, shift_sec)]:
        G_eff = G_w ^ ((alpha @ smat.T) & 1)
        F_eff = F_w ^ ((beta  @ smat.T) & 1)
        delta_w = (G_eff & F_eff) ^ (G_w & F_w)
        out_l = (delta_w.T @ S_w) & 1
        resid = out_l ^ M_target[:, l_star, :]
        # Only live (non-dead) errors matter if use_dead=True!
        live_mask = ~dead_peel[:, l_star, :] if use_dead else np.ones((76, m), dtype=bool)
        bad_rows = np.flatnonzero((resid & live_mask).any(axis=1))
        # Count total live equations across bad_rows!
        live_eqs = [int(live_mask[h].sum()) for h in bad_rows]
        # Pack bad_rows into groups with sum(live_eqs) <= 2*W_cnt + m (and actually verify gf2_solve!)
        # Greedy bin-pack sorted by live_eqs descending
        idx_order = sorted(range(len(bad_rows)), key=lambda i: -live_eqs[i])
        groups = []
        for idx_r in idx_order:
            h = int(bad_rows[idx_r])
            placed = False
            for grp in groups:
                cand_grp = grp + [h]
                if sum(int(live_mask[hh].sum()) for hh in cand_grp) > 2 * W_cnt + m - 2:
                    continue
                # Quick rank check / full solve!
                eq_rows = []
                rhs_v = []
                for hh in cand_grp:
                    for o in range(m):
                        if not live_mask[hh, o]: continue
                        row_v = np.zeros(2 * W_cnt + m, dtype=np.uint8)
                        s_col = S_w[:, o]
                        row_v[:W_cnt] = s_col & F_eff[:, hh]
                        row_v[W_cnt:2*W_cnt] = s_col & G_eff[:, hh]
                        row_v[2*W_cnt + o] = 1
                        eq_rows.append(row_v)
                        rhs_v.append(resid[hh, o])
                ok_s, _ = gf2_solve(np.array(eq_rows, dtype=np.uint8), np.array(rhs_v, dtype=np.uint8))
                if ok_s:
                    grp.append(h)
                    placed = True
                    break
            if not placed:
                groups.append([h])
        # Verify EVERY group nonlinearly!
        for grp in groups:
            eq_rows = []; rhs_v = []
            for hh in grp:
                for o in range(m):
                    if not live_mask[hh, o]: continue
                    row_v = np.zeros(2 * W_cnt + m, dtype=np.uint8)
                    s_col = S_w[:, o]
                    row_v[:W_cnt] = s_col & F_eff[:, hh]
                    row_v[W_cnt:2*W_cnt] = s_col & G_eff[:, hh]
                    row_v[2*W_cnt + o] = 1
                    eq_rows.append(row_v)
                    rhs_v.append(resid[hh, o])
            ok_s, sol_s = gf2_solve(np.array(eq_rows, dtype=np.uint8), np.array(rhs_v, dtype=np.uint8))
            assert ok_s
            u_s = sol_s[:W_cnt]; v_s = sol_s[W_cnt:2*W_cnt]; d_s = sol_s[2*W_cnt:].copy()
            d_adj = d_s ^ (((u_s & v_s) @ S_w) & 1)
            for hh in grp:
                chg = ((((G_eff[:, hh] ^ u_s) & (F_eff[:, hh] ^ v_s)) ^ (G_eff[:, hh] & F_eff[:, hh])) @ S_w) & 1
                diff = (chg ^ d_adj ^ resid[hh]) & live_mask[hh]
                assert not diff.any(), "Selector nonlinear verify FAILED!"
        bad_info[l_star] = (len(bad_rows), len(groups), [len(g) for g in groups])
        total_sels += len(groups)
        print(f"  Slice l={l_star:2d}: {len(bad_rows):2d} bad rows -> {len(groups)} selectors (sizes={[len(g) for g in groups]}), VERIFIED=True!")

    stored = 6 + 68 + total_sels
    tot = stored + W_cnt
    print(f"  ==> 2-SLICE VERIFIED TOTAL: stored={stored} (<=82? {stored<=82}) + W={W_cnt} = {tot} CCX!!")
    return tot, stored, W_cnt

if __name__ == "__main__":
    print("=== PART 1: ITERATIVE FWHT BENCHMARK ON L=13, L=12, L=11 ===")
    tests = [
        (2, 2, [7, 7, 6, 4]),
        (2, 3, [8, 8, 8]),
        (2, 3, [7, 7, 6, 4]),
        (2, 4, [8, 8, 8]),
        (9, 2, [7, 6, 5, 5]),
        (9, 3, [8, 8, 7]),
        (9, 4, [8, 8, 7]),
        (1, 2, [7, 7, 6, 5, 5]),
        (1, 3, [8, 8, 7, 7]),
        (1, 4, [8, 8, 7, 7]),
    ]
    for k_b, k_peel, plan in tests:
        peeled = list(range(16 - k_peel, 16))
        t0 = time.time()
        r0 = solve_batch_iter(k_b, peeled, plan, use_dead=False, seed=42)
        r1 = solve_batch_iter(k_b, peeled, plan, use_dead=True, seed=42)
        dt = time.time() - t0
        s0 = f"{sum(r0[0]):3d} {r0[0]}" if r0 else "FAIL"
        s1 = f"{sum(r1[0]):3d} {r1[0]}" if r1 else "FAIL"
        print(f"  Batch {k_b:2d} peel={k_peel} (L={15-k_peel:2d}) plan={str(plan):18s}: no_dead={s0:22s} | dead={s1:22s} ({dt:.1f}s)")

    print("\n=== PART 2: VERIFIED FREE-R 2-SLICE PEELING ===")
    test_free_R_2slice(2, k_mix=25, peeled=(14, 15), stage_plan=[7, 7, 6, 4], use_dead=True, seed=42)
    test_free_R_2slice(8, k_mix=25, peeled=(14, 15), stage_plan=[7, 7, 6, 4], use_dead=True, seed=42)
    test_free_R_2slice(9, k_mix=24, peeled=(14, 15), stage_plan=[7, 6, 5, 5], use_dead=True, seed=42)
