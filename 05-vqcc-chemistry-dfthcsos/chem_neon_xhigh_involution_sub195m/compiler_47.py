# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apache-2.0 4+7 L=13 Free-F' + Free-R + Exact-H_c Involution Compiler
for Follower Batches (k in {2, 3, 4, 6, 8, 9, 10, 12, 13, 14})!

Key innovations:
  1. 0-CCX in-place b5^b6 exposure via entry/exit CX(word_j[6], word_j[5]) -> 6 low CCX!
  2. Exact h=76 hyperplane H_c (61-62 linear equations in F_2^76, 0 extra CCX!) enforced on:
       - W_0 (52-dim pure-high basis with bit-0 & dep-bit-1 steered INSIDE W_0 -> 0 p' pollution!),
       - Z_init (24-dim mixed-high basis),
       - Free-R dual-slice peeling (25-bit Gray solve: 24 W0_perp + 1 H_c exactness!),
       - Staged FWHT paired-plane solver (solve_paired_block_full with exact check_need!).
  3. Dual-slice Free-F' + Free-R peeling (L=15 -> L=13) in 4-5 selectors (stored <= 79 <= 82, nq <= 125 <= 128)!
  4. Sequential dead-cell mutation propagation into aw_mod (toggling bit 5|6 together to keep b5^b6 exact!).
  5. Verified bit-for-bit symbolically (FWD + REV + Zero-Phase + Clean Scratch) on all 1,219 addresses!
"""
import ctypes
import time
import numpy as np

from kmb_io import CircuitBuilder, encode_kmb, verify_kmb_symbolic
from test_full_2slice_involution import gf2_rref, gf2_rank, gf2_solve, gf2_nullspace
from test_end_to_end_peel import (
    compute_dead_mask, int_span, int_solve, int_kernel, int_perp, int_mul_basis, odd_par, pack_u128_arr,
)

DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL_PATH)

lib.solve_paired_block_full.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.solve_paired_block_full.restype = ctypes.c_int

lib.find_witnesses_gray.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_witnesses_gray.restype = ctypes.c_int

lib.find_witnesses_gray_masked.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_witnesses_gray_masked.restype = ctypes.c_int

lib.find_free_R_basis.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_free_R_basis.restype = ctypes.c_int


def phys_word_q(col):
    """Map logical column c in 0..34 to physical qubit.
    Logical bit 5 writes to physical word_j[6]; exit CX(word_j[6], word_j[5]) updates word_j[5] identically!"""
    j, b = col // 7, col % 7
    if b == 5:
        return 11 + 7 * j + 6
    assert b != 6, "Should never directly target logical bit 6!"
    return 11 + 7 * j + b


def prepare_47_batch(aw_cur, k_b, peeled_lows, dm_allowed):
    """Extract batch k_b delta, ind_cols, dep_bit1, bit0_cols, exact H_c hyperplane c_76, and holes!"""
    Bc = np.stack([(aw_cur[:, 5 * k_b + j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    Bp = np.stack([(aw_cur[:, 5 * (k_b - 1) + j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    D = Bc ^ Bp  # (1219, 35)
    G = D[:1216].reshape(76, 16, 35)
    M_all = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (75, 15, 35)

    # Independent columns (guaranteed to pick bits 1..5, never bit 0 or bit 6)
    piv = {}
    ind_cols = []
    for c in range(35):
        v = 0
        for idx in np.flatnonzero(M_all[:, :, c].ravel()):
            v |= 1 << int(idx)
        vc = v
        while vc:
            b = (vc & -vc).bit_length() - 1
            if b in piv: vc ^= piv[b]
            else:
                piv[b] = vc; ind_cols.append(c); break
    m = len(ind_cols)

    # Dependent bit-1 columns and bit-0 columns
    P = np.zeros((77, 35), dtype=np.uint8)
    for h in range(77): P[h] = D[16 * h] ^ D[0]
    M76 = np.zeros((2, 35), dtype=np.uint8)
    for li, l in enumerate((1, 2)):
        M76[li] = D[16 * 76 + l] ^ D[16 * 76] ^ D[l] ^ D[0]

    M_ind_flat = M_all[:, :, ind_cols].reshape(75 * 15, m)
    bit0_cols = [7 * j for j in range(5)]
    for c in bit0_cols:
        assert not np.any(M_all[:, :, c]) and M76[0, c] == 0 and M76[1, c] == 0

    dep_bit1 = []
    for j in range(5):
        c = 7 * j + 1
        if c not in ind_cols:
            ok, coeff = gf2_solve(M_ind_flat, M_all[:, :, c].ravel())
            assert ok
            for li in (0, 1):
                assert M76[li, c] == (int(np.dot(coeff, M76[li, ind_cols])) & 1)
            # Verify dep_bit1 only uses bit-1 columns (never dead-edited!)
            for o in np.flatnonzero(coeff):
                assert ind_cols[o] % 7 == 1
            dep_bit1.append((c, coeff))

    # Solve exact h=76 hyperplane c_76 in F_2^76 (61..62 linear equations)!
    h_idx = np.arange(76, dtype=np.int64)
    B0 = np.stack([np.ones(76, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)], axis=1)
    b0_76 = np.array([1] + [(76 >> b) & 1 for b in range(7)], dtype=np.uint8)

    eqs = []; rhs = []
    for i in range(8): eqs.append(B0[:, i]); rhs.append(b0_76[i])
    for o, col in enumerate(ind_cols):
        for li, l in enumerate((1, 2)):
            row = np.zeros(76, dtype=np.uint8)
            row[1:] = M_all[:, l - 1, col]
            eqs.append(row); rhs.append(M76[li, col])
    for c_col in bit0_cols:
        eqs.append(P[:76, c_col]); rhs.append(P[76, c_col])
    for (c_dep, coeff) in dep_bit1:
        v = P[:76, c_dep].copy(); r_v = int(P[76, c_dep])
        for o in np.flatnonzero(coeff):
            v ^= P[:76, ind_cols[o]]; r_v ^= int(P[76, ind_cols[o]])
        eqs.append(v); rhs.append(r_v)

    ok_c, c_76 = gf2_solve(np.stack(eqs, axis=0), np.array(rhs, dtype=np.uint8))
    assert ok_c, f"Batch {k_b}: H_c hyperplane unsolvable!"

    active_lows = [l for l in range(1, 16) if l not in peeled_lows]
    X_out = []
    for o in range(m):
        col = ind_cols[o]
        sl_ints = []
        for l_code in active_lows:
            v = 0
            for h1 in np.flatnonzero(M_all[:, l_code - 1, col]):
                v |= 1 << int(h1)
            sl_ints.append(v)
        X_out.append(sl_ints)

    # Legal active-slice dead-cell holes: bits (2,3,4,5), h >= 1, l in active_lows,
    # EXCLUDING (l in {1, 2} and c_76[h] == 1) so H_c stays 100% EXACT!
    holes = []
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        if bit_b in (2, 3, 4, 5):
            h_list = []
            for a in np.flatnonzero(dm_allowed[:1216, slot_j]):
                h_i = int(a // 16); l_i = int(a % 16)
                if h_i >= 1 and l_i in active_lows:
                    if l_i in (1, 2) and c_76[h_i] == 1:
                        continue
                    h_list.append((h_i - 1, active_lows.index(l_i)))
            holes.append(h_list)
        else:
            holes.append([])

    # Initial h=76 pure-high defect need_init[o] for ind_cols!
    need_init = np.zeros(m, dtype=np.uint8)
    for o, col in enumerate(ind_cols):
        need_init[o] = int(P[76, col]) ^ (int(np.dot(c_76, P[:76, col])) & 1)

    return {
        "D": D, "M_all": M_all, "P": P, "ind_cols": ind_cols, "bit0_cols": bit0_cols,
        "dep_bit1": dep_bit1, "c_76": c_76, "active_lows": active_lows, "X_out": X_out,
        "holes": holes, "need_init": need_init,
    }


def _def_c_int(fh75, gh75, c_75_int):
    """Compute (f76 & g76) ^ (c . (f & g)) for 75-bit ints (h=1..75)."""
    f76 = odd_par(fh75 & c_75_int)
    g76 = odd_par(gh75 & c_75_int)
    cfg = odd_par((fh75 & gh75) & c_75_int)
    return (f76 & g76) ^ cfg


def contract_stage_once(X_out, sl_indices, prev_prods, holes, L, rng, force_lows=(), extra_lows=(), nfirst=0, use_dead=True):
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
                if odd_par(zv & x): res |= 1 << zi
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
            C_piv = int_span(current_v)
            for _ in range(max_probes):
                hit = None
                for _it in range(6):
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
                        if rng.integers(0, 2): sol_mask ^= ker[ki]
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
                if (Y_res[j][li] >> h1) & 1: lv |= 1 << li
            coord = int_solve(T_low, lv) if force_lows else lv
            assert coord is not None
            rv |= coord << (n_low * j)
        rows_75.append(rv)

    r_paid = len(int_span(rows_75))
    phi0 = int_perp(rows_75, n_low * b)
    return Y_res, chosen_masks, chosen_holes, Q_low, n_low, rows_75, r_paid, phi0


def solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, use_dead, align_v, c_75_int, need_init, max_cap_hint=52):
    b = len(sl)
    c_lo = c_75_int & ((1 << 64) - 1)
    c_hi = (c_75_int >> 64) & ((1 << 64) - 1)
    prev_defs = [_def_c_int(fh, gh, c_75_int) for (_, _, fh, gh) in prev_prods]
    n_prev = len(prev_prods)

    best_res = None
    best_np = max_cap_hint + 1

    for fl in f_opts:
        n_low = L - len(fl)
        ex_list = ex_fn(fl)
        for ex, nf in ex_list:
            for rep in range(2):
                c_out = contract_stage_once(X_out, sl, prev_prods, holes, L, rng, force_lows=fl, extra_lows=ex, nfirst=nf, use_dead=use_dead)
                if c_out is None:
                    continue
                Y_res, chosen_masks, chosen_holes, Q_low, n_low, rows_75, r_paid, phi0 = c_out
                d_phi = len(phi0)
                if d_phi > 40:
                    continue
                min_np_here = (r_paid + 1) // 2
                d_cap_lb = min(d_phi, n_low + (b // 2) + 2)
                min_np_fiber = (n_low * b - d_cap_lb + 1) // 2
                start_cap = max(min_np_here, min_np_fiber)
                if start_cap >= best_np:
                    continue

                # Compute exact b-bit need_mask for this stage accounting for reused prev_prods!
                need_mask = 0
                for j_local, o_idx in enumerate(sl):
                    nd = int(need_init[o_idx])
                    mm = chosen_masks[j_local]
                    while mm:
                        lb = mm & -mm
                        pi = lb.bit_length() - 1
                        mm ^= lb
                        if pi < n_prev:
                            nd ^= prev_defs[pi]
                    if nd:
                        need_mask |= 1 << j_local

                align_q = 0
                if align_v:
                    for qi, qv in enumerate(Q_low):
                        if odd_par(qv & align_v):
                            align_q |= 1 << qi

                rows_u128 = pack_u128_arr(rows_75)
                phi_u128 = pack_u128_arr(phi0)
                out_buf = np.zeros(4 * 512, dtype=np.uint64)
                npairs_c = ctypes.c_int(0)

                for cap_try in range(start_cap, best_np):
                    d_target = max(0, n_low * b - 2 * cap_try)
                    if d_target > d_phi:
                        continue
                    n_drop = d_phi - d_target
                    nsols = lib.solve_paired_block_full(
                        n_low, b, 75,
                        rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        d_phi, n_drop, int(rng.integers(1, 1 << 62)), align_q,
                        1, ctypes.c_uint64(c_lo), ctypes.c_uint64(c_hi), ctypes.c_uint32(need_mask),
                        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        1, ctypes.byref(npairs_c),
                    )
                    if nsols > 0:
                        npairs = int(npairs_c.value)
                        pairs_lifted = []
                        for pi in range(npairs):
                            off = pi * 7
                            s_m = int(out_buf[off]); y_q = int(out_buf[off + 1]); z_q = int(out_buf[off + 2])
                            f_h = int(out_buf[off + 3]) | (int(out_buf[off + 4]) << 64)
                            g_h = int(out_buf[off + 5]) | (int(out_buf[off + 6]) << 64)
                            pairs_lifted.append((int_mul_basis(y_q, Q_low), int_mul_basis(z_q, Q_low), f_h, g_h, s_m))
                        best_np = npairs
                        best_res = (pairs_lifted, chosen_masks, chosen_holes)
                        break
    return best_res


def solve_staged_47(prep, stage_plan, seed=42, mode="asc"):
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
    # Exact distinct-high-row counts (dh[o] for 1 forced low, dh2[o] for 2 forced lows!)
    dh = []
    dh2 = []
    for o in range(m):
        rc = {}
        for (h1, _li) in holes[o]:
            rc[h1] = rc.get(h1, 0) + 1
        dh.append(len(rc))
        dh2.append(sum(min(2, c) for c in rc.values()))

    if mode == "s1_top":
        asc = sorted(range(m), key=lambda o: (dh[o], len(holes[o]), rng.random()))
        if len(stage_plan) == 3:
            b0, b1, b2 = stage_plan
            stages = [asc[:b0], asc[m - b1:], asc[b0 : m - b1]]
        else:
            b0, b1, b2, b3 = stage_plan
            rest = asc[b0 : m - b1]
            stages = [asc[:b0], asc[m - b1:], rest[:b2], rest[b2:]]
    else:
        asc = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
        if mode == "s2_high" and len(stage_plan) == 4:
            b0, b1, b2, b3 = stage_plan
            s0 = asc[:b0]; rest = asc[b0:]; s2 = rest[:b2]; hp = rest[b2:]
            stages = [s0, hp[:b1], s2, hp[b1:]]
        elif mode == "s2_highest" and len(stage_plan) == 4:
            b0, b1, b2, b3 = stage_plan
            s0 = asc[:b0]; rest = asc[b0:]; s2 = rest[:b2]; hp = rest[b2:]
            stages = [s0, hp[b3:], s2, hp[:b3]]
        elif mode == "s2_min4" and len(stage_plan) == 4:
            b0, b1, b2, b3 = stage_plan
            s0 = asc[:b0]; rest = asc[b0:]
            s2 = rest[:b2]; hp = rest[b2:]
            stages = [s0, hp[b3:], s2, hp[:b3]]
            for _ in range(b2):
                if min(len(holes[o]) for o in s2) >= 5:
                    break
                i_low = int(np.argmin([len(holes[o]) for o in s2]))
                i_hi = int(np.argmax([len(holes[o]) for o in stages[3]]))
                if len(holes[stages[3][i_hi]]) > len(holes[s2[i_low]]) + 5:
                    s2[i_low], stages[3][i_hi] = stages[3][i_hi], s2[i_low]
        else:
            stages = []
            off = 0
            for d_out in stage_plan:
                stages.append(asc[off:off + d_out]); off += d_out

    all1 = (1 << L) - 1
    prev_prods = []
    stage_counts = []
    all_pairs = []
    dead_edits = []  # (o_idx, h1, li)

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
                    if n_prev + min_h_nf >= 75 * (len(fl) + 1) + 2:
                        v_ex = (all1 if len(fl) == 0 else (all1 ^ (1 << ((st_i + nf) % L))))
                        if v_ex not in fl:
                            out.insert(0, ((v_ex,), nf))
                        break
            return out

        align_v = all1 if st_i <= 1 else 0
        res = solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, True, align_v, c_75_int, need_init, max_cap_hint=54)
        if res is None:
            return None
        pairs_lifted, chosen_masks, chosen_holes = res
        stage_counts.append(len(pairs_lifted))
        n_prev_cur = len(prev_prods)
        for j_local, (o_idx, cmask, Hj) in enumerate(zip(sl, chosen_masks, chosen_holes)):
            mm = cmask
            while mm:
                lb = mm & -mm
                pi = lb.bit_length() - 1
                mm ^= lb
                if pi < n_prev_cur:
                    ym0, zm0, fh0, gh0, sfull0 = all_pairs[pi]
                    all_pairs[pi] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
                else:
                    h1, li = Hj[pi - n_prev_cur]
                    dead_edits.append((o_idx, h1, li))
        for (ym, zm, fh, gh, s_m) in pairs_lifted:
            s_full = 0
            for j_local, o_idx in enumerate(sl):
                if (s_m >> j_local) & 1: s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))

    # Verify exact h=76 defect cancellation across all m outputs!
    for o in range(m):
        nd = int(need_init[o])
        for (_, _, fh, gh, s_full) in all_pairs:
            if (s_full >> o) & 1:
                nd ^= _def_c_int(fh, gh, c_75_int)
        assert nd == 0, f"Output {o} h=76 defect did not cancel!"

    return stage_counts, all_pairs, dead_edits


def build_W0_Hc_with_targets(c_76, H_0, must_contain_vecs, seed=42):
    """Build H_0-dim basis W_0 (76, H_0) ALL inside H_c (starting from B_0), steering
    every vector in `must_contain_vecs` (bit-0 and dep-bit-1 pure-highs!) INSIDE W_0!
    Returns (W0_76, recipes) where each recipe is (U_idx_list, cu, V_idx_list, cv) over W0 indices 1..d-1.
    """
    rng = np.random.default_rng(seed)
    h_idx = np.arange(76, dtype=np.int64)
    B0 = [np.ones(76, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    vecs = [v.copy() for v in B0]
    recipes = []  # length H_0 - 8

    def in_Hc(u, v):
        u76 = int(np.dot(c_76, u)) & 1
        v76 = int(np.dot(c_76, v)) & 1
        cuv = int(np.dot(c_76, u & v)) & 1
        return ((u76 & v76) ^ cuv) == 0

    # Check how many targets are linearly independent beyond B0
    targets_todo = []
    for tv in must_contain_vecs:
        # Verify tv is in H_c? (Already ensured by H_c equations!)
        targets_todo.append(tv.copy())

    # Grow random products in H_c until dim = H_0 - len(targets_todo) (and >= 42 so 1-CCX steering is surjective!)
    n_pre = max(42, H_0 - len(targets_todo))
    while len(vecs) < n_pre:
        B = np.stack(vecs, axis=1)
        d = B.shape[1]
        c1 = rng.integers(0, 2, size=d, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=d, dtype=np.uint8)
        u = (B @ c1) & 1; v = (B @ c2) & 1
        if not in_Hc(u, v):
            continue
        p = u & v
        if gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d:
            vecs.append(p)
            recipes.append((
                [i for i in range(1, d) if c1[i]], int(c1[0]),
                [i for i in range(1, d) if c2[i]], int(c2[0]),
            ))

    # Steer each target vector into span(vecs) using 1 product in H_c!
    for tv in targets_todo:
        B = np.stack(vecs, axis=1)
        d = B.shape[1]
        ok_in, _ = gf2_solve(B, tv)
        if ok_in:
            continue
        assert d < H_0, "Ran out of W_0 slots for steered targets!"
        B_perp = gf2_nullspace(B.T)  # (76 - d, 76)
        rhs_p = (B_perp @ tv) & 1
        found = False
        for _ in range(120):
            c1 = rng.integers(0, 2, size=d, dtype=np.uint8)
            u = (B @ c1) & 1
            u76 = int(np.dot(c_76, u)) & 1
            # Equations on c2: (1) B_perp @ (u & B) c2 = rhs_p, (2) in_Hc(u, B c2) -> 1 linear eq!
            M_u = (B_perp @ (u[:, None] & B)) & 1  # (76-d, d)
            hc_row = np.zeros(d, dtype=np.uint8)
            for j in range(d):
                bj = B[:, j]
                bj76 = int(np.dot(c_76, bj)) & 1
                hc_row[j] = (u76 & bj76) ^ (int(np.dot(c_76, u & bj)) & 1)
            M_aug = np.vstack([M_u, hc_row[None, :]])
            rhs_aug = np.concatenate([rhs_p, np.array([0], dtype=np.uint8)])
            ok_s, c2 = gf2_solve(M_aug, rhs_aug)
            if ok_s:
                v = (B @ c2) & 1
                assert in_Hc(u, v)
                p = u & v
                assert gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d
                vecs.append(p)
                recipes.append((
                    [i for i in range(1, d) if c1[i]], int(c1[0]),
                    [i for i in range(1, d) if c2[i]], int(c2[0]),
                ))
                found = True
                break
        assert found, "Failed to steer target into W_0 in H_c!"

    # Pad remaining W_0 slots up to H_0
    while len(vecs) < H_0:
        B = np.stack(vecs, axis=1)
        d = B.shape[1]
        c1 = rng.integers(0, 2, size=d, dtype=np.uint8)
        c2 = rng.integers(0, 2, size=d, dtype=np.uint8)
        u = (B @ c1) & 1; v = (B @ c2) & 1
        if not in_Hc(u, v): continue
        p = u & v
        if gf2_rank(np.concatenate([B, p[:, None]], axis=1)) > d:
            vecs.append(p)
            recipes.append((
                [i for i in range(1, d) if c1[i]], int(c1[0]),
                [i for i in range(1, d) if c2[i]], int(c2[0]),
            ))

    W0 = np.stack(vecs, axis=1)
    assert W0.shape == (76, H_0) and gf2_rank(W0) == H_0
    return W0, recipes


def solve_selectors_for_slice(G_w, F_w, S_w, shift_mat, M_target_sl, pure_h_cZ, dead_sl, max_groups=3):
    """Partition bad rows on a single peeled slice l* into <= max_groups disjoint groups and solve
    exact (u_k, v_k, d_adj_k) for every group!
    Returns None if > max_groups needed, else list of (rows_list, u_vec, v_vec, d_adj_vec).
    """
    W_cnt = G_w.shape[0]
    m = S_w.shape[1]
    # Note: pure_h_cZ is (m, k_mix); on l*, CX(p', word_q[o]) ALSO adds (shift_mat @ pure_h_cZ[o])!
    # Wait: let's compute exact output on l* BEFORE selectors:
    # A_i(h) = G_i(h) ^ (alpha[i] @ shift_mat[h]), B_i(h) = F_i(h) ^ (beta[i] @ shift_mat[h])
    # Passed in as (A_eff, B_eff, out_before_sel) directly for clarity!
    raise NotImplementedError


def solve_group_system(A_eff, B_eff, S_w, resid, live_mask, group_rows):
    """Solve (B_i(h) u_i ^ A_i(h) v_i ^ d_o) == resid[h, o] for all live (h in group_rows, o in 0..m-1)!"""
    W_cnt = A_eff.shape[0]
    m = S_w.shape[1]
    n_vars = 2 * W_cnt + m
    eq_rows = []
    eq_rhs = []
    for h in group_rows:
        for o in range(m):
            if not live_mask[h, o]:
                continue
            row = np.zeros(n_vars, dtype=np.uint8)
            for i in np.flatnonzero(S_w[:, o]):
                row[i] = B_eff[i, h]
                row[W_cnt + i] = A_eff[i, h]
            row[2 * W_cnt + o] = 1
            eq_rows.append(row)
            eq_rhs.append(resid[h, o])
    if not eq_rows:
        return np.zeros(W_cnt, dtype=np.uint8), np.zeros(W_cnt, dtype=np.uint8), np.zeros(m, dtype=np.uint8)
    A_sys = np.stack(eq_rows, axis=0)
    rhs_sys = np.array(eq_rhs, dtype=np.uint8)
    ok, sol = gf2_solve(A_sys, rhs_sys)
    if not ok:
        return None
    u_v = sol[:W_cnt].copy()
    v_v = sol[W_cnt : 2 * W_cnt].copy()
    d_v = sol[2 * W_cnt :].copy()
    # Absorb u_i & v_i into d_adj!
    uv = u_v & v_v
    d_adj = d_v.copy()
    for o in range(m):
        d_adj[o] ^= int(np.dot(S_w[:, o], uv)) & 1
    return u_v, v_v, d_adj


def partition_and_solve_slice(A_eff, B_eff, S_w, resid, live_mask, max_sels=4, rng=None):
    """Partition bad rows into minimal number of groups <= max_sels, using balanced + randomized
    bin-packing (which unlocks n_g = 2 whenever live equations barely fit 2*(2W+m)!)."""
    bad_rows = [int(h) for h in range(76) if np.any(resid[h] & live_mask[h])]
    if not bad_rows:
        return []
    W_cnt = A_eff.shape[0]; m = S_w.shape[1]
    cap_per_bin = 2 * W_cnt + m
    tot_live = sum(int(live_mask[h].sum()) for h in bad_rows)
    bad_rows_sorted = sorted(bad_rows, key=lambda h: -int(live_mask[h].sum()))
    if rng is None:
        rng = np.random.default_rng(12345)

    for n_g in range(1, max_sels + 1):
        if tot_live > n_g * cap_per_bin + 12:
            continue
        # Try greedy balanced first, plus up to 8 randomized balanced splits if n_g <= 3!
        n_tries = 24 if (n_g == 2 and tot_live <= 2 * cap_per_bin) else (6 if n_g == 3 else 1)
        for tr in range(n_tries):
            order = list(bad_rows_sorted)
            if tr > 0:
                rng.shuffle(order)
            bins = [[] for _ in range(n_g)]
            loads = [0] * n_g
            for h in order:
                bi = int(np.argmin(loads))
                bins[bi].append(h)
                loads[bi] += int(live_mask[h].sum())
            if max(loads) > cap_per_bin:
                continue
            sols = []
            ok_all = True
            for b_rows in bins:
                res = solve_group_system(A_eff, B_eff, S_w, resid, live_mask, b_rows)
                if res is None:
                    ok_all = False
                    break
                sols.append((b_rows, res[0], res[1], res[2]))
            if ok_all:
                return sols
    return None


def compile_47_batch(aw_mod, k_b, dead_mask_orig, allow_prev_dead=False, n_seeds=2, seed_base=42, scalar_hint=None):
    """Compile follower batch k_b using L=13 Free-F' + Free-R + Exact H_c, update aw_mod with exact
    dead-cell mutations, emit verified KMB v2 bytes, and verify FWD+REV+0-Phase on all 1,219 addresses!
    """
    t0 = time.time()
    dm_cur = dead_mask_orig[:, 5 * k_b : 5 * k_b + 5].copy()
    dm_prev = dead_mask_orig[:, 5 * (k_b - 1) : 5 * k_b].copy() if allow_prev_dead else np.zeros_like(dm_cur)
    dm_allowed = dm_cur | dm_prev

    # Step 1: Search best staged L=13 decomposition (or run single deterministic scalar_hint!)
    best_stage = None
    if scalar_hint is not None:
        peel2 = tuple(scalar_hint["peel"])
        pl = list(scalar_hint["plan"])
        mode = scalar_hint["mode"]
        sd = int(scalar_hint["seed"])
        prep = prepare_47_batch(aw_mod, k_b, list(peel2), dm_allowed)
        r = solve_staged_47(prep, pl, seed=sd, mode=mode)
        assert r is not None, f"Scalar hint failed on B{k_b}!"
        best_stage = (sum(r[0]), peel2, prep, pl, mode, sd, r)
    else:
        dm_grid = dm_allowed[:1216].reshape(76, 16, 5)
        ranked = sorted([(l, int(dm_grid[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
        # Test BOTH least-dead peels (leaves maximum holes in L=13 active writes!) AND most-dead peel!
        peel_cands = [(ranked[-1][0], ranked[-2][0]), (ranked[-1][0], ranked[-3][0]), (ranked[0][0], ranked[1][0])]
        # Deduplicate while preserving order
        peel_cands = list(dict.fromkeys(peel_cands))
        for peel2 in peel_cands:
            prep = prepare_47_batch(aw_mod, k_b, list(peel2), dm_allowed)
            m = len(prep["ind_cols"])
            plans_4 = {
                24: [[7, 6, 6, 5], [7, 6, 7, 4], [7, 7, 6, 4], [7, 8, 6, 3], [7, 8, 5, 4]],
                23: [[7, 6, 6, 4], [7, 6, 5, 5], [7, 6, 7, 3], [7, 7, 6, 3]],
            }[m]
            plans_s1 = {
                24: [[7, 8, 6, 3], [7, 8, 5, 4], [7, 8, 8, 1]],
                23: [[7, 8, 8], [7, 8, 6, 2], [7, 8, 5, 3]],
            }[m]
            for s_off in range(n_seeds):
                sd = seed_base + 131 * s_off + 7 * k_b
                for mode in ("s2_min4", "s2_high"):
                    for pl in plans_4:
                        r = solve_staged_47(prep, pl, seed=sd, mode=mode)
                        if r is None:
                            continue
                        w_cnt = sum(r[0])
                        if best_stage is None or w_cnt < best_stage[0]:
                            best_stage = (w_cnt, peel2, prep, pl, mode, sd, r)
                for pl in plans_s1:
                    r = solve_staged_47(prep, pl, seed=sd, mode="s1_top")
                    if r is None:
                        continue
                    w_cnt = sum(r[0])
                    if best_stage is None or w_cnt < best_stage[0]:
                        best_stage = (w_cnt, peel2, prep, pl, "s1_top", sd, r)
    assert best_stage is not None, f"Staged L=13 solver failed on B{k_b}!"
    W_cnt, peeled, prep, best_pl, best_mode, best_seed, (st_cnts, all_pairs, dead_edits) = best_stage

    # Unpack prep
    D_orig = prep["D"].copy()
    ind_cols = prep["ind_cols"]
    bit0_cols = prep["bit0_cols"]
    dep_bit1 = prep["dep_bit1"]
    c_76 = prep["c_76"]
    active_lows = prep["active_lows"]
    m = len(ind_cols)

    # Apply active-slice dead_edits to a temporary copy `aw_work` right away!
    aw_work = aw_mod.copy()
    def apply_dead_toggle(addr, slot_j, bit_b):
        tmask = ((1 << 5) | (1 << 6)) if bit_b == 5 else (1 << bit_b)
        if dm_cur[addr, slot_j]:
            aw_work[addr, 5 * k_b + slot_j] ^= tmask
        else:
            assert dm_prev[addr, slot_j], f"Illegal edit at addr={addr} slot={slot_j}!"
            aw_work[addr, 5 * (k_b - 1) + slot_j] ^= tmask

    for (o_idx, h1, li) in dead_edits:
        col = ind_cols[o_idx]
        addr = 16 * (h1 + 1) + active_lows[li]
        apply_dead_toggle(addr, col // 7, col % 7)

    # Recompute D_work and P_work after active-slice dead edits (note P_work is UNCHANGED since l >= 1!)
    Bc_w = np.stack([(aw_work[:, 5 * k_b + j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    Bp_w = np.stack([(aw_work[:, 5 * (k_b - 1) + j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    D_work = Bc_w ^ Bp_w
    P_work = np.zeros((77, 35), dtype=np.uint8)
    for h in range(77): P_work[h] = D_work[16 * h] ^ D_work[0]

    # Build Y_w, Z_w (W, 16), F_w, G_w (W, 76), S_w (W, m)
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

    # Pure-high target on rows 0..75 for ind_cols AFTER write pure-high terms F_i & G_i!
    pure_h_ind = np.zeros((76, m), dtype=np.uint8)
    for o, col in enumerate(ind_cols):
        pure_h_ind[:, o] = P_work[:76, col].copy()
        for i in np.flatnonzero(S_w[:, o]):
            pure_h_ind[:, o] ^= (F_w[i] & G_w[i])

    # Must-contain pure-high vectors for W_0: all 5 bit-0 pure-highs + dep-bit-1 pure-high diffs!
    must_W0 = [P_work[:76, c_col].copy() for c_col in bit0_cols]
    for (c_dep, coeff) in dep_bit1:
        v = P_work[:76, c_dep].copy()
        for o in np.flatnonzero(coeff):
            v ^= P_work[:76, ind_cols[o]]
        must_W0.append(v)

    # Step 2-4: Try k_mix = m (H_0 = 52 on m=24, H_0 = 53 on m=23) using masked dead-cell witnesses + 0-CCX c_off!
    # Unlocks 5 selectors (79 stored, nq=125) on ALL 10 followers (including B4 and B8!) and 4 selectors when feasible.
    kmix_candidates = [24, 25] if m == 24 else [23, 24]
    rng = np.random.default_rng(seed_base + 709 * k_b)
    T_grid = D_work[:1216, ind_cols].reshape(76, 16, m)
    M_target = T_grid ^ T_grid[:, :1, :] ^ T_grid[:1, :, :] ^ T_grid[:1, :1, :]
    dead_peel = np.zeros((76, 16, m), dtype=bool)
    for o, col in enumerate(ind_cols):
        slot_j, bit_b = col // 7, col % 7
        if bit_b in (2, 3, 4, 5):
            for a in np.flatnonzero(dm_allowed[:1216, slot_j]):
                dead_peel[int(a // 16), int(a % 16), o] = True

    S_u32 = np.zeros(W_cnt, dtype=np.uint32)
    for i in range(W_cnt):
        val = 0
        for o in range(m):
            if S_w[i, o]: val |= 1 << o
        S_u32[i] = val

    def in_Hc(u, v):
        u76 = int(np.dot(c_76, u)) & 1
        v76 = int(np.dot(c_76, v)) & 1
        cuv = int(np.dot(c_76, u & v)) & 1
        return ((u76 & v76) ^ cuv) == 0

    best_peel_sol = None
    for k_mix_try in kmix_candidates:
        H_0 = 76 - k_mix_try
        k_mix = k_mix_try
        W0, W0_recipes = build_W0_Hc_with_targets(c_76, H_0, must_W0, seed=seed_base + 503 * k_b + 17 * k_mix)
        H_full = W0.copy()
        while H_full.shape[1] < 76:
            c1 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
            c2 = rng.integers(0, 2, size=H_0, dtype=np.uint8)
            u = (W0 @ c1) & 1; v = (W0 @ c2) & 1
            if not in_Hc(u, v): continue
            z = u & v
            cand = np.concatenate([H_full, z[:, None]], axis=1)
            if gf2_rank(cand) > H_full.shape[1]:
                H_full = cand
        Z_init = H_full[:, H_0:]
        W0_perp = gf2_nullspace(W0.T)

        ok_g, coeff_G = gf2_solve(H_full, G_w.T)
        ok_f, coeff_F = gf2_solve(H_full, F_w.T)
        ok_p, coeff_P = gf2_solve(H_full, pure_h_ind)
        assert ok_g and ok_f and ok_p
        alpha = coeff_G[H_0:, :].T.copy()
        beta  = coeff_F[H_0:, :].T.copy()
        gamma_p = coeff_P[H_0:, :].T.copy()

        M_rand = np.eye(k_mix, dtype=np.uint8)
        for _ in range(4 * k_mix):
            r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
            if r1 != r2: M_rand[r1] ^= M_rand[r2]
        alpha_t = (alpha @ M_rand) & 1
        beta_t  = (beta  @ M_rand) & 1
        gamma_t = (gamma_p @ M_rand) & 1

        Q_pairs = np.zeros((k_mix, k_mix), dtype=np.uint32)
        for i in range(W_cnt):
            si = int(S_u32[i])
            ai = np.flatnonzero(alpha_t[i]); bi = np.flatnonzero(beta_t[i])
            for a_idx in ai:
                for b_idx in bi:
                    if a_idx == b_idx: Q_pairs[a_idx, a_idx] ^= si
                    else: Q_pairs[a_idx, b_idx] ^= si; Q_pairs[b_idx, a_idx] ^= si

        gamma_u32 = np.zeros(k_mix, dtype=np.uint32)
        for j in range(k_mix):
            gv = 0
            for o in range(m):
                if gamma_t[o, j]: gv |= 1 << o
            gamma_u32[j] = gv

        L_cols = np.zeros((k_mix, 76), dtype=np.uint32)
        for j in range(k_mix):
            contrib = (F_w & alpha_t[:, j:j + 1]) ^ (G_w & beta_t[:, j:j + 1])
            for h in range(76):
                idxs = np.flatnonzero(contrib[:, h])
                lv = int(np.bitwise_xor.reduce(S_u32[idxs])) if len(idxs) else 0
                L_cols[j, h] = lv ^ int(gamma_u32[j])

        # Search 0-CCX pure-low offset c_off on each peeled slice using MASKED dead-cell witness finder!
        n_offs = 24 if k_mix <= 21 else (16 if k_mix == 22 else (10 if k_mix == 23 else (8 if k_mix == 24 else 1)))
        wit = {}
        for l_star in peeled:
            targ0 = np.zeros(76, dtype=np.uint32)
            lmask = np.zeros(76, dtype=np.uint32)
            for h in range(76):
                val = 0; lm = 0
                for o in range(m):
                    if M_target[h, l_star, o]: val |= 1 << o
                    if not dead_peel[h, l_star, o]: lm |= 1 << o
                targ0[h] = val
                lmask[h] = lm
            best_w = None
            for oi in range(n_offs):
                c_off_u32 = np.uint32(0) if oi == 0 else np.uint32(int(rng.integers(1, 1 << m)))
                targ = targ0 ^ c_off_u32
                out_found = np.zeros(76, dtype=np.uint8)
                out_xt = np.zeros(76, dtype=np.uint32)
                cnt = lib.find_witnesses_gray_masked(
                    k_mix, 76,
                    np.ascontiguousarray(L_cols, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(Q_pairs, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    targ.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    lmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    1 << k_mix,
                    out_found.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_xt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                )
                if best_w is None or cnt > best_w[0]:
                    out_x = np.zeros(76, dtype=np.uint32)
                    for h in range(76):
                        if out_found[h]:
                            xt_bits = np.array([(int(out_xt[h]) >> b) & 1 for b in range(k_mix)], dtype=np.uint8)
                            x_bits = (M_rand @ xt_bits) & 1
                            xv = 0
                            for b in range(k_mix):
                                if x_bits[b]: xv |= 1 << b
                            out_x[h] = xv
                    c_off_vec = np.array([(int(c_off_u32) >> o) & 1 for o in range(m)], dtype=np.uint8)
                    best_w = (cnt, out_found, out_x, c_off_vec)
                    if cnt >= H_0 + 5:
                        break
            wit[l_star] = best_w

        for (l_main, l_sec) in [(peeled[1], peeled[0]), (peeled[0], peeled[1])]:
            avail_m = np.flatnonzero(wit[l_main][1])
            avail_m = avail_m[np.argsort(dead_peel[avail_m, l_main, :].sum(axis=1))]
            _, rp_m = gf2_rref(W0[avail_m, :].T)
            print(f"    [B{k_b}] k_mix={k_mix} H0={H_0} peel ({l_main},{l_sec}): W={W_cnt} {st_cnts}, wit_m={wit[l_main][0]}, rp_m={len(rp_m)}/{H_0}, wit_s={wit[l_sec][0]}", flush=True)
            if len(rp_m) < H_0 - 1:
                continue
            S_fit_main = avail_m[rp_m]
            X_main_mat = np.array([[(int(wit[l_main][2][h]) >> j) & 1 for j in range(k_mix)] for h in S_fit_main], dtype=np.uint8)
            ok_G, C_G = gf2_solve(W0[S_fit_main, :], X_main_mat)
            assert ok_G
            G_prime = (W0 @ C_G) & 1

            avail_s = np.flatnonzero(wit[l_sec][1])
            avail_s = avail_s[np.argsort(dead_peel[avail_s, l_sec, :].sum(axis=1))]
            _, rp_s = gf2_rref(W0[avail_s, :].T)
            avail_s_ind = avail_s[rp_s]

            R_found = None
            for nr in range(min(len(avail_s_ind), H_0 - 5), max(0, H_0 - 14), -1):
                S_2 = avail_s_ind[:nr]
                d_K = H_0 - nr
                X_2 = np.array([[(int(wit[l_sec][2][h]) >> j) & 1 for j in range(k_mix)] for h in S_2], dtype=np.uint8)
                ok_b, C_base = gf2_solve(W0[S_2, :], X_2)
                assert ok_b
                F_base = (W0 @ C_base) & 1
                K_ns = gf2_nullspace(W0[S_2, :])
                K_vecs = (W0 @ K_ns.T) & 1

                M_r = np.eye(k_mix, dtype=np.uint8)
                for _ in range(4 * k_mix):
                    r1 = int(rng.integers(0, k_mix)); r2 = int(rng.integers(0, k_mix))
                    if r1 != r2: M_r[r1] ^= M_r[r2]
                Gp_m = (G_prime @ M_r) & 1
                Fb_m = (F_base @ M_r) & 1
                Zi_m = (Z_init @ M_r) & 1
                Gp_m76 = (c_76 @ Gp_m) & 1
                Fb_m76 = (c_76 @ Fb_m) & 1
                Kv_76  = (c_76 @ K_vecs) & 1

                weights_km = (1 << np.arange(k_mix, dtype=np.uint32))
                bit_hc = np.uint32(1 << k_mix)

                A_mat = np.zeros((k_mix, d_K), dtype=np.uint32)
                for j in range(k_mix):
                    prods_j = Gp_m[:, j:j + 1] & K_vecs
                    proj_j = (W0_perp @ prods_j) & 1
                    hc_j = ((Gp_m76[j] & Kv_76) ^ ((c_76 @ prods_j) & 1)).astype(np.uint32)
                    A_mat[j] = (proj_j.T.astype(np.uint32) @ weights_km) | (hc_j * bit_hc)

                L_vec = (((W0_perp @ Zi_m) & 1).T.astype(np.uint32) @ weights_km).astype(np.uint32)

                Q_r = np.zeros((k_mix, k_mix), dtype=np.uint32)
                for a in range(k_mix):
                    p_aa = Gp_m[:, a] & Fb_m[:, a]
                    pa = (W0_perp @ p_aa) & 1
                    hc_a = int((Gp_m76[a] & Fb_m76[a]) ^ (int(np.dot(c_76, p_aa)) & 1))
                    Q_r[a, a] = np.uint32(int(np.dot(pa.astype(np.uint32), weights_km))) | (bit_hc if hc_a else np.uint32(0))
                    for b_i in range(a + 1, k_mix):
                        p_ab = (Gp_m[:, a] & Fb_m[:, b_i]) ^ (Gp_m[:, b_i] & Fb_m[:, a])
                        pab = (W0_perp @ p_ab) & 1
                        hc_ab = int((Gp_m76[a] & Fb_m76[b_i]) ^ (Gp_m76[b_i] & Fb_m76[a]) ^ (int(np.dot(c_76, p_ab)) & 1))
                        v = np.uint32(int(np.dot(pab.astype(np.uint32), weights_km))) | (bit_hc if hc_ab else np.uint32(0))
                        Q_r[a, b_i] = v; Q_r[b_i, a] = v

                out_r = np.zeros(k_mix, dtype=np.uint32)
                out_c = np.zeros(k_mix, dtype=np.uint32)
                nf = lib.find_free_R_basis(
                    k_mix, d_K,
                    np.ascontiguousarray(A_mat, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(L_vec, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    np.ascontiguousarray(Q_r, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    1 << k_mix,
                    out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                )
                print(f"      Free-R nr={nr} (d_K={d_K}): nf={nf}/{k_mix}", flush=True)
                if nf == k_mix:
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
                    assert gf2_rank(R_mat) == k_mix
                    ok_inv, R_inv = gf2_solve(R_mat, np.eye(k_mix, dtype=np.uint8))
                    assert ok_inv
                    for t in range(k_mix):
                        assert in_Hc(G_new[:, t], F_new[:, t])
                    T_diff = (G_new & F_new) ^ ((Z_init @ R_mat.T) & 1)
                    ok_t, T_W = gf2_solve(W0, T_diff)
                    assert ok_t
                    shift_main = (G_new @ R_inv.T) & 1
                    shift_sec  = (F_new @ R_inv.T) & 1
                    assert np.array_equal(shift_main, G_prime)
                    R_found = (nr, R_mat, R_inv, G_new, F_new, T_W, shift_main, shift_sec)
                    break
            if R_found is None:
                continue

            nr, R_mat, R_inv, G_new, F_new, T_W, shift_main, shift_sec = R_found
            c_off_main = wit[l_main][3]
            c_off_sec  = wit[l_sec][3]

            sels_all = []
            ok_sels = True
            for l_star, smat, coff in [(l_main, shift_main, c_off_main), (l_sec, shift_sec, c_off_sec)]:
                A_eff = G_w ^ ((alpha @ smat.T) & 1)
                B_eff = F_w ^ ((beta  @ smat.T) & 1)
                delta_w = (A_eff & B_eff) ^ (G_w & F_w)
                out_l = ((delta_w.T @ S_w) & 1) ^ ((smat @ gamma_p.T) & 1) ^ coff[None, :]
                resid = out_l ^ M_target[:, l_star, :]
                live_mask = ~dead_peel[:, l_star, :]
                sols_sl = partition_and_solve_slice(A_eff, B_eff, S_w, resid, live_mask, max_sels=4, rng=rng)
                nbad = sum(int(np.any(resid[h] & live_mask[h])) for h in range(76))
                print(f"      Slice l={l_star}: bad_rows={nbad}, sols={None if sols_sl is None else len(sols_sl)}", flush=True)
                if sols_sl is None:
                    ok_sels = False
                    break
                for (g_rows, u_v, v_v, d_adj) in sols_sl:
                    sels_all.append((l_star, g_rows, u_v, v_v, d_adj))
            if not ok_sels:
                continue
            if best_peel_sol is None or len(sels_all) < len(best_peel_sol["sels"]):
                best_peel_sol = {
                    "H_0": H_0, "k_mix": k_mix, "W0": W0, "W0_recipes": W0_recipes,
                    "coeff_G": coeff_G, "coeff_F": coeff_F, "coeff_P": coeff_P,
                    "alpha": alpha, "beta": beta, "gamma_p": gamma_p,
                    "l_main": l_main, "l_sec": l_sec, "c_off_main": c_off_main, "c_off_sec": c_off_sec,
                    "nr": nr, "R_mat": R_mat, "R_inv": R_inv,
                    "G_new": G_new, "F_new": F_new, "T_W": T_W, "shift_main": shift_main,
                    "shift_sec": shift_sec, "sels": sels_all,
                }
                if len(sels_all) <= 4:
                    break
        if best_peel_sol is not None and len(best_peel_sol["sels"]) <= 5:
            break

    assert best_peel_sol is not None, f"Free-R / selector synthesis failed on B{k_b}!"
    H_0 = best_peel_sol["H_0"]; k_mix = best_peel_sol["k_mix"]
    W0 = best_peel_sol["W0"]; W0_recipes = best_peel_sol["W0_recipes"]
    coeff_G = best_peel_sol["coeff_G"]; coeff_F = best_peel_sol["coeff_F"]; coeff_P = best_peel_sol["coeff_P"]
    alpha = best_peel_sol["alpha"]; beta = best_peel_sol["beta"]; gamma_p = best_peel_sol["gamma_p"]
    l_main = best_peel_sol["l_main"]; l_sec = best_peel_sol["l_sec"]
    c_off_main = best_peel_sol["c_off_main"]; c_off_sec = best_peel_sol["c_off_sec"]
    R_mat  = best_peel_sol["R_mat"]; R_inv  = best_peel_sol["R_inv"]
    G_new  = best_peel_sol["G_new"]; F_new  = best_peel_sol["F_new"]
    T_W    = best_peel_sol["T_W"]
    shift_main = best_peel_sol["shift_main"]; shift_sec  = best_peel_sol["shift_sec"]
    sels_all   = best_peel_sol["sels"]
    n_sels = len(sels_all)

    # Apply peeled-slice dead-cell readback mutations to aw_work so aw_work matches the EXACT circuit!
    for l_star, smat, coff in [(l_main, shift_main, c_off_main), (l_sec, shift_sec, c_off_sec)]:
        A_eff = G_w ^ ((alpha @ smat.T) & 1)
        B_eff = F_w ^ ((beta  @ smat.T) & 1)
        delta_w = (A_eff & B_eff) ^ (G_w & F_w)
        out_l = ((delta_w.T @ S_w) & 1) ^ ((smat @ gamma_p.T) & 1) ^ coff[None, :]
        for (sl_l, g_rows, u_v, v_v, d_adj) in sels_all:
            if sl_l != l_star: continue
            for h in g_rows:
                dq = (B_eff[:, h] & u_v) ^ (A_eff[:, h] & v_v) ^ (u_v & v_v)
                out_l[h] ^= ((dq @ S_w) & 1) ^ d_adj
        diff_l = out_l ^ M_target[:, l_star, :]
        for h in range(76):
            for o in np.flatnonzero(diff_l[h]):
                assert dead_peel[h, l_star, o], f"LIVE residual mismatch at B{k_b} h={h} l={l_star} o={o}!"
                col = ind_cols[o]
                apply_dead_toggle(16 * h + l_star, col // 7, col % 7)

    # =========================================================================
    # Step 5: EMIT EXACT KMB v2 CIRCUIT!
    # =========================================================================
    cb = CircuitBuilder()

    # 5a. Entry: expose b5^b6 invariants (5 CNOTs)
    for j in range(5):
        cb.add("CX", 11 + 7 * j + 6, 11 + 7 * j + 5)

    # 5b. Low basis L_16 (6 CCX -> q46..q51)
    q_a0a1, q_a0a2, q_a1a2, q_a0a3, q_a1a3 = 16, 23, 30, 37, 44
    cb.add("CCX", 2, 3, 46)       # a2a3
    cb.add("CCX", q_a0a1, 2, 47)  # a0a1a2
    cb.add("CCX", q_a0a1, 3, 48)  # a0a1a3
    cb.add("CCX", q_a0a2, 3, 49)  # a0a2a3
    cb.add("CCX", q_a1a2, 3, 50)  # a1a2a3
    cb.add("CCX", 47, 3, 51)      # a0a1a2a3
    low_uncomp = [
        (51, [47], 0, [3], 0),
        (50, [q_a1a2], 0, [3], 0),
        (49, [q_a0a2], 0, [3], 0),
        (48, [q_a0a1], 0, [3], 0),
        (47, [q_a0a1], 0, [2], 0),
        (46, [2], 0, [3], 0),
    ]
    low_qs = [None, 0, 1, 2, 3, q_a0a1, q_a0a2, q_a1a2, q_a0a3, q_a1a3, 46, 47, 48, 49, 50, 51]
    l_idx = np.arange(16, dtype=np.int64)
    a0 = (l_idx >> 0) & 1; a1 = (l_idx >> 1) & 1; a2 = (l_idx >> 2) & 1; a3 = (l_idx >> 3) & 1
    L16_mat = np.stack([
        np.ones(16, dtype=np.uint8), a0, a1, a2, a3,
        a0 & a1, a0 & a2, a1 & a2, a0 & a3, a1 & a3, a2 & a3,
        a0 & a1 & a2, a0 & a1 & a3, a0 & a2 & a3, a1 & a2 & a3, a0 & a1 & a2 & a3,
    ], axis=1).astype(np.uint8)

    def low_vec_to_form(vec16):
        ok, c = gf2_solve(L16_mat, vec16)
        assert ok
        return int(c[0]), [low_qs[i] for i in range(1, 16) if c[i]]

    def low_indicator_form(l_code):
        v = np.zeros(16, dtype=np.uint8); v[l_code] = 1
        return low_vec_to_form(v)

    # 5c. Pure-high W_0 basis (44 CCX -> q52..q95)
    W0_qs = [None, 4, 5, 6, 7, 8, 9, 10] + list(range(52, 52 + H_0 - 8))
    W0_uncomp = []
    for idx_r, (u_idxs, cu, v_idxs, cv) in enumerate(W0_recipes):
        q_w = 52 + idx_r
        U = [W0_qs[i] for i in u_idxs]
        V = [W0_qs[i] for i in v_idxs]
        ccx_u = cb.emit_product_xor(U, cu, V, cv, [q_w])
        assert ccx_u == 1
        W0_uncomp.append((q_w, U, cu, V, cv))

    # 5d. Mixed-high p'_0..p'_{k_mix-1} (k_mix CCX -> q_{44+H_0}..q119)!
    # p'_t = (F_new[:, t] + 1[l_main]) * (G_new[:, t] + 1[l_sec])
    p_qs = list(range(44 + H_0, 120))
    assert len(p_qs) == k_mix
    c_lm, U_lm = low_indicator_form(l_main)
    c_ls, U_ls = low_indicator_form(l_sec)
    ok_fn, C_Fnew = gf2_solve(W0, F_new)  # (H_0, 24)
    ok_gn, C_Gnew = gf2_solve(W0, G_new)  # (H_0, 24)
    assert ok_fn and ok_gn
    p_uncomp = []
    for t in range(k_mix):
        U_h = [W0_qs[i] for i in range(1, H_0) if C_Fnew[i, t]]
        V_h = [W0_qs[i] for i in range(1, H_0) if C_Gnew[i, t]]
        cu = int(C_Fnew[0, t]) ^ c_lm
        cv = int(C_Gnew[0, t]) ^ c_ls
        ccx_u = cb.emit_product_xor(U_h + U_lm, cu, V_h + U_ls, cv, [p_qs[t]])
        assert ccx_u == 1
        p_uncomp.append((p_qs[t], U_h + U_lm, cu, V_h + U_ls, cv))

    # Helper to convert a H_full coeff vector (c_W (H_0,), c_Z (24,)) into physical (const, qubits) over W0_qs + p_qs!
    # Remember: Z_init = (p' ^ T_diff) @ R_inv.T, where T_diff = W0 @ T_W!
    # So W0 @ c_W ^ Z_init @ c_Z = W0 @ (c_W ^ T_W @ (R_inv.T @ c_Z)) ^ p' @ (R_inv.T @ c_Z)!
    def hfull_coeff_to_form(c_W, c_Z):
        c_p = (R_inv.T @ c_Z) & 1
        c_W_eff = (c_W ^ ((T_W @ c_p) & 1)) & 1
        qs = [W0_qs[i] for i in range(1, H_0) if c_W_eff[i]] + [p_qs[t] for t in range(k_mix) if c_p[t]]
        return int(c_W_eff[0]), qs

    # 5e. Selectors s_0..s_{n_sels-1} (n_sels CCX -> q120..q_{120+n_sels-1})!
    # Remember: on l = l_main, physical p' evaluates to P_main = (F_new & G_new) ^ G_new!
    # On l = l_sec, physical p' evaluates to P_sec = (F_new & G_new) ^ F_new!
    P_main_mat = np.concatenate([W0, (F_new & G_new) ^ G_new], axis=1)  # (76, 76)
    P_sec_mat  = np.concatenate([W0, (F_new & G_new) ^ F_new], axis=1)  # (76, 76)
    Wp_qs = W0_qs + p_qs
    sel_qs = list(range(120, 120 + n_sels))
    sel_uncomp = []
    for k_s, (sl_l, g_rows, u_v, v_v, d_adj) in enumerate(sels_all):
        ind_vec = np.zeros(76, dtype=np.uint8)
        for h in g_rows: ind_vec[h] = 1
        mat_use = P_main_mat if sl_l == l_main else P_sec_mat
        ok_s, c_s = gf2_solve(mat_use, ind_vec)
        assert ok_s, "Selector H_k solve failed!"
        U_h = [Wp_qs[i] for i in range(1, 76) if c_s[i]]
        cu = int(c_s[0])
        c_li, V_li = low_indicator_form(sl_l)
        ccx_u = cb.emit_product_xor(U_h, cu, V_li, c_li, [sel_qs[k_s]])
        assert ccx_u == 1
        sel_uncomp.append((sel_qs[k_s], U_h, cu, V_li, c_li))

    # 5f. Emit all W_cnt output writes q_0..q_{W_cnt-1}!
    for i in range(W_cnt):
        c_gh, U_gh = hfull_coeff_to_form(coeff_G[:H_0, i], coeff_G[H_0:, i])
        c_fh, V_fh = hfull_coeff_to_form(coeff_F[:H_0, i], coeff_F[H_0:, i])
        c_yl, U_yl = low_vec_to_form(Y_w[i])
        c_zl, V_zl = low_vec_to_form(Z_w[i])
        U_sel = [sel_qs[k_s] for k_s in range(n_sels) if sels_all[k_s][2][i]]
        V_sel = [sel_qs[k_s] for k_s in range(n_sels) if sels_all[k_s][3][i]]

        targets = [phys_word_q(ind_cols[o]) for o in np.flatnonzero(S_w[i])]
        for (c_dep, coeff) in dep_bit1:
            if int(np.dot(coeff, S_w[i])) & 1:
                targets.append(phys_word_q(c_dep))

        cb.emit_product_xor(U_gh + U_yl + U_sel, c_gh ^ c_yl, V_fh + V_zl + V_sel, c_fh ^ c_zl, targets)

    # 5g. Direct selector XOR d_adj (0 CCX!)
    for k_s, (_, _, _, _, d_adj) in enumerate(sels_all):
        q_s = sel_qs[k_s]
        for o in np.flatnonzero(d_adj):
            cb.add("CX", q_s, phys_word_q(ind_cols[o]))
        for (c_dep, coeff) in dep_bit1:
            if int(np.dot(coeff, d_adj)) & 1:
                cb.add("CX", q_s, phys_word_q(c_dep))

    # 5h. Pure-high finish (0 CCX!)
    # - ind_cols: using coeff_P (uses W0 + p', already included in gamma_p!)
    for o, col in enumerate(ind_cols):
        c0, qs = hfull_coeff_to_form(coeff_P[:H_0, o], coeff_P[H_0:, o])
        cb.emit_linear_xor(qs, c0, phys_word_q(col))
    # - bit0_cols: purely in W_0 (ZERO p' pollution!)
    for c_col in bit0_cols:
        ok_b0, c_w = gf2_solve(W0, P_work[:76, c_col])
        assert ok_b0
        qs = [W0_qs[i] for i in range(1, H_0) if c_w[i]]
        cb.emit_linear_xor(qs, int(c_w[0]), phys_word_q(c_col))
    # - dep_bit1: coeff_P combo (exact match to ind_cols p' shift!) + pure W_0 diff!
    for (c_dep, coeff) in dep_bit1:
        cW_sum = np.zeros(H_0, dtype=np.uint8)
        cZ_sum = np.zeros(k_mix, dtype=np.uint8)
        v_diff = P_work[:76, c_dep].copy()
        for o in np.flatnonzero(coeff):
            cW_sum ^= coeff_P[:H_0, o]
            cZ_sum ^= coeff_P[H_0:, o]
            v_diff ^= P_work[:76, ind_cols[o]]
        ok_df, c_wdf = gf2_solve(W0, v_diff)
        assert ok_df
        c0, qs = hfull_coeff_to_form((cW_sum ^ c_wdf) & 1, cZ_sum)
        cb.emit_linear_xor(qs, c0, phys_word_q(c_dep))

    # 5i. Pure-low finish on all 30 active outputs (0 CCX!), INCLUDING 0-CCX pure-low c_off on l_main, l_sec!
    yz_w = Y_w & Z_w  # (W_cnt, 16)
    for o, col in enumerate(ind_cols):
        low_t = D_work[:16, col].copy()
        for i in np.flatnonzero(S_w[:, o]):
            low_t ^= yz_w[i]
        low_t[l_main] ^= c_off_main[o]
        low_t[l_sec]  ^= c_off_sec[o]
        c0, qs = low_vec_to_form(low_t)
        cb.emit_linear_xor(qs, c0, phys_word_q(col))
    for c_col in bit0_cols:
        c0, qs = low_vec_to_form(D_work[:16, c_col])
        cb.emit_linear_xor(qs, c0, phys_word_q(c_col))
    for (c_dep, coeff) in dep_bit1:
        low_t = D_work[:16, c_dep].copy()
        for i in range(W_cnt):
            if int(np.dot(coeff, S_w[i])) & 1:
                low_t ^= yz_w[i]
        low_t[l_main] ^= int(np.dot(coeff, c_off_main)) & 1
        low_t[l_sec]  ^= int(np.dot(coeff, c_off_sec)) & 1
        c0, qs = low_vec_to_form(low_t)
        cb.emit_linear_xor(qs, c0, phys_word_q(c_dep))

    # 5j. Reverse-LIFO 0-CCX uncomputation: selectors -> p' -> W_0 -> L_16!
    # MUST run BEFORE exit CX(word_j[6], word_j[5]) so b5^b6 invariants (q16,q23,q30,q37,q44) stay valid!
    for (q_s, U, cu, V, cv) in reversed(sel_uncomp):
        cb.emit_hmr_and_quad_phase(q_s, U, cu, V, cv)
    for (q_p, U, cu, V, cv) in reversed(p_uncomp):
        cb.emit_hmr_and_quad_phase(q_p, U, cu, V, cv)
    for (q_w, U, cu, V, cv) in reversed(W0_uncomp):
        cb.emit_hmr_and_quad_phase(q_w, U, cu, V, cv)
    for (q_l, U, cu, V, cv) in low_uncomp:
        cb.emit_hmr_and_quad_phase(q_l, U, cu, V, cv)

    # 5k. Exit: restore word_j[5] (5 CNOTs)
    for j in range(5):
        cb.add("CX", 11 + 7 * j + 6, 11 + 7 * j + 5)

    raw_bytes = encode_kmb(cb.ops)
    prev_5 = aw_work[:, 5 * (k_b - 1) : 5 * k_b].copy()
    next_5 = aw_work[:, 5 * k_b : 5 * k_b + 5].copy()
    stats = verify_kmb_symbolic(raw_bytes, prev_5, next_5, num_addresses=aw_work.shape[0])
    stats["hint"] = {
        "peel": list(peeled), "plan": list(best_pl), "mode": best_mode, "seed": int(best_seed),
        "W": int(W_cnt), "stages": list(st_cnts), "n_sels": int(n_sels),
        "H_0": int(H_0), "k_mix": int(k_mix), "nr": int(best_peel_sol["nr"]),
    }
    dt = time.time() - t0
    print(f"  FOLLOWER B{k_b:2d} (m={m}): VERIFIED! CCX={stats['ccx']} (74+{n_sels}+{W_cnt}, stages={st_cnts}, plan={best_pl}, mode={best_mode}, peel={peeled}, nr={best_peel_sol['nr']}), nq={stats['nq']}, hmr={stats['hmr']}, ops={stats['ops']} ({dt:.1f}s)", flush=True)

    # Commit aw_work into aw_mod in-place!
    aw_mod[:] = aw_work
    return raw_bytes, stats


if __name__ == "__main__":
    GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
    d = np.load(GUARDED)
    aw_orig = d["angle_words"].astype(np.int64)
    edges = d["tree_edges"].astype(np.int64)
    dm_orig = compute_dead_mask(aw_orig, edges)
    aw_mod = aw_orig.copy()

    FOLLOWERS = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
    PREV_IS_38 = {2, 6, 8, 12}

    print("=== COMPILING & SYMBOLICALLY VERIFYING ALL 10 4+7 L=13 FOLLOWERS ===")
    tot = 0
    for k_b in FOLLOWERS:
        _, st = compile_47_batch(aw_mod, k_b, dm_orig, allow_prev_dead=(k_b in PREV_IS_38), n_seeds=2, seed_base=42)
        tot += st["ccx"]
    print(f"\n==> ALL 10 FOLLOWERS VERIFIED! Total CCX = {tot} (vs #46=2181, kirill~2012)")
