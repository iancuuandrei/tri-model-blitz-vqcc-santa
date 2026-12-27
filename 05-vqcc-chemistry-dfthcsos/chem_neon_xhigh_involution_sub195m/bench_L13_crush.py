"""FAST (15x sped-up) 10-follower benchmark of our v*-aligned, hole-aware L=13 & L=12 solver!
Separates Python contraction from C FWHT cap search -> ~1-2 seconds per batch!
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
from audit_all15_and_2tier import get_enhanced_dead_mask, FOLLOWERS

DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL_PATH)

lib.solve_paired_block_aligned.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.solve_paired_block_aligned.restype = ctypes.c_int


def contract_stage_once(X_out, sl_indices, prev_prods, holes, L, rng, force_lows=(), extra_lows=(), nfirst=0, use_dead=True):
    """Run Python GF(2) quotient contractions ONCE for a given (force_lows, extra_lows) config!"""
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


def solve_best_pairs_for_stage(X_out, sl, prev_prods, holes, L, rng, f_opts, ex_fn, use_dead, align_v, max_cap_hint=52):
    b = len(sl)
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
                # Fiber capacity lower bound: d_target <= n_low + b//2 + 1!
                d_cap_lb = min(d_phi, n_low + (b // 2) + 2)
                min_np_fiber = (n_low * b - d_cap_lb + 1) // 2
                start_cap = max(min_np_here, min_np_fiber)
                if start_cap >= best_np:
                    continue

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
                    nsols = lib.solve_paired_block_aligned(
                        n_low, b, 75,
                        rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        d_phi, n_drop, int(rng.integers(1, 1 << 62)), align_q,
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
                        # Verify exact!
                        for j in range(b):
                            for li in range(L):
                                acc = 0
                                for (ym, zm, f_h, g_h, s_m) in pairs_lifted:
                                    if (s_m >> j) & 1:
                                        if (ym >> li) & 1: acc ^= f_h
                                        if (zm >> li) & 1: acc ^= g_h
                                assert acc == Y_res[j][li]
                        best_np = npairs
                        best_res = (pairs_lifted, chosen_masks, chosen_holes)
                        break
    return best_res


def solve_batch_fast(k_b, peeled_lows, stage_plan, use_dead=True, seed=42):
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
    order = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    all1 = (1 << L) - 1

    prev_prods = []
    off = 0
    stage_counts = []
    all_pairs = []
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        if st_i >= 1:
            sl = sorted(sl, key=lambda o: -len(holes[o]))
        min_h = min(len(holes[o]) for o in sl) if use_dead else 0
        n_prev = len(prev_prods)

        f_opts = [()]
        if n_prev + min_h >= 76:
            f_opts.insert(0, (all1,))
        if n_prev + min_h >= 154:
            f_opts.insert(0, (all1, all1 ^ 1))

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
    print("=== FAST 10-FOLLOWER BENCHMARK: v*-ALIGNED HOLE-AWARE L=13 ===")
    kirill = {2: 204, 3: 199, 4: 204, 6: 204, 8: 204, 9: 198, 10: 198, 12: 204, 13: 198, 14: 198}
    tot_L13 = 0
    for k_b in FOLLOWERS:
        dm = get_enhanced_dead_mask(k_b)[:1216].reshape(76, 16, 5)
        ranked = sorted([(l, int(dm[:, l, :].sum())) for l in range(3, 16)], key=lambda kv: -kv[1])
        peel2 = (ranked[0][0], ranked[1][0])
        peel2_keep = (ranked[-1][0], ranked[-2][0])

        _, ind_cols, _, _, _, _ = prepare_batch(k_b, list(peel2))
        m = len(ind_cols)
        plans13 = {
            24: [[7, 7, 6, 4], [7, 7, 7, 3], [7, 7, 5, 5], [6, 6, 6, 6]],
            23: [[7, 7, 6, 3], [7, 7, 5, 4], [7, 6, 5, 5], [6, 6, 6, 5]],
        }[m]

        best_w = 999; best_info = ""
        t_b = time.time()
        for p2_name, p2 in [("dead_peel", peel2), ("keep_dead", peel2_keep)]:
            for pl in plans13:
                r = solve_batch_fast(k_b, p2, pl, use_dead=True, seed=42)
                if r:
                    w = sum(r[0])
                    if w < best_w:
                        best_w = w
                        best_info = f"{p2_name}{p2} {pl} -> W={w} {r[0]}"
        est_sels = 4 if (ranked[0][1] >= 25 and ranked[1][1] >= 25) else 5
        est_tot = 74 + est_sels + best_w
        tot_L13 += est_tot
        print(f"  B{k_b:2d} (m={m}, dead={int(dm.sum()):3d}): {best_info:48s} | est={est_tot} (vs kirill={kirill[k_b]}, diff={est_tot-kirill[k_b]:+d}) [{time.time()-t_b:.1f}s]", flush=True)
    print(f"\n  10-FOLLOWER SUM (L=13 est): {tot_L13} vs kirill ~{sum(kirill.values())} (diff={tot_L13 - sum(kirill.values()):+d})")
