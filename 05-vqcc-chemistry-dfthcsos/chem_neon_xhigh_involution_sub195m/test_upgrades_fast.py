# SPDX-License-Identifier: Apache-2.0
"""Fast benchmark of:
  1. Upgraded solve_38_pairs (d_init=12, MAX_POOL=262144, n_proj=6) on all 5 leaders (k=0,1,5,7,11) + k=0 m=32!
  2. Dead-cell counts on leaders k=0,1,5,7,11!
  3. Upgraded L=13 4+7 follower solver: late-heavy stage plans + low-weight v_try + lifted d_cap_lb!
"""
import ctypes
import time
import numpy as np
from test_full_2slice_involution import gf2_nullspace, gf2_rank
from test_end_to_end_peel import (
    compute_dead_mask, int_span, int_solve, int_kernel, int_perp, int_mul_basis, odd_par, pack_u128_arr,
)
from compiler_38 import extract_38_delta
from compiler_47 import prepare_47_batch, _def_c_int

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
DLL = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL)
lib.solve_38_pairs.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_38_pairs.restype = ctypes.c_int
lib.solve_paired_block_full.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.solve_paired_block_full.restype = ctypes.c_int

npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm_orig = compute_dead_mask(aw, edges)

print("=== 1. UPGRADED solve_38_pairs ON 5 LEADERS ===", flush=True)
for k in [0, 1, 5, 7, 11]:
    dm_k = int(dm_orig[:1216, 5 * k : 5 * k + 5].sum())
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    D_30 = D_35[:, active_30]
    G = D_30[:1216].reshape(152, 8, 30)
    M = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    M_flat = M.reshape(151, 210)
    phi0 = gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint32)
    w30 = (1 << np.arange(30, dtype=np.uint32))
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * 30 : (l + 1) * 30].astype(np.uint32) @ w30).astype(np.uint32)
    out_s = np.zeros(128, dtype=np.uint32)
    out_y = np.zeros(128, dtype=np.uint32)
    out_z = np.zeros(128, dtype=np.uint32)
    npairs_c = ctypes.c_int(0)
    hit = None
    for dt in [22, 20, 19, 18]:
        t0 = time.time()
        ok = lib.solve_38_pairs(
            30, d_phi, dt,
            np.ascontiguousarray(phi_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            2000 + 37 * k + 13 * dt, 12,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs_c),
        )
        if ok:
            hit = (dt, int(npairs_c.value), round(time.time() - t0, 2))
            break
    print(f"  Leader k={k:2d} (dead={dm_k:3d}): m=30 best={hit}", flush=True)

# Also test k=0 with m=32 (including word3[5]^word3[6] and word4[5]^word4[6]!)
_, _, D_35_0, active_30_0 = extract_38_delta(aw, 0)
D_32 = np.zeros((1219, 32), dtype=np.uint8)
D_32[:, :30] = D_35_0[:, active_30_0]
D_32[:, 30] = D_35_0[:, 7 * 3 + 5] ^ D_35_0[:, 7 * 3 + 6]
D_32[:, 31] = D_35_0[:, 7 * 4 + 5] ^ D_35_0[:, 7 * 4 + 6]
G32 = D_32[:1216].reshape(152, 8, 32)
M32 = (G32 ^ G32[:, :1, :] ^ G32[:1, :, :] ^ G32[:1, :1, :])[1:, 1:, :]
phi32 = gf2_nullspace(M32.reshape(151, 224))
d_phi32 = phi32.shape[0]
phi32_7 = np.zeros((d_phi32, 7), dtype=np.uint32)
w32 = (1 << np.arange(32, dtype=np.uint32))
for l in range(7):
    phi32_7[:, l] = (phi32[:, l * 32 : (l + 1) * 32].astype(np.uint32) @ w32).astype(np.uint32)
out_s = np.zeros(128, dtype=np.uint32); out_y = np.zeros(128, dtype=np.uint32); out_z = np.zeros(128, dtype=np.uint32)
npairs_c = ctypes.c_int(0)
for dt in [34, 32, 30]:
    t0 = time.time()
    ok = lib.solve_38_pairs(
        32, d_phi32, dt,
        np.ascontiguousarray(phi32_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        9001 + dt, 10,
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.byref(npairs_c),
    )
    if ok:
        print(f"  Leader k= 0 m=32 (d_phi={d_phi32}): HIT dt={dt} -> {int(npairs_c.value)} pairs ({time.time()-t0:.2f}s)!", flush=True)
        break

print("\n=== 2. UPGRADED L=13 LATE-HEAVY & LOW-WEIGHT PROBE TEST ON B2 & B3 ===", flush=True)
def contract_v2(X_out, sl_indices, prev_prods, holes, L, rng, force_lows=(), extra_lows=(), nfirst=0, use_dead=True, low_weight_v=True):
    b = len(sl_indices); H = 75
    def dead_toggle(h1, li): return (1 << li, 0, 1 << h1, 0)
    prefix = []; Y_res = []; chosen_masks = []; chosen_holes = []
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
                lsb = m_ & -m_; r ^= mat_list[lsb.bit_length() - 1]; m_ ^= lsb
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
        u_cols = [0] * (nM + 1); pen = 0
        for v_mask in current_v:
            cvals = pool_on_v(v_mask, projected=False)
            for idx_c in range(nM + 1): u_cols[idx_c] |= cvals[idx_c] << pen
            pen += H
        if pen > 0:
            S_piv = int_span(u_cols[:-1])
            sol_mask = int_solve(S_piv, u_cols[-1])
            if sol_mask is None: return None
        else:
            sol_mask = 0
        if d_rem > 0 and nM > pen:
            max_probes = min(L - len(current_v), (nM - pen + 2) // d_rem)
            C_piv = int_span(current_v)
            # Prioritize single-coordinate low vectors e_li when low_weight_v=True!
            unit_order = list(range(L))
            rng.shuffle(unit_order)
            for _ in range(max_probes):
                hit = None
                cands = ([1 << li for li in unit_order] if low_weight_v else []) + [int(rng.integers(1, 1 << L)) for _ in range(6)]
                tried = 0
                for v_try in cands:
                    if int_solve(C_piv, v_try) is not None: continue
                    tried += 1
                    cvals = pool_on_v(v_try, projected=True)
                    a_cols = [u_cols[idx_c] | (cvals[idx_c] << pen) for idx_c in range(nM + 1)]
                    S_try = int_span(a_cols[:-1])
                    sol_try = int_solve(S_try, a_cols[-1])
                    if sol_try is not None:
                        hit = (v_try, a_cols, sol_try); break
                    if tried >= 6: break
                if hit is None: break
                v_try, u_cols, sol_mask = hit
                pen += d_rem; current_v.append(v_try); C_piv = int_span(current_v)
        if pen > 0:
            ker = int_kernel(u_cols[:-1])
            if ker:
                if len(ker) > 62:
                    for ki in range(len(ker)):
                        if rng.integers(0, 2): sol_mask ^= ker[ki]
                else:
                    sol_mask ^= int_mul_basis(int(rng.integers(0, 1 << len(ker))), ker)
        y_list = list(X_out[o]); m_ = sol_mask
        while m_:
            lsb = m_ & -m_; pi = lsb.bit_length() - 1; m_ ^= lsb
            ym, zm, f75, g75 = M_pool[pi]
            for li in range(L):
                if (ym >> li) & 1: y_list[li] ^= f75
                if (zm >> li) & 1: y_list[li] ^= g75
        Y_res.append(y_list); prefix.extend(y_list); chosen_masks.append(sol_mask); chosen_holes.append(Hj)
    Q_low = int_perp(list(force_lows), L); n_low = len(Q_low); T_low = int_span(Q_low)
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

def run_plan_v2(prep, stage_plan, seed=42, asc_within_late=True):
    X_out = prep["X_out"]; holes = prep["holes"]; L = len(prep["active_lows"]); m = len(X_out)
    c_75_int = sum((1 << h1) for h1 in range(75) if prep["c_76"][h1 + 1])
    need_init = prep["need_init"]
    c_lo = c_75_int & ((1 << 64) - 1); c_hi = (c_75_int >> 64) & ((1 << 64) - 1)
    rng = np.random.default_rng(seed)
    asc = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))
    stages = []
    off = 0
    for d_out in stage_plan:
        stages.append(asc[off:off + d_out]); off += d_out
    all1 = (1 << L) - 1
    prev_prods = []; stage_counts = []
    for st_i, sl in enumerate(stages):
        d_out = len(sl)
        if st_i >= 1:
            # Put HIGHER hole outputs LAST so they enjoy TINY d_rem!
            sl = sorted(sl, key=lambda o: len(holes[o]) if asc_within_late else -len(holes[o]))
        min_h = min(len(holes[o]) for o in sl)
        n_prev = len(prev_prods)
        f_opts = [()]
        if n_prev + min_h >= 75: f_opts.insert(0, (all1,))
        if n_prev + min_h >= 150: f_opts.insert(0, (all1, all1 ^ 1))
        best_np = 60; best_res = None
        for fl in f_opts:
            n_low = L - len(fl)
            for rep in range(2):
                c_out = contract_v2(X_out, sl, prev_prods, holes, L, rng, force_lows=fl, use_dead=True, low_weight_v=True)
                if c_out is None: continue
                Y_res, chosen_masks, chosen_holes, Q_low, n_low, rows_75, r_paid, phi0 = c_out
                d_phi = len(phi0)
                if d_phi > 60: continue
                start_cap = (r_paid + 1) // 2
                if start_cap >= best_np: continue
                rows_u128 = pack_u128_arr(rows_75); phi_u128 = pack_u128_arr(phi0)
                out_buf = np.zeros(4 * 512, dtype=np.uint64); npairs_c = ctypes.c_int(0)
                align_q = 0
                if st_i <= 1:
                    for qi, qv in enumerate(Q_low):
                        if odd_par(qv & all1): align_q |= 1 << qi
                for cap_try in range(start_cap, best_np):
                    d_target = max(0, n_low * d_out - 2 * cap_try)
                    if d_target > d_phi: continue
                    nsols = lib.solve_paired_block_full(
                        n_low, d_out, 75,
                        rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        d_phi, d_phi - d_target, int(rng.integers(1, 1 << 62)), align_q,
                        0, ctypes.c_uint64(c_lo), ctypes.c_uint64(c_hi), ctypes.c_uint32(0),
                        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), 1, ctypes.byref(npairs_c),
                    )
                    if nsols > 0:
                        npairs = int(npairs_c.value)
                        pairs_l = []
                        for pi in range(npairs):
                            o7 = pi * 7
                            fh = int(out_buf[o7 + 3]) | (int(out_buf[o7 + 4]) << 64)
                            gh = int(out_buf[o7 + 5]) | (int(out_buf[o7 + 6]) << 64)
                            pairs_l.append((int_mul_basis(int(out_buf[o7 + 1]), Q_low), int_mul_basis(int(out_buf[o7 + 2]), Q_low), fh, gh))
                        best_np = npairs; best_res = pairs_l; break
        if best_res is None: return None
        stage_counts.append(best_np)
        prev_prods.extend(best_res)
    return stage_counts

for k_b, peel, plans in [
    (2, [15, 7], [[6, 5, 6, 7], [5, 5, 6, 8], [5, 6, 6, 7], [6, 6, 6, 6], [7, 5, 5, 7], [7, 6, 5, 6], [8, 8, 8]]),
    (3, [14, 6], [[5, 5, 6, 7], [6, 5, 5, 7], [5, 6, 5, 7], [6, 6, 5, 6], [7, 5, 5, 6], [8, 8, 7]]),
]:
    dm_cur = dm_orig[:, 5 * k_b : 5 * k_b + 5]
    dm_prev = dm_orig[:, 5 * (k_b - 1) : 5 * k_b]
    dm_allowed = (dm_cur | dm_prev) if k_b == 2 else dm_cur
    prep = prepare_47_batch(aw, k_b, peel, dm_allowed)
    for pl in plans:
        t0 = time.time()
        st = run_plan_v2(prep, pl, seed=42 + 7 * k_b, asc_within_late=True)
        print(f"  B{k_b} L=13 plan={pl}: W={sum(st) if st else None} stages={st} ({time.time()-t0:.2f}s)", flush=True)
