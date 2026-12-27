# SPDX-License-Identifier: Apache-2.0
"""Wave 2 4|7 C-4 Mega-V2 Solver powered by fast_meet_v2.dll (missing=1,2,3 + 16k V search!):
Attacks ALL 10 coded loaders for immediate clean-from-source CCX drops:
  - k=3  (222 -> 221): b5_30 (12c + 1l + 2h = 15 rows!)
  - k=8  (226 -> 224): Block 1 37 (0c+1h on 1low) + Block 3 b6_34_2low (2c + 2l + 3h = 7 rows!)
  - k=14 (223 -> 222): b5_31_hash2 (11c + 2h = 13 rows!)
  - k=9  (223 -> 222): b5_31_hash3 (10c + 3h = 13 rows!)
  - k=13 (222 -> 221): b5_30_hash3 (11c + 1l + 3h or 10c + 2l + 3h = 15 rows!)
  - k=12 (226 -> 225): b6_34_2low (1c + 2l + 3h? Wait: 7 rows -> 1c+3l+3h or 2c+2l+3h!)
  - k=2  (227 -> 226): b6_35_2low (0c + 2l + 3h = 5 rows!)"""
import os, sys, time
from ctypes import CDLL, POINTER, byref, c_int, c_uint32
from pathlib import Path
from random import Random
import numpy as np

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WORK = SRC.parent
WAVE2 = WORK / "wave2"
sys.path.insert(0, str(SRC))
os.chdir(str(SRC))

import holes_mega
from holes_mega import *
from optimize_38_worker import prove_plan_pure

# Inject fast_meet_v2.dll (supports missing=1,2,3 and nx,ny <= 16!)
if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
    os.add_dll_directory("C:/Strawberry/c/bin")
lib_v2 = CDLL(str((WAVE2 / "fast_meet_v2.dll").resolve()))
fn_v2 = lib_v2.hash_pairsearch
fn_v2.argtypes = [
    POINTER(c_uint32), POINTER(c_uint32), c_int,
    POINTER(c_uint32), POINTER(c_uint32), c_int,
    c_int, c_int, c_int,
    POINTER(c_int), POINTER(c_int),
]
fn_v2.restype = c_int
holes_mega.HASH_MEET_FN = fn_v2

def call_hash_meet_v2(T_x, free_x, T_y, free_y, extra, n_cols, missing, B_span=None):
    d = len(extra)
    if d > 26 or d < n_cols + missing:
        return None
    x0 = proj_cols_to_extra(T_x, extra, B_span, n_cols)
    y0 = proj_cols_to_extra(T_y, extra, B_span, n_cols)
    fx = [v for mat in free_x for v in proj_cols_to_extra(mat, extra, B_span, n_cols)]
    fy = [v for mat in free_y for v in proj_cols_to_extra(mat, extra, B_span, n_cols)]
    ax, ay = c_int(0), c_int(0)
    cx0 = (c_uint32 * n_cols)(*x0)
    cy0 = (c_uint32 * n_cols)(*y0)
    cfx = (c_uint32 * max(1, len(fx)))(*fx) if fx else (c_uint32 * 1)(0)
    cfy = (c_uint32 * max(1, len(fy)))(*fy) if fy else (c_uint32 * 1)(0)
    hit = fn_v2(cx0, cfx, len(free_x), cy0, cfy, len(free_y), n_cols, d, missing, byref(ax), byref(ay))
    if hit == 1:
        return ax.value, ay.value
    return None

def solve_b5_v2(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=120, lin_tries=12, max_k=14):
    """Upgraded b=5 (n=15) solver supporting n_hash in {1,2,3} and K up to 14!"""
    assert n_common + n_lin + n_hash == target_rows
    b = 5
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]

    for it in range(effort):
        zs = [rng.getrandbits(75) for _ in range(n_common)]
        def syn(rx):
            return sum(mul(z, rx) << (15 * i) for i, z in enumerate(zs))
        M_pool = [syn(rx) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)
        masks = []; T_list = []; kers = []; atoms_list = []; ok = True
        for j in range(b):
            M_h = [syn(rx) for rx in H_rows[j]]
            if j >= b - 2:
                M_all = M_pool + M_h
                R = span(M_all); ker_j = kernel(M_all)
            else:
                R = S_pool.copy(); ker_j = list(pool_ker)
                for l_i, sv in enumerate(M_h):
                    uk = add(R, sv, 1 << (len(pool) + l_i))
                    if uk is not None: ker_j.append(uk)
            m = solve(R, syn(X[j]))
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue

        L_zs = span(zs)
        extra = [v for v in perp([d for x in T_list[:-2] for d in hcol(x)], 75) if add(L_zs, v, 0) is None]
        if len(extra) < n_lin + n_hash + 15:
            continue
        K3, K4 = kers[3], kers[4]
        if len(K3) < 15 * n_lin or len(K4) < 15 * n_lin:
            continue
        free3_all = [unfold75(mul(u, atoms_list[3])) for u in K3]
        free4_all = [unfold75(mul(u, atoms_list[4])) for u in K4]

        hit_pair = None
        for _lt in range(lin_tries if n_lin > 0 else 1):
            if n_lin > 0:
                S_w = {}; ws = []
                while len(ws) < n_lin:
                    w_d = mul(rng.getrandbits(len(extra)), extra)
                    if add(S_w, w_d, 1) is None: ws.append(w_d)
                def syn_w(rx): return sum(mul(w_d, rx) << (15 * i) for i, w_d in enumerate(ws))
                M3 = [syn_w(fr) for fr in free3_all]
                M4 = [syn_w(fr) for fr in free4_all]
                u3 = solve(span(M3), syn_w(T_list[3]))
                if u3 is None: continue
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                K3_sub = kernel(M3); K4_sub = kernel(M4)
                T3_cur = unfold75(mat75(T_list[3]) ^ mul(mul(u3, K3), atoms_list[3]))
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                K3_use = [mul(v, K3) for v in K3_sub[:max_k]]
                K4_use = [mul(v, K4) for v in K4_sub[:max_k]]
                extra_cur = [v for v in extra if add(S_w.copy(), v, 0) is None]
            else:
                u3 = u4 = 0
                T3_cur, T4_cur = T_list[3], T_list[4]
                K3_use = K3[:max_k]; K4_use = K4[:max_k]
                extra_cur = extra
            if len(extra_cur) > 26:
                extra_cur = extra_cur[:26]
            if len(extra_cur) < 15 + n_hash: continue
            f3_cur = [unfold75(mul(u, atoms_list[3])) for u in K3_use]
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            hm = call_hash_meet_v2(T3_cur, f3_cur, T4_cur, f4_cur, extra_cur, 15, n_hash)
            if hm is not None:
                ax, ay = hm
                dm3 = (mul(u3, K3) if n_lin else 0) ^ mul(ax, K3_use)
                dm4 = (mul(u4, K4) if n_lin else 0) ^ mul(ay, K4_use)
                hit_pair = (dm3, dm4)
                break
        if hit_pair is None: continue
        dm3, dm4 = hit_pair
        masks[3] ^= dm3; masks[4] ^= dm4
        T_list[3] = unfold75(mat75(T_list[3]) ^ mul(dm3, atoms_list[3]))
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        rows = [sum(x[i] << (15 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 15 * b)
        if len(phi) < target_rows: continue
        phi = phi[:target_rows]
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                val ^= (P_par[h_i] if h_i < len(pool) else H_par[j][h_i - len(pool)]) << j
        raw = expand(rows, phi, 15, b, rng)
        if raw is None: continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], phi, 15, b, V, val, rng, 500)
        if cur:
            return cur, masks, moves, it
    return None

def solve_b6_2low_v2(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=60, lin_tries=20, max_k=14):
    """Upgraded b=6, n=13 (2 low cols killed!) solver supporting n_hash in {1,2,3} -> b6_34_2low (7 rows) & b6_35_2low (5 rows)!"""
    assert n_common + n_lin + n_hash == target_rows
    b = 6
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]

    for it in range(effort):
        # Pick 2 independent low directions vs=[v0, v1]
        v0 = rng.getrandbits(15); v1 = rng.getrandbits(15)
        if not v0 or not v1 or v0 == v1: continue
        vs = [v0, v1]
        B = perp(vs, 15); n_c = len(B)
        if n_c != 13: continue
        S_B = span(B)
        zs = [rng.getrandbits(75) for _ in range(n_common)]
        def syn(rx):
            # 2 low cols (2 * 75 = 150 bits) + n_common rows (13 bits each)
            hc = hcol(rx)
            val = mul(v0, hc) | (mul(v1, hc) << 75)
            sh = 150
            for z in zs:
                r15 = mul(z, rx)
                # Project r15 onto B? Actually syn only needs r15 mod span(vs) -> just take full 13-bit proj or 15-bit!
                # Since low cols already zeroed, r15 is guaranteed in span(B), so full 15-bit r15 has rank 13!
                val |= r15 << sh
                sh += 15
            return val

        M_pool = [syn(rx) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)
        masks = []; T_list = []; kers = []; atoms_list = []; ok = True
        for j in range(b):
            M_h = [syn(rx) for rx in H_rows[j]]
            if j >= b - 2:
                M_all = M_pool + M_h
                R = span(M_all); ker_j = kernel(M_all)
            else:
                R = S_pool.copy(); ker_j = list(pool_ker)
                for l_i, sv in enumerate(M_h):
                    uk = add(R, sv, 1 << (len(pool) + l_i))
                    if uk is not None: ker_j.append(uk)
            m = solve(R, syn(X[j]))
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue

        # Left nullspace of first 4 outputs (projected onto n_c=13 cols -> at most 52 cols -> >= 23 extra rows!)
        L_zs = span(zs)
        cols4 = []
        for x in T_list[:-2]:
            rows13 = [solve(S_B, r) for r in x]
            for c in range(13):
                cols4.append(sum(((r >> c) & 1) << h for h, r in enumerate(rows13)))
        extra = [v for v in perp(cols4, 75) if add(L_zs, v, 0) is None]
        if len(extra) < n_lin + n_hash + 13:
            continue
        K4, K5 = kers[4], kers[5]
        if len(K4) < 13 * n_lin or len(K5) < 13 * n_lin:
            continue
        free4_all = [unfold75(mul(u, atoms_list[4])) for u in K4]
        free5_all = [unfold75(mul(u, atoms_list[5])) for u in K5]

        hit_pair = None
        for _lt in range(lin_tries if n_lin > 0 else 1):
            if n_lin > 0:
                S_w = {}; ws = []
                while len(ws) < n_lin:
                    w_d = mul(rng.getrandbits(len(extra)), extra)
                    if add(S_w, w_d, 1) is None: ws.append(w_d)
                def syn_w(rx): return sum(mul(w_d, rx) << (15 * i) for i, w_d in enumerate(ws))
                M4 = [syn_w(fr) for fr in free4_all]
                M5 = [syn_w(fr) for fr in free5_all]
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                u5 = solve(span(M5), syn_w(T_list[5]))
                if u5 is None: continue
                K4_sub = kernel(M4); K5_sub = kernel(M5)
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
                K4_use = [mul(v, K4) for v in K4_sub[:max_k]]
                K5_use = [mul(v, K5) for v in K5_sub[:max_k]]
                extra_cur = [v for v in extra if add(S_w.copy(), v, 0) is None]
            else:
                u4 = u5 = 0
                T4_cur, T5_cur = T_list[4], T_list[5]
                K4_use = K4[:max_k]; K5_use = K5[:max_k]
                extra_cur = extra
            if len(extra_cur) > 26: extra_cur = extra_cur[:26]
            if len(extra_cur) < 13 + n_hash: continue
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_hash_meet_v2(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, 13, n_hash, S_B)
            if hm is not None:
                ax, ay = hm
                dm4 = (mul(u4, K4) if n_lin else 0) ^ mul(ax, K4_use)
                dm5 = (mul(u5, K5) if n_lin else 0) ^ mul(ay, K5_use)
                hit_pair = (dm4, dm5)
                break
        if hit_pair is None: continue
        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        T_list[5] = unfold75(mat75(T_list[5]) ^ mul(dm5, atoms_list[5]))
        rows = [sum(solve(S_B, x[i]) << (13 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 13 * b)
        # Need dim(phi) >= 3 + target_rows (78 - (75 - target_rows))!
        need_phi = 3 + target_rows
        if len(phi) < need_phi: continue
        phi = phi[:need_phi]
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                val ^= (P_par[h_i] if h_i < len(pool) else H_par[j][h_i - len(pool)]) << j
        raw = expand(rows, phi, 13, b, rng)
        if raw is None: continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], phi, 13, b, V, val, rng, 500)
        if cur:
            return [(mul(y, B), mul(z, B), h, g, s) for y, z, h, g, s in cur], masks, moves, it
    return None

def solve_b6_1low_v2(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=60, lin_tries=20, max_k=14):
    """Upgraded b=6, n=14 (1 low col killed!) for Block 1 (target_rows=1 -> 37!) or Block 2 (target_rows=3 -> 36!)."""
    assert n_common + n_lin + n_hash == target_rows
    b = 6
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    for it in range(effort):
        v0 = rng.getrandbits(15)
        if not v0: continue
        B = perp([v0], 15); S_B = span(B)
        zs = [rng.getrandbits(75) for _ in range(n_common)]
        def syn(rx):
            val = mul(v0, hcol(rx))
            sh = 75
            for z in zs:
                val |= mul(z, rx) << sh; sh += 15
            return val
        M_pool = [syn(rx) for rx in P_rows]; S_pool = span(M_pool); pool_ker = kernel(M_pool)
        masks = []; T_list = []; kers = []; atoms_list = []; ok = True
        for j in range(b):
            M_h = [syn(rx) for rx in H_rows[j]]
            if j >= b - 2:
                M_all = M_pool + M_h; R = span(M_all); ker_j = kernel(M_all)
            else:
                R = S_pool.copy(); ker_j = list(pool_ker)
                for l_i, sv in enumerate(M_h):
                    uk = add(R, sv, 1 << (len(pool) + l_i))
                    if uk is not None: ker_j.append(uk)
            m = solve(R, syn(X[j]))
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue
        L_zs = span(zs)
        cols4 = []
        for x in T_list[:-2]:
            rows14 = [solve(S_B, r) for r in x]
            for c in range(14):
                cols4.append(sum(((r >> c) & 1) << h for h, r in enumerate(rows14)))
        extra = [v for v in perp(cols4, 75) if add(L_zs, v, 0) is None]
        if len(extra) < n_lin + n_hash + 14: continue
        K4, K5 = kers[4], kers[5]
        if len(K4) < 14 * n_lin or len(K5) < 14 * n_lin: continue
        free4_all = [unfold75(mul(u, atoms_list[4])) for u in K4]
        free5_all = [unfold75(mul(u, atoms_list[5])) for u in K5]
        hit_pair = None
        for _lt in range(lin_tries if n_lin > 0 else 1):
            if n_lin > 0:
                S_w = {}; ws = []
                while len(ws) < n_lin:
                    w_d = mul(rng.getrandbits(len(extra)), extra)
                    if add(S_w, w_d, 1) is None: ws.append(w_d)
                def syn_w(rx): return sum(mul(w_d, rx) << (15 * i) for i, w_d in enumerate(ws))
                M4 = [syn_w(fr) for fr in free4_all]; M5 = [syn_w(fr) for fr in free5_all]
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                u5 = solve(span(M5), syn_w(T_list[5]))
                if u5 is None: continue
                K4_sub = kernel(M4); K5_sub = kernel(M5)
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
                K4_use = [mul(v, K4) for v in K4_sub[:max_k]]
                K5_use = [mul(v, K5) for v in K5_sub[:max_k]]
                extra_cur = [v for v in extra if add(S_w.copy(), v, 0) is None]
            else:
                u4 = u5 = 0; T4_cur, T5_cur = T_list[4], T_list[5]
                K4_use = K4[:max_k]; K5_use = K5[:max_k]; extra_cur = extra
            if len(extra_cur) > 26: extra_cur = extra_cur[:26]
            if len(extra_cur) < 14 + n_hash: continue
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_hash_meet_v2(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, 14, n_hash, S_B)
            if hm is not None:
                ax, ay = hm
                hit_pair = ((mul(u4, K4) if n_lin else 0) ^ mul(ax, K4_use),
                            (mul(u5, K5) if n_lin else 0) ^ mul(ay, K5_use))
                break
        if hit_pair is None: continue
        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        T_list[5] = unfold75(mat75(T_list[5]) ^ mul(dm5, atoms_list[5]))
        rows = [sum(solve(S_B, x[i]) << (14 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 14 * b)
        need_phi = 9 + target_rows
        if len(phi) < need_phi: continue
        phi = phi[:need_phi]
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                val ^= (P_par[h_i] if h_i < len(pool) else H_par[j][h_i - len(pool)]) << j
        raw = expand(rows, phi, 14, b, rng)
        if raw is None: continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], phi, 14, b, V, val, rng, 500)
        if cur:
            return [(mul(y, B), mul(z, B), h, g, s) for y, z, h, g, s in cur], masks, moves, it
    return None

# Quick standalone test on the 6 highest-potential coded loaders: k=3, 8, 9, 12, 13, 14!
d = dict(np.load(WORK / "coded_best_mega" / "factor.npz"))
w_base = d["angle_words"].astype(np.int64)
tree = d["tree_edges"].astype(np.int64)
dead = deadmask(w_base, tree)
out_dir = WAVE2 / "coded_v2_probe"
out_dir.mkdir(exist_ok=True, parents=True)

for k in [3, 8, 14, 9, 2, 12, 13]:
    ts = time.time()
    w_orig = w_base.copy()
    forb = detect_forbidden_next_bits(w_orig, k)
    c0 = Cache()
    t0 = wordcols(w_orig[:, 5*k:5*k+5] ^ w_orig[:, 5*k-5:5*k])
    out, reach = basis(c0, t0)
    r = len(out)
    K, pure = c4kernel(t0, out, reach)
    rng0 = Random(88000 + 1009 * k)
    best_V = None; best_sc = None
    for _ in range(16384):
        Vc = mul(rng0.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w_orig, dead, k, reach, Vc, forb)
        ls = sorted(len(x) for x in hh)
        if r == 24:
            sc = (ls[-6], ls[-2], ls[-12], sum(ls[6:]))
        else:
            sc = (ls[-5], ls[-2], ls[-11], sum(ls[6:]))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_V = Vc
    V = best_V
    holes0 = paired_holes_for_V(w_orig, dead, k, reach, V, forb)
    lens0 = [len(x) for x in holes0]
    by_h = sorted(range(r), key=lambda i: (lens0[i], out[i]//7, out[i]))
    w = w_orig.copy(); targets = t0.copy()
    rng = Random(77001 + 7001 * k)
    cache = Narrow(V, Random(77 * k + 29))
    pool = []; prods = []; hows = []; failed = False
    print(f"\n=== V2 PROBE k={k:2d} r={r} holes={sorted(lens0)} ===", flush=True)

    for j in range(0, r, 6):
        sl = sorted(by_h[j:j+6], key=lambda i: (lens0[i], out[i]//7, out[i]))
        b = len(sl)
        X = [mixed(targets[out[i]])[:75] for i in sl]
        need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
        hh_sl = [holes0[i] for i in sl]
        caps = [len(pool) + len(h) for h in hh_sl]
        min_c, max_c = min(caps), max(caps)
        res = None; how = ""

        if j == 0:
            for att in range(30):
                t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                if t: res = t; how = "c4_38"; break
                if att >= 4:
                    a_s = rng.randrange(6); b_s = rng.randrange(6, 12)
                    by_h[a_s], by_h[b_s] = by_h[b_s], by_h[a_s]
                    sl = list(by_h[:6])
                    need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
        elif j == 6 and b == 6:
            # Try Block 1 -> 37 (1 low col + 1 hash row on last 2, requires min_c>=76 & caps[-2]>=90!)
            if min_c >= 76 and caps[-2] >= 90:
                res = solve_b6_1low_v2(X, need, pool, hh_sl, V, rng, 1, 0, 0, 1, effort=80, lin_tries=1, max_k=14)
                if res: how = "B1_37_1l0c1h"
            if res is None:
                t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 25)
                if t: res = t; how = "c4_38"
        elif b == 6:
            # Block 2 or Block 3!
            if j == 18:
                # Try 34 (2low + 7 rows: 2c+2l+3h or 1c+3l+3h)
                if min_c >= 176 and caps[-2] >= 202:
                    res = solve_b6_2low_v2(X, need, pool, hh_sl, V, rng, 7, 2, 2, 3, effort=80, lin_tries=25, max_k=14)
                    if res: how = "b6_34_2c2l3h"
                if res is None and min_c >= 176 and caps[-2] >= 200:
                    res = solve_b6_2low_v2(X, need, pool, hh_sl, V, rng, 5, 2, 2, 1, effort=40, lin_tries=20, max_k=14)
                    if res: how = "b6_35_2c2l1h"
                if res is None and min_c >= 163 and caps[-2] >= 189:
                    res = solve_b6_2low_v2(X, need, pool, hh_sl, V, rng, 5, 1, 2, 2, effort=40, lin_tries=30, max_k=14)
                    if res: how = "b6_35_1c2l2h"
                if res is None and min_c >= 152 and caps[-2] >= 175:
                    res = solve_b6_2low_v2(X, need, pool, hh_sl, V, rng, 5, 0, 2, 3, effort=40, lin_tries=80, max_k=14)
                    if res: how = "b6_35_0c2l3h"
            if res is None and min_c >= 115:
                res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "direct", effort=30)
                if res: how = "b6_36_dir"
            if res is None and min_c >= 101 and max_c >= 113:
                res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "last1", effort=40)
                if res: how = "b6_36_last1"
            if res is None and min_c >= 89 and caps[-2] >= 104:
                res = solve_b6_1low_v2(X, need, pool, hh_sl, V, rng, 3, 1, 1, 1, effort=40, lin_tries=25, max_k=14)
                if res: how = "b6_36_1c1l1h"
            if res is None:
                t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 25)
                if t: res = t; how = "c4_38"
        elif b == 5:
            # Try 30 (15 rows!) -> 31 (13 rows!) -> 32 (11 rows!)
            if min_c >= 180 and caps[-2] >= 195:
                res = solve_b5_v2(X, need, pool, hh_sl, V, rng, 15, 12, 1, 2, effort=80, lin_tries=20, max_k=14)
                if res: how = "b5_30_12c1l2h"
            if res is None and min_c >= 165 and caps[-2] >= 180:
                res = solve_b5_v2(X, need, pool, hh_sl, V, rng, 15, 11, 1, 3, effort=80, lin_tries=20, max_k=14)
                if res: how = "b5_30_11c1l3h"
            if res is None and min_c >= 165 and caps[-2] >= 170:
                res = solve_b5_v2(X, need, pool, hh_sl, V, rng, 13, 11, 0, 2, effort=120, lin_tries=1, max_k=14)
                if res: how = "b5_31_11c0l2h"
            if res is None and min_c >= 152 and caps[-2] >= 156:
                res = solve_b5_v2(X, need, pool, hh_sl, V, rng, 13, 10, 0, 3, effort=120, lin_tries=1, max_k=14)
                if res: how = "b5_31_10c0l3h"
            if res is None and min_c >= 150 and max_c >= 162:
                res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "last1", effort=35)
                if res: how = "b5_32_last1"
            if res is None:
                res = solve_b5_v2(X, need, pool, hh_sl, V, rng, 11, 8, 2, 1, effort=40, lin_tries=20, max_k=14)
                if res: how = "b5_32_8c2l1h"

        if res is None:
            failed = True; print(f"  FAILED at j={j} caps={caps}", flush=True); break
        terms_out, masks, moves, tr = res
        apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
        prods.append(len(terms_out)); hows.append(f"{how}[t={tr}]")

    if not failed:
        tmp = out_dir / f"angle_k_{k}.plan"
        ccx = cache.compile(targets, pool, tmp)
        diff = w != w_orig
        assert not np.any(diff & ~dead), "Modified LIVE cell!"
        dk_check = w[:, 5*k:5*k+5] ^ w[:, 5*k-5:5*k]
        ok_p = prove_plan_pure(tmp, dk_check)
        print(f"  >>> V2 k={k:2d}: CCX={ccx} prods={prods} hows={hows} prove={ok_p} ({time.time()-ts:.1f}s) <<<", flush=True)
