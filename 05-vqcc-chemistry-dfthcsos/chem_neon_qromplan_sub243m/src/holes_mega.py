# SPDX-License-Identifier: Apache-2.0
"""Mega C-4 Narrow(V) solver powered by fast_meet.dll (exact hash-table MITM):
  1. b5_31_hash2:  n=15, b=5, 11 common rows (165 bits) + 2 hash-MITM rows -> 31 products! (k=13, k=14)
  2. b5_32_lin2h1: n=15, b=5, 8 common rows (120 bits) + 2 linear rows on last 2 + 1 hash-MITM row -> 32 products! (k=10)
  3. b6_36_lin1h1: n=14, b=6, 1 low + 1 common row (89 bits) + 1 linear row on last 2 + 1 hash-MITM row -> 36 products! (k=10)
  4. b6_35_2low:   n=13, b=6, 2 low cols (150 bits) + 2 common rows (176 bits) + 2 linear + 1 hash-MITM -> 35 products! (k=8)
  5. b6_34_2low:   n=13, b=6, 2 low cols (150 bits) + 2 common rows (176 bits) + 2 linear + 2 hash-MITM -> 34 products! (k=8)
  6. b6_35_2low_1c:n=13, b=6, 2 low cols (150 bits) + 1 common row (163 bits) + 2 linear + 2 hash-MITM -> 35 products! (k=12)
"""
import json, os, sys, time
from ctypes import CDLL, POINTER, byref, c_int, c_uint32
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
os.chdir(SRC_DIR)
from holes_super import *

HASH_MEET_FN = None
def get_hash_meet():
    global HASH_MEET_FN
    if HASH_MEET_FN is None:
        if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
            os.add_dll_directory("C:/Strawberry/c/bin")
        lib = CDLL(str((SRC_DIR / ("fast_meet.dll" if os.name == "nt" else "fast_meet.so")).resolve()))
        fn = lib.hash_pairsearch
        fn.argtypes = [
            POINTER(c_uint32), POINTER(c_uint32), c_int,
            POINTER(c_uint32), POINTER(c_uint32), c_int,
            c_int, c_int, c_int,
            POINTER(c_int), POINTER(c_int),
        ]
        fn.restype = c_int
        HASH_MEET_FN = fn
    return HASH_MEET_FN


def proj_cols_to_extra(T_rows, extra, B_span=None, n_cols=15):
    """Project 75 x n_cols matrix (given as 75 ints of 15 bits) onto extra row directions (len d).
    If B_span is given (n_cols < 15), first project each row onto B_span (dim n_cols)."""
    if B_span is not None:
        rows_n = [solve(B_span, r) for r in T_rows]
    else:
        rows_n = T_rows
    # Compute n_cols column vectors (each a d-bit u32)
    cols_75 = [sum(((r >> c) & 1) << h for h, r in enumerate(rows_n)) for c in range(n_cols)]
    return [sum(((col & z).bit_count() & 1) << j for j, z in enumerate(extra)) for col in cols_75]


def call_hash_meet(T_x, free_x, T_y, free_y, extra, n_cols, missing, B_span=None):
    fn = get_hash_meet()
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
    hit = fn(cx0, cfx, len(free_x), cy0, cfy, len(free_y), n_cols, d, missing, byref(ax), byref(ay))
    if hit == 1:
        return ax.value, ay.value
    return None


def solve_b5_mega(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=120, lin_tries=12):
    """Unified b=5 (n=15) solver: n_common + n_lin (linear on last 2) + n_hash (hash MITM) == target_rows!"""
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
                R = span(M_all)
                ker_j = kernel(M_all)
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
                # Pick n_lin linearly independent directions from extra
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
                K3_use = [mul(v, K3) for v in K3_sub[:12]]
                K4_use = [mul(v, K4) for v in K4_sub[:12]]
                L_zw = span(zs + ws)
                extra_cur = [v for v in extra if add(L_zw, v, 0) is None]
                dm3_base = mul(u3, K3); dm4_base = mul(u4, K4)
            else:
                T3_cur, T4_cur = T_list[3], T_list[4]
                K3_use = K3[:12]; K4_use = K4[:12]
                extra_cur = extra
                dm3_base = 0; dm4_base = 0

            f3_cur = [unfold75(mul(u, atoms_list[3])) for u in K3_use]
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            hm = call_hash_meet(T3_cur, f3_cur, T4_cur, f4_cur, extra_cur, 15, n_hash, None)
            if hm is not None:
                ax, ay = hm
                dm3 = dm3_base ^ mul(ax, K3_use)
                dm4 = dm4_base ^ mul(ay, K4_use)
                hit_pair = (dm3, dm4)
                break
        if hit_pair is None:
            continue
        dm3, dm4 = hit_pair
        masks[3] ^= dm3; masks[4] ^= dm4
        T_list[3] = unfold75(mat75(T_list[3]) ^ mul(dm3, atoms_list[3]))
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))

        rows = [sum(x[l] << (15 * i) for i, x in enumerate(T_list)) for l in range(75)]
        rows.append(mul(V & HB, rows))
        null = perp(rows, 75)
        if len(null) < target_rows:
            continue
        phi = null[:target_rows]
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


def solve_b6_2low_mega(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=40, lin_tries=40):
    """b=6, n=13 (2 low-col kills -> N=78)!
      - target_rows=5 (rank 70 -> |phi|=8)  -> 35 products!
      - target_rows=6 (rank 69? No, |phi|=9 -> odd 69 -> 35; target_rows=7 -> |phi|=10 -> 34 products!)
      Wait: 75 independent rows - target_rows = rank!
      |phi| = 78 - (75 - target_rows) = 3 + target_rows!
      - target_rows=5 -> |phi|=8  -> (78 - 8)/2 = 35 products!
      - target_rows=7 -> |phi|=10 -> (78 - 10)/2 = 34 products!
    """
    assert n_common + n_lin + n_hash == target_rows
    b = 6
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    need_phi = 3 + target_rows
    for it in range(effort):
        m_lbl = [rng.randint(1, 3) for _ in range(15)]
        vs = [sum(((x >> j) & 1) << i for i, x in enumerate(m_lbl)) for j in range(2)]
        B = perp(vs, 15)
        if len(B) != 13: continue
        S_B = span(B)
        zs = [rng.getrandbits(75) for _ in range(n_common)]

        def syn(rx):
            c = 0
            for v in vs:
                lv = 0
                for h_i, r_i in enumerate(rx):
                    if (r_i & v).bit_count() & 1: lv |= 1 << h_i
                c = (c << 75) ^ lv
            for z in zs:
                c = (c << 15) ^ mul(z, rx)
            return c

        M_pool = [syn(rx) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)
        masks = []; T_list = []; kers = []; atoms_list = []; ok = True
        for j in range(b):
            M_h = [syn(rx) for rx in H_rows[j]]
            if j >= b - 2:
                M_all = M_pool + M_h
                R = span(M_all)
                ker_j = kernel(M_all)
            else:
                R = S_pool.copy(); ker_j = list(pool_ker)
                for l_i, sv in enumerate(M_h):
                    uk = add(R, sv, 1 << (len(pool) + l_i))
                    if uk is not None: ker_j.append(uk)
            rhs_j = 0
            for v in vs: rhs_j = (rhs_j << 75) ^ mul(v, rhs0[j])
            for z in zs: rhs_j = (rhs_j << 15) ^ mul(z, X[j])
            m = solve(R, rhs_j)
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue

        # Project T_list[0..3] onto B (13 cols each -> 52 cols total)
        cols03 = []
        for x in T_list[:-2]:
            rn = [solve(S_B, r) for r in x]
            for c in range(13):
                cols03.append(sum(((r >> c) & 1) << h for h, r in enumerate(rn)))
        L_zs = span(zs)
        extra = [v for v in perp(cols03, 75) if add(L_zs, v, 0) is None]
        if len(extra) < n_lin + n_hash + 13:
            continue

        K4, K5 = kers[4], kers[5]
        if len(K4) < 13 * n_lin or len(K5) < 13 * n_lin:
            continue
        f4_all = [unfold75(mul(u, atoms_list[4])) for u in K4]
        f5_all = [unfold75(mul(u, atoms_list[5])) for u in K5]

        hit_pair = None
        for _lt in range(lin_tries if n_lin > 0 else 1):
            if n_lin > 0:
                S_w = {}; ws = []
                while len(ws) < n_lin:
                    w_d = mul(rng.getrandbits(len(extra)), extra)
                    if add(S_w, w_d, 1) is None: ws.append(w_d)
                def syn_w(rx): return sum(solve(S_B, mul(w_d, rx)) << (13 * i) for i, w_d in enumerate(ws))
                M4 = [syn_w(fr) for fr in f4_all]
                M5 = [syn_w(fr) for fr in f5_all]
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                u5 = solve(span(M5), syn_w(T_list[5]))
                if u5 is None: continue
                K4_sub = kernel(M4); K5_sub = kernel(M5)
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
                K4_use = [mul(v, K4) for v in K4_sub[:12]]
                K5_use = [mul(v, K5) for v in K5_sub[:12]]
                L_zw = span(zs + ws)
                extra_cur = [v for v in extra if add(L_zw, v, 0) is None]
                dm4_base = mul(u4, K4); dm5_base = mul(u5, K5)
            else:
                T4_cur, T5_cur = T_list[4], T_list[5]
                K4_use = K4[:12]; K5_use = K5[:12]
                extra_cur = extra; dm4_base = 0; dm5_base = 0

            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_hash_meet(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, 13, n_hash, S_B)
            if hm is not None:
                ax, ay = hm
                hit_pair = (dm4_base ^ mul(ax, K4_use), dm5_base ^ mul(ay, K5_use))
                break
        if hit_pair is None:
            continue
        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        T_list[5] = unfold75(mat75(T_list[5]) ^ mul(dm5, atoms_list[5]))

        rows = [sum(solve(S_B, x[i]) << (13 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 13 * b)
        if len(phi) < need_phi:
            continue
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


def solve_b6_1low_lin1h1(X, need, pool, holes_sl, V, rng, effort=40, lin_tries=20):
    """b=6, n=14: 1 low + 1 common row (89 bits) + 1 linear row + 1 hash-MITM row -> |phi|=12 -> 36 products!"""
    b = 6
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    for it in range(effort):
        v = AL if (it % 4 == 0) else (AL ^ (rng.getrandbits(15) & rng.getrandbits(15)))
        B = perp([v], 15)
        if len(B) != 14: continue
        S_B = span(B)
        z0 = rng.getrandbits(75)
        def syn(rx):
            lv = 0
            for h_i, r_i in enumerate(rx):
                if (r_i & v).bit_count() & 1: lv |= 1 << h_i
            return (lv << 15) ^ mul(z0, rx)
        M_pool = [syn(rx) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)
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
            m = solve(R, (mul(v, rhs0[j]) << 15) ^ mul(z0, X[j]))
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue

        cols03 = []
        for x in T_list[:-2]:
            rn = [solve(S_B, r) for r in x]
            for c in range(14):
                cols03.append(sum(((r >> c) & 1) << h for h, r in enumerate(rn)))
        L_zs = span([z0])
        extra = [u for u in perp(cols03, 75) if add(L_zs, u, 0) is None]
        K4, K5 = kers[4], kers[5]
        if len(K4) < 14 or len(K5) < 14 or len(extra) < 16:
            continue
        f4_all = [unfold75(mul(u, atoms_list[4])) for u in K4]
        f5_all = [unfold75(mul(u, atoms_list[5])) for u in K5]

        hit_pair = None
        for _lt in range(lin_tries):
            w_d = mul(rng.getrandbits(len(extra)), extra)
            if not w_d: continue
            def syn_w(rx): return solve(S_B, mul(w_d, rx))
            M4 = [syn_w(fr) for fr in f4_all]; M5 = [syn_w(fr) for fr in f5_all]
            u4 = solve(span(M4), syn_w(T_list[4]))
            if u4 is None: continue
            u5 = solve(span(M5), syn_w(T_list[5]))
            if u5 is None: continue
            K4_use = [mul(u, K4) for u in kernel(M4)[:12]]
            K5_use = [mul(u, K5) for u in kernel(M5)[:12]]
            T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
            T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
            L_zw = span([z0, w_d])
            extra_cur = [u for u in extra if add(L_zw, u, 0) is None]
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_hash_meet(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, 14, 1, S_B)
            if hm is not None:
                ax, ay = hm
                hit_pair = (mul(u4, K4) ^ mul(ax, K4_use), mul(u5, K5) ^ mul(ay, K5_use))
                break
        if hit_pair is None: continue
        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        T_list[5] = unfold75(mat75(T_list[5]) ^ mul(dm5, atoms_list[5]))
        rows = [sum(solve(S_B, x[i]) << (14 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 14 * b)
        if len(phi) < 12: continue
        phi = phi[:12]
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


def test_mega(npz_path, ks, out_dir=None, seed=303):
    d = dict(np.load(npz_path))
    w_base = d["angle_words"].astype(np.int64)
    tree = d["tree_edges"].astype(np.int64)
    dead = deadmask(w_base, tree)
    if out_dir:
        out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True, parents=True)

    for k in ks:
        t_start = time.time()
        w_orig = w_base.copy()
        forb = detect_forbidden_next_bits(w_orig, k)
        c0 = Cache()
        t0 = wordcols(w_orig[:, k*5:k*5+5] ^ w_orig[:, k*5-5:k*5])
        out, reach = basis(c0, t0)
        r = len(out)
        K, pure = c4kernel(t0, out, reach)
        rng0 = Random(seed + 1009 * k)
        best_V = None; best_sc = None
        for _ in range(2048):
            Vc = mul(rng0.getrandbits(len(K)), K)
            if not (Vc >> 75): continue
            hh = paired_holes_for_V(w_orig, dead, k, reach, Vc, forb)
            ls = sorted(len(x) for x in hh)
            sc = (ls[-5], ls[-2], sum(ls[6:])) if r == 23 else (ls[-6], ls[-2], sum(ls[6:]))
            if best_sc is None or sc > best_sc:
                best_sc = sc; best_V = Vc
        V = best_V
        holes0 = paired_holes_for_V(w_orig, dead, k, reach, V, forb)
        lens0 = [len(x) for x in holes0]
        by_h = sorted(range(r), key=lambda i: (lens0[i], out[i]//7, out[i]))
        print(f"\n=== MEGA k={k:2d} r={r} holes={sorted(lens0)} ===", flush=True)

        # Build ordering tailored to k!
        if k == 10:
            # Block 2 gets [16,16,20,20,44,44] -> 36 via lin1h1; Block 3 gets [16,16,20,44,44] -> 32 via lin2h1!
            idx = by_h[:6] + by_h[6:12] + [by_h[12], by_h[13], by_h[15], by_h[16], by_h[19], by_h[20]] + [by_h[14], by_h[17], by_h[18], by_h[21], by_h[22]]
        else:
            idx = list(by_h)

        w = w_orig.copy(); targets = t0.copy()
        rng = Random(seed + 7001 * k)
        cache = Narrow(V, Random(77 * k + 19))
        pool = []; prods = []; hows = []; failed = False

        for j in range(0, r, 6):
            sl = sorted(idx[j:j+6], key=lambda i: (lens0[i], out[i]//7, out[i]))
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
                        idx[a_s], idx[b_s] = idx[b_s], idx[a_s]
                        sl = list(idx[:6])
                        need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
            elif b == 6:
                # Try 34 (2low) -> 35 (2low) -> 36 (dir / last1 / lin1h1) -> 37 -> 38!
                if min_c >= 176 and caps[-2] >= 200:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 7, 2, 2, 3, effort=1) if False else None
                    # target_rows=5 -> 35 products (2 common + 2 lin + 1 hash)
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 2, 2, 1, effort=25, lin_tries=15)
                    if res: how = "b6_35_2low_2c"
                if res is None and min_c >= 163 and caps[-2] >= 188:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 1, 2, 2, effort=25, lin_tries=80)
                    if res: how = "b6_35_2low_1c"
                if res is None and min_c >= 115:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "direct", effort=30)
                    if res: how = "b6_36_dir"
                if res is None and min_c >= 101 and max_c >= 113:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "last1", effort=45)
                    if res: how = "b6_36_last1"
                if res is None and min_c >= 89 and caps[-2] >= 104:
                    res = solve_b6_1low_lin1h1(X, need, pool, hh_sl, V, rng, effort=30, lin_tries=25)
                    if res: how = "b6_36_lin1h1"
                if res is None and min_c >= 89:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 1, "direct", effort=35)
                    if res: how = "b6_37_dir"
                if res is None:
                    t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 20)
                    if t: res = t; how = "c4_38"
            elif b == 5:
                # Try 31 (dir / last1 / hash2) -> 32 (dir / last1 / lin2h1) -> 33!
                if min_c >= 195:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "direct", effort=30)
                    if res: how = "b5_31_dir"
                if res is None and min_c >= 180 and max_c >= 193:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "last1", effort=40)
                    if res: how = "b5_31_last1"
                if res is None and min_c >= 165 and caps[-2] >= 170:
                    eff = 250 if caps[-2] >= 174 else 2500
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 13, 11, 0, 2, effort=eff, lin_tries=1)
                    if res: how = "b5_31_hash2"
                if res is None and min_c >= 165:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "direct", effort=30)
                    if res: how = "b5_32_dir"
                if res is None and min_c >= 150 and max_c >= 162:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "last1", effort=35)
                    if res: how = "b5_32_last1"
                if res is None and min_c >= 120 and caps[-2] >= 152:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 11, 8, 2, 1, effort=35, lin_tries=15)
                    if res: how = "b5_32_lin2h1"
                if res is None and min_c >= 135:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "direct", effort=30)
                    if res: how = "b5_33_dir"

            if res is None:
                failed = True; print(f"  FAILED at j={j} caps={caps}", flush=True); break
            terms_out, masks, moves, tr = res
            apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
            prods.append(len(terms_out)); hows.append(f"{how}[t={tr}]")

        if not failed:
            tmp = (out_dir or Path(".")) / f"_mega_k_{k}.plan"
            ccx = cache.compile(targets, pool, tmp)
            diff = w != w_orig
            assert not np.any(diff & ~dead), "Modified LIVE cell!"
            print(f"  >>> MEGA k={k:2d}: CCX={ccx} prods={prods} hows={hows} edits={int(diff.sum())} ({time.time()-t_start:.1f}s) <<<", flush=True)


if __name__ == "__main__":
    npz_path = sys.argv[1]
    out_dir = sys.argv[2]
    ks = list(map(int, sys.argv[3:]))
    test_mega(npz_path, ks, out_dir)
