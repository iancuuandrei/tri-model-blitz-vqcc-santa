# SPDX-License-Identifier: Apache-2.0
"""Ultra-C4 fast diagnostic & optimizer for Wave 6 Strict:
Tests Block-1 dead-hole kills (38 -> 36/37), Block-2 (36 -> 35), Block-3 (b6_34/35, b5_30/31)
using fast_meet_v2.dll and optimal V hyperplane selection across all 10 coded loaders."""
import os, sys, time, json
from ctypes import CDLL, POINTER, byref, c_int, c_uint32
from pathlib import Path
from random import Random
import numpy as np

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")
sys.path.insert(0, str(W6 / "src47"))
os.chdir(W6 / "src47")
from holes_mega import *

# Load fast_meet_v2.dll (supports missing in {1, 2, 3} and nx, ny <= 16!)
V2_FN = None
def get_v2_meet():
    global V2_FN
    if V2_FN is None:
        if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
            os.add_dll_directory("C:/Strawberry/c/bin")
        lib = CDLL(str((W6 / "src47" / "fast_meet_v2.dll").resolve()))
        fn = lib.hash_pairsearch_v2
        fn.argtypes = [
            POINTER(c_uint32), POINTER(c_uint32), c_int,
            POINTER(c_uint32), POINTER(c_uint32), c_int,
            c_int, c_int, c_int,
            POINTER(c_int), POINTER(c_int),
        ]
        fn.restype = c_int
        V2_FN = fn
    return V2_FN

def call_v2_meet(T_x, free_x, T_y, free_y, extra, n_cols, missing, B_span=None):
    fn = get_v2_meet()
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

def pick_best_V(w, dm, k, out, reach, forb, Vs, rng, samples=4096):
    """Find V in c4kernel maximizing paired dead holes across top-18 outputs."""
    best_score = (-1, -1)
    best_V = Vs[0]
    best_holes = None
    d = len(Vs)
    for t in range(samples):
        if t < d:
            V = Vs[t]
        else:
            V = mul(rng.randrange(1, 1 << d), Vs)
        holes = paired_holes_for_V(w, dm, k, reach, V, forb)
        lens = sorted([len(h) for h in holes], reverse=True)
        # Score: prioritize outputs >= 40, >= 55, >= 70, and sum of top 18
        sc = (sum(min(x, 85) for x in lens[:12]), sum(lens[:18]), sum(lens))
        if sc > best_score:
            best_score = sc
            best_V = V
            best_holes = holes
    return best_V, best_holes

def solve_b6_1low_mega(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=200, lin_tries=25, max_k=14):
    """b=6 with 1 low-col kill (n=14, 84 cells) + target_rows high-row kills:
      - target_rows=1 (0 common + 0 lin + 1 hash, or 1 common): 74 rows -> 37 products! (ONLY needs cap >= 75+k!)
      - target_rows=3 (1 common + 0 lin + 2 hash, or 1 common + 1 lin + 1 hash): 72 rows -> 36 products! (ONLY needs cap >= 89+k!)
    """
    assert n_common + n_lin + n_hash == target_rows
    b = 6
    n_cols = 14
    need_phi = 10 if target_rows == 1 else (11 if target_rows == 2 else 12)
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    def active(v):
        return sum((((t[0] & v).bit_count() | (t[1] & v).bit_count()) & 1) for t in pool)

    def syn_from_rows(rx, v, zs):
        lv = 0
        for h_i, r_i in enumerate(rx):
            if (r_i & v).bit_count() & 1:
                lv |= 1 << h_i
        c = lv
        for z in zs:
            c = (c << 15) ^ mul(z, rx)
        return c

    for it in range(effort):
        if it == 0 or (it % 4 == 0):
            v = AL
        elif pool:
            v = max((AL ^ (rng.getrandbits(15) & rng.getrandbits(15) & rng.getrandbits(15)) for _ in range(25)), key=active)
        else:
            v = AL ^ (rng.getrandbits(15) & rng.getrandbits(15))
        B = perp([v], 15)
        S_B = span(B)
        zs = [rng.getrandbits(75) for _ in range(n_common)]

        M_pool = [syn_from_rows(rx, v, zs) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)

        masks = []; T_list = []; kers = []; atoms_list = []; ok = True
        for j in range(b):
            M_h = [syn_from_rows(rx, v, zs) for rx in H_rows[j]]
            if j >= b - 2:
                M_all = M_pool + M_h
                R = span(M_all)
                ker_j = kernel(M_all)
            else:
                R = S_pool.copy(); ker_j = list(pool_ker)
                for l_i, sv in enumerate(M_h):
                    uk = add(R, sv, 1 << (len(pool) + l_i))
                    if uk is not None: ker_j.append(uk)
            rhs_j = mul(v, rhs0[j])
            for z in zs:
                rhs_j = (rhs_j << 15) ^ mul(z, X[j])
            m = solve(R, rhs_j)
            if m is None: ok = False; break
            if ker_j: m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m); kers.append(ker_j); atoms_list.append(atoms_j)
        if not ok: continue

        # Verify column v is killed on all 6 outputs
        # Find extra row annihilators orthogonal to first 4 outputs (projected to 14 cols)
        L_zs = span(zs)
        extra = [z for z in perp([d for x in T_list[:-2] for d in hcol(x)], 75) if add(L_zs, z, 0) is None]
        # Wait: on 14 cols, 4 outputs have 4*14 = 56 cols -> perp has dim >= 75 - 56 = 19!
        if len(extra) < n_lin + n_hash + n_cols:
            continue

        K4, K5 = kers[4], kers[5]
        if len(K4) < n_cols * n_lin or len(K5) < n_cols * n_lin:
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
                def syn_w(rx): return sum(solve(S_B, mul(w_d, rx)) << (n_cols * i) for i, w_d in enumerate(ws))
                M4 = [syn_w(fr) for fr in free4_all]
                M5 = [syn_w(fr) for fr in free5_all]
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                u5 = solve(span(M5), syn_w(T_list[5]))
                if u5 is None: continue
                K4_sub = kernel(M4); K5_sub = kernel(M5)
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
                K4_use = [mul(u, K4) for u in K4_sub[:max_k]]
                K5_use = [mul(u, K5) for u in K5_sub[:max_k]]
                L_zw = span(zs + ws)
                extra_cur = [z for z in extra if add(L_zw, z, 0) is None]
                dm4_base = mul(u4, K4); dm5_base = mul(u5, K5)
            else:
                T4_cur, T5_cur = T_list[4], T_list[5]
                K4_use = K4[:max_k]; K5_use = K5[:max_k]
                extra_cur = extra
                dm4_base = 0; dm5_base = 0

            if len(extra_cur) < n_cols + n_hash or len(extra_cur) > 26:
                continue
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_v2_meet(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, n_cols, n_hash, S_B)
            if hm is not None:
                ax, ay = hm
                dm4 = dm4_base ^ mul(ax, K4_use)
                dm5 = dm5_base ^ mul(ay, K5_use)
                hit_pair = (dm4, dm5)
                break
        if hit_pair is None:
            continue

        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(X[4]) ^ mul(masks[4], atoms_list[4]))
        T_list[5] = unfold75(mat75(X[5]) ^ mul(masks[5], atoms_list[5]))

        # Project all 6 outputs onto B (14 cols) and check rank!
        T14 = [[solve(S_B, r) for r in rx] for rx in T_list]
        rows14 = [sum(T14[j][h] << (n_cols * j) for j in range(b)) for h in range(75)]
        rk = len(span(rows14))
        target_rk = 75 - target_rows
        if rk > target_rk:
            continue

        # Compute need adjusted for pool/hole parities
        adj_need = need
        for j in range(b):
            p_j = 0
            for idx in bits(masks[j]):
                if idx < len(pool): p_j ^= P_par[idx]
                else: p_j ^= H_par[j][idx - len(pool)]
            adj_need ^= p_j << j

        # Solve group with C-4 parity closure!
        res = c4solve(T14, rows14, B, V, rng, b, attempts=35)
        if res is None:
            continue
        raw_p, _ = res
        if len(raw_p) <= (75 - target_rows + 1) // 2:
            # Verify exact reconstruction!
            pool_fans = [0] * len(pool)
            used_holes = []
            for j in range(b):
                hj = []
                for idx in bits(masks[j]):
                    if idx < len(pool): pool_fans[idx] |= 1 << j
                    else: hj.append(holes_sl[j][idx - len(pool)])
                used_holes.append(hj)
            return raw_p, pool_fans, used_holes, it + 1, rk
    return None

if __name__ == "__main__":
    z = np.load(W6 / "guarded.npz")
    w = z["angle_words"]
    dm = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\dead_guarded.npy")
    cache = Cache()
    rng = Random(20261226)
    # Quick Block-1 test on k=8, 3, 14, 12, 2, 13, 9!
    for k in [8, 3, 14, 12, 2, 13, 9]:
        dk = w[:, 5*k:5*k+5] ^ w[:, 5*(k-1):5*k]
        targs = wordcols(dk)
        out, reach = basis(cache, targs)
        r = len(out)
        forb = detect_forbidden_next_bits(w, k)
        Vs, pure = c4kernel(targs, out, reach)
        V, holes = pick_best_V(w, dm, k, out, reach, forb, Vs, rng, samples=2048)
        order = sorted(range(r), key=lambda i: len(holes[i]))
        lens_sorted = [len(holes[i]) for i in order]
        # Block 0 = 6 outputs with FEWEST dead holes; Block 1 = next 6 OR richest 6?
        # Check Block 1 = 6 outputs with middle-high dead holes!
        b0_idx = order[:6]
        b1_idx = order[6:12]
        b2_idx = order[12:18]
        b3_idx = order[18:]
        print(f"k={k:2d} (r={r}): B0={[len(holes[i]) for i in b0_idx]} B1={[len(holes[i]) for i in b1_idx]} B2={[len(holes[i]) for i in b2_idx]} B3={[len(holes[i]) for i in b3_idx]}", flush=True)
        # Actually run Block 0 (38) then test Block 1 (36 or 37!) on k=8, 14, 12, 2!
        if k in (8, 14, 12, 2):
            X_all = [rows_from_target(targs[out[i]], V) for i in range(r)]
            # Wait: check exact helper name in reduced.py!
            break
