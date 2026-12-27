# SPDX-License-Identifier: Apache-2.0
"""Unified C-4 Narrow(V) multi-block super-optimizer with paired dead holes.
Upgrades reduced.py + holes.py + lastblock.py + meet.cc:
  1. Uses paired same-column dead holes on ALL blocks (Block 1, Block 2, Block 3),
     preserving the C-4 hyperplane parity V automatically.
  2. Automatically computes forbidden_next_bits from delta_{k+1} relations so
     k=4, 6, 10 (before uncoded 3|8 slots) and k=14 (last slot) unlock ALL dead bits.
  3. Selects V in c4kernel to maximize paired dead hole capacity.
  4. Optimizes output-to-block assignment so Block 1 (j=6) hits 36 or 37 products
     (instead of 38!), Block 2 (j=12) hits 36 products, and Block 3 hits:
       - b=6: 36 (direct / last1 / meet2) or 37
       - b=5: 31 (12+last1 or 11+meet2) or 32 (11 / 10+last1 / 9+meet2) or 33
       - b=4: 25 (n=13 + 2 cross-out) or 26 (n=13) or 28 (n=14)
"""
import json, os, sys, time
from ctypes import CDLL, byref, c_int, c_uint32
from functools import reduce
from operator import xor
from pathlib import Path
from random import Random
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from reduced import *

MEET_FN = None
def get_meet():
    global MEET_FN
    if MEET_FN is None:
        if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
            os.add_dll_directory("C:/Strawberry/c/bin")
        lib = CDLL(str((SRC_DIR / ("meet.dll" if os.name == "nt" else "meet.so")).resolve()))
        MEET_FN = lib.pairsearch
    return MEET_FN


def mat75(x):
    return sum(u << (15 * i) for i, u in enumerate(x))


def unfold75(m):
    return [(m >> (15 * i)) & 32767 for i in range(75)]


def paired_holes_for_V(w, dead, k, reach, V, forbidden_bits):
    """Exact paired dead hole atoms for each basis output i in 0..r-1."""
    support = sum(65535 << (16 * (i + 1)) for i in bits(V)) ^ (65535 if V.bit_count() & 1 else 0)
    heldout = support & sum(7 << (16 * i) for i in range(77))
    holes = []
    for f in reach:
        if any((q % 7) in forbidden_bits for q in bits(f)):
            holes.append([])
            continue
        elig = ALL
        for q in bits(f):
            elig &= pack(dead[:, k * 5 + q // 7])
        cols = [(t,) for t in bits(elig & ~heldout)]
        for l in range(3):
            B = [t for t in bits(elig & heldout) if t % 16 == l]
            cols.extend((B[0], t) for t in B[1:])
        holes.append(cols)
    return holes


def cell_atom_rows(aa):
    return unfold75(reduce(xor, (mat75(rows_from(cell(a))[:75]) for a in aa), 0))


def cell_atom_parity(aa, V):
    p = 0
    for a in aa:
        bank, low = divmod(a, 16)
        if low == 0:
            p ^= ((V >> (bank - 1)) & 1) if bank else (V.bit_count() % 2)
    return p


def detect_forbidden_next_bits(w, k):
    """If k+1 is coded (r_{k+1} < 30), find which bit positions (0..5) appear in ANY
    GF(2) relation of delta_{k+1} modulo Cache().S. Those bits must not be touched
    on dead cells of slot k (or else delta_{k+1} would lose rank!)."""
    if k >= 14:
        return set()
    cache = Cache()
    dk1 = w[:, (k + 1) * 5 : (k + 1) * 5 + 5] ^ w[:, k * 5 : k * 5 + 5]
    targets1 = wordcols(dk1)
    out1, _ = basis(cache, targets1)
    if len(out1) >= 30:
        return set()  # k+1 is uncoded (3|8), zero relations to protect!
    # Find exact bit positions 0..5 involved in any relation of k+1
    forb = set()
    S = cache.S.copy()
    cols = [(s, b, targets1[7 * s + b]) for s in range(5) for b in range(6)]
    for idx, (s, b, cval) in enumerate(cols):
        res = add(S, cval, 1 << (130 + idx))
        if res is not None:
            for j in bits(res >> 130):
                forb.add(cols[j][1])
    return forb


def solve_b6_low_rows(X, need, pool, holes_sl, V, rng, target_rows, mode, effort=25):
    """Solve b=6 block with 1 low-col kill (n=14, N=84) + target_rows high-row kills:
      - target_rows=1 (mode='direct') -> |phi|=10 -> 37 products (needs min_cap >= 89)
      - target_rows=3 (mode='direct') -> |phi|=12 -> 36 products (needs min_cap >= 117)
      - target_rows=3 (mode='last1')  -> |phi|=12 -> 36 products (needs min_cap >= 103, last >= 115)
    """
    b = 6
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]

    # Precompute hole rows & parities per output
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    def active(v):
        return sum((((t[0] & v).bit_count() | (t[1] & v).bit_count()) & 1) for t in pool)

    def syn_from_rows(rx, v, zs):
        # rx is list of 75 15-bit ints
        c = 0
        # low direction v: 75-bit vector of parities <v, rx[h]>
        lv = 0
        for h_i, r_i in enumerate(rx):
            if (r_i & v).bit_count() & 1:
                lv |= 1 << h_i
        c = lv
        for z in zs:
            c = (c << 15) ^ mul(z, rx)
        return c

    n_common = target_rows if mode == "direct" else (target_rows - 1 if mode == "last1" else target_rows - 2)
    need_phi = 10 if target_rows == 1 else 12

    for it in range(effort):
        if it == 0 or (it % 4 == 0):
            v = AL
        elif pool:
            v = max((AL ^ (rng.getrandbits(15) & rng.getrandbits(15) & rng.getrandbits(15)) for _ in range(30)), key=active)
        else:
            v = AL ^ (rng.getrandbits(15) & rng.getrandbits(15))
        B = perp([v], 15)
        S_B = span(B)
        zs = [rng.getrandbits(75) for _ in range(n_common)]

        M_pool = [syn_from_rows(rx, v, zs) for rx in P_rows]
        S_pool = span(M_pool)

        masks = []
        T_list = []
        kers = []
        atoms_list = []
        ok = True
        for j in range(b):
            R = S_pool.copy()
            ker_j = []
            # pool kernel first? Build full basis with pool + holes[j]
            # Fast incremental span from S_pool!
            # Need exact kernel of M_pool + M_holes[j] when mode=='last1' for j==5!
            M_h = [syn_from_rows(rx, v, zs) for rx in H_rows[j]]
            if mode == "last1" and j == b - 1:
                M_all = M_pool + M_h
                R = span(M_all)
                ker_j = kernel(M_all)
            else:
                for l_i, s_val in enumerate(M_h):
                    u_k = add(R, s_val, 1 << (len(pool) + l_i))
                    if u_k is not None:
                        ker_j.append(u_k)
                # Also pool kernel
                if j == 0:
                    pool_ker = kernel(M_pool)
                ker_j = pool_ker + ker_j

            rhs_j = mul(v, rhs0[j])
            for z in zs:
                rhs_j = (rhs_j << 15) ^ mul(z, X[j])
            m = solve(R, rhs_j)
            if m is None:
                ok = False
                break
            if ker_j:
                m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_j = unfold75(mat75(X[j]) ^ mul(m, atoms_j))
            masks.append(m)
            T_list.append(T_j)
            kers.append(ker_j)
            atoms_list.append(atoms_j)
        if not ok:
            continue

        if mode == "meet2":
            # 1 low col + 1 common row (89 bits!) + 2 extra rows via meet.so on last 2 outputs!
            # First 4 outputs live in 14*4 = 56 dims, 74 remaining rows -> extra has dim 74 - 56 = 18!
            L_zs = span(zs)
            extra = [v_e for v_e in perp([d for x in T_list[:-2] for d in hcol(x)], 75) if add(L_zs, v_e, 0) is None]
            if len(extra) > 31 or len(extra) < 2:
                continue
            common_h = sorted(set(holes_sl[4]).intersection(holes_sl[5]))
            idx4 = {aa: len(pool) + i for i, aa in enumerate(holes_sl[4])}
            idx5 = {aa: len(pool) + i for i, aa in enumerate(holes_sl[5])}
            M_com = M_pool + [syn_from_rows(cell_atom_rows(aa), v, zs) for aa in common_h]
            K_com = kernel(M_com)
            if len(K_com) < 8:
                continue
            if len(K_com) > 10:
                K_use = []
                S_tmp = {}
                while len(K_use) < 10:
                    kv = mul(rng.getrandbits(len(K_com)), K_com)
                    if add(S_tmp, kv, 1) is None:
                        K_use.append(kv)
            else:
                K_use = K_com
            com_mats = P_mats + [mat75(cell_atom_rows(aa)) for aa in common_h]
            free_c = [unfold75(mul(u, com_mats)) for u in K_use]
            # Wait: meet.cc expects 15 cols per matrix (Mat = array<Row, 15>); we have 15 low cols (projected to 14 -> rank 14 in 15 cols, zero-padded!)
            matrows = [sum(((col & z).bit_count() % 2) << j for j, z in enumerate(extra))
                       for x in T_list[-2:] + free_c for col in hcol(x)]
            u_out, v_out = c_int(0), c_int(0)
            fn_m = get_meet()
            if not fn_m((c_uint32 * len(matrows))(*matrows), len(extra), len(K_use), 2, byref(u_out), byref(v_out)):
                continue
            for off_j, val_m, imap in [(4, u_out.value, idx4), (5, v_out.value, idx5)]:
                cm = mul(val_m, K_use)
                real_m = 0
                for bit_i in bits(cm):
                    if bit_i < len(pool):
                        real_m ^= 1 << bit_i
                    else:
                        real_m ^= 1 << imap[common_h[bit_i - len(pool)]]
                masks[off_j] ^= real_m
                T_list[off_j] = unfold75(mat75(T_list[off_j]) ^ mul(real_m, atoms_list[off_j]))

        if mode == "last1":
            # Find an extra high-row direction in perp(first 5 outputs) not in span(zs),
            # and kill it on output 5 using kers[5]!
            N_perp = perp([d for x in T_list[:-1] for d in hcol(x)], 75)
            L_zs = span(zs)
            N_perp = [z for z in N_perp if add(L_zs, z, 0) is None]
            if not N_perp:
                continue
            K5 = kers[-1]
            free5 = [unfold75(mul(u, atoms_list[-1])) for u in K5]
            solved_last = False
            # Try random/sequential combinations in N_perp
            lim = min(1 << len(N_perp), 512)
            for idx_n in range(1, lim):
                a_dir = mul(idx_n, N_perp)
                u_sol = solve(span([mul(a_dir, x) for x in free5]), mul(a_dir, T_list[-1]))
                if u_sol is not None:
                    delta_m = mul(u_sol, K5)
                    masks[-1] ^= delta_m
                    T_list[-1] = unfold75(mat75(T_list[-1]) ^ mul(delta_m, atoms_list[-1]))
                    solved_last = True
                    break
            if not solved_last:
                continue

        # Project T_list onto B (14-dim) and assemble 76 rows
        rows = [sum(solve(S_B, x[i]) << (14 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 14 * b)
        if len(phi) < need_phi:
            continue
        phi = phi[:need_phi]

        # Compute target V-parity
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                if h_i < len(pool):
                    val ^= P_par[h_i] << j
                else:
                    val ^= H_par[j][h_i - len(pool)] << j

        raw = expand(rows, phi, 14, b, rng)
        if raw is None:
            continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], phi, 14, b, V, val, rng, 400)
        if cur:
            terms_out = [(mul(y, B), mul(z, B), h, g, s) for y, z, h, g, s in cur]
            return terms_out, masks, moves, it
    return None


def solve_b5_rows(X, need, pool, holes_sl, V, rng, target_rows, mode, effort=45):
    """Solve b=5 block (n=15, N=75) with target_rows in {9, 11, 13}:
      - target_rows=13 -> 31 products: mode='direct' (13), 'last1' (12+1), 'meet2' (11+2)
      - target_rows=11 -> 32 products: mode='direct' (11), 'last1' (10+1), 'meet2' (9+2)
      - target_rows=9  -> 33 products: mode='direct' (9),  'last1' (8+1),  'meet2' (7+2)
    """
    b = 5
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]

    n_common = target_rows if mode == "direct" else (target_rows - 1 if mode == "last1" else target_rows - 2)
    fn_meet = get_meet() if mode == "meet2" else None

    for it in range(effort):
        zs = [rng.getrandbits(75) for _ in range(n_common)]
        def syn(rx):
            return sum(mul(z, rx) << (15 * i) for i, z in enumerate(zs))

        M_pool = [syn(rx) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)

        masks = []
        T_list = []
        kers = []
        atoms_list = []
        ok = True
        for j in range(b):
            M_h = [syn(rx) for rx in H_rows[j]]
            if (mode == "last1" and j == b - 1) or (mode == "meet2" and j >= b - 2):
                M_all = M_pool + M_h
                R = span(M_all)
                ker_j = kernel(M_all)
            else:
                R = S_pool.copy()
                ker_j = list(pool_ker)
                for l_i, s_val in enumerate(M_h):
                    u_k = add(R, s_val, 1 << (len(pool) + l_i))
                    if u_k is not None:
                        ker_j.append(u_k)
            m = solve(R, syn(X[j]))
            if m is None:
                ok = False
                break
            if ker_j:
                m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_j = unfold75(mat75(X[j]) ^ mul(m, atoms_j))
            masks.append(m)
            T_list.append(T_j)
            kers.append(ker_j)
            atoms_list.append(atoms_j)
        if not ok:
            continue

        if mode == "last1":
            N_perp = perp([d for x in T_list[:-1] for d in hcol(x)], 75)
            L_zs = span(zs)
            N_perp = [z for z in N_perp if add(L_zs, z, 0) is None]
            if not N_perp:
                continue
            K4 = kers[-1]
            free4 = [unfold75(mul(u, atoms_list[-1])) for u in K4]
            solved_last = False
            for idx_n in range(1, min(1 << len(N_perp), 512)):
                a_dir = mul(idx_n, N_perp)
                u_sol = solve(span([mul(a_dir, x) for x in free4]), mul(a_dir, T_list[-1]))
                if u_sol is not None:
                    dm = mul(u_sol, K4)
                    masks[-1] ^= dm
                    T_list[-1] = unfold75(mat75(T_list[-1]) ^ mul(dm, atoms_list[-1]))
                    solved_last = True
                    break
            if not solved_last:
                continue

        elif mode == "meet2":
            # Both last 2 outputs can have DIFFERENT kernels K3, K4!
            # meet.so assumes the same free basis for both if we pass one basis, OR we can pass
            # a shared subset (pool_ker + common holes) OR run a fast custom C/Python search?
            # Wait: check if the last two outputs share the SAME hole list (usually same word -> identical!)
            # If K3 and K4 differ, project to their common basis OR just pick 10 vectors from K3 & K4?
            # Actually meet.cc uses in[30+15*r+i] for BOTH X and Y, so it expects common free basis!
            # If holes_sl[3] == holes_sl[4], K3 == K4 identically!
            # Even if they differ, their intersection (common holes + pool) has plenty of kernel dims!
            L_zs = span(zs)
            extra = [v for v in perp([d for x in T_list[:-2] for d in hcol(x)], 75) if add(L_zs, v, 0) is None]
            if len(extra) > 31 or len(extra) < 2:
                continue
            # Build common free basis from pool + common holes of sl[3] and sl[4]
            common_h = set(holes_sl[3]).intersection(holes_sl[4])
            idx3 = {aa: len(pool) + i for i, aa in enumerate(holes_sl[3])}
            idx4 = {aa: len(pool) + i for i, aa in enumerate(holes_sl[4])}
            common_list = sorted(common_h)
            M_com = M_pool + [syn(cell_atom_rows(aa)) for aa in common_list]
            K_com = kernel(M_com)
            if len(K_com) < 8:
                continue
            # Randomly pick up to 10 directions from K_com for meet.so (2^10 x 2^10 = 1M pairs in 2ms!)
            if len(K_com) > 10:
                K_use = []
                S_tmp = {}
                while len(K_use) < 10:
                    kv = mul(rng.getrandbits(len(K_com)), K_com)
                    if add(S_tmp, kv, 1) is None:
                        K_use.append(kv)
            else:
                K_use = K_com
            com_mats = P_mats + [mat75(cell_atom_rows(aa)) for aa in common_list]
            free_c = [unfold75(mul(u, com_mats)) for u in K_use]
            matrows = [sum(((col & z).bit_count() % 2) << j for j, z in enumerate(extra))
                       for x in T_list[-2:] + free_c for col in hcol(x)]
            u_out, v_out = c_int(0), c_int(0)
            if not fn_meet((c_uint32 * len(matrows))(*matrows), len(extra), len(K_use), 2, byref(u_out), byref(v_out)):
                continue
            # Map common mask back to output 3 and output 4 mask indices!
            for off_j, val_m, imap in [(3, u_out.value, idx3), (4, v_out.value, idx4)]:
                cm = mul(val_m, K_use)
                real_m = 0
                for bit_i in bits(cm):
                    if bit_i < len(pool):
                        real_m ^= 1 << bit_i
                    else:
                        real_m ^= 1 << imap[common_list[bit_i - len(pool)]]
                masks[off_j] ^= real_m
                T_list[off_j] = unfold75(mat75(T_list[off_j]) ^ mul(real_m, atoms_list[off_j]))

        rows = [sum(x[l] << (15 * i) for i, x in enumerate(T_list)) for l in range(75)]
        rows.append(mul(V & HB, rows))
        null = perp(rows, 75)
        if len(null) < target_rows:
            continue
        phi = null[:target_rows]
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                if h_i < len(pool):
                    val ^= P_par[h_i] << j
                else:
                    val ^= H_par[j][h_i - len(pool)] << j
        raw = expand(rows, phi, 15, b, rng)
        if raw is None:
            continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], phi, 15, b, V, val, rng, 500)
        if cur:
            return cur, masks, moves, it
    return None


def solve_b4_low(X, need, pool, holes_sl, V, rng, n_low_kills, effort=30):
    """Solve b=4 block (r=22 final block) with 1 or 2 low-col kills:
      - n_low_kills=2 -> n=13, N=52 -> 26 products (needs min_cap >= 150)
      - n_low_kills=1 -> n=14, N=56 -> 28 products (needs min_cap >= 75)
    """
    b = 4
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    def syn_vs(rx, vs):
        c = 0
        for v in vs:
            lv = 0
            for h_i, r_i in enumerate(rx):
                if (r_i & v).bit_count() & 1:
                    lv |= 1 << h_i
            c = (c << 75) ^ lv
        return c

    for it in range(effort):
        if n_low_kills == 2:
            m_lbl = [rng.randint(1, 3) for _ in range(15)]
            vs = [sum(((x >> j) & 1) << i for i, x in enumerate(m_lbl)) for j in range(2)]
        else:
            vs = [AL ^ (rng.getrandbits(15) & rng.getrandbits(15))]
        B = perp(vs, 15)
        n = len(B)
        if n != 15 - n_low_kills:
            continue
        S_B = span(B)
        M_pool = [syn_vs(rx, vs) for rx in P_rows]
        S_pool = span(M_pool)
        pool_ker = kernel(M_pool)

        masks = []
        T_list = []
        ok = True
        for j in range(b):
            R = S_pool.copy()
            ker_j = list(pool_ker)
            for l_i, rx in enumerate(H_rows[j]):
                u_k = add(R, syn_vs(rx, vs), 1 << (len(pool) + l_i))
                if u_k is not None:
                    ker_j.append(u_k)
            rhs_j = 0
            for v in vs:
                rhs_j = (rhs_j << 75) ^ mul(v, rhs0[j])
            m = solve(R, rhs_j)
            if m is None:
                ok = False
                break
            if ker_j:
                m ^= mul(rng.getrandbits(len(ker_j)), ker_j)
            atoms_j = P_mats + H_mats[j]
            T_list.append(unfold75(mat75(X[j]) ^ mul(m, atoms_j)))
            masks.append(m)
        if not ok:
            continue
        rows = [sum(solve(S_B, x[i]) << (n * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        val = need
        for j, m in enumerate(masks):
            for h_i in bits(m):
                if h_i < len(pool):
                    val ^= P_par[h_i] << j
                else:
                    val ^= H_par[j][h_i - len(pool)] << j
        raw = expand(rows, [], n, b, rng)
        if raw is None:
            continue
        cur, moves = switch([(y, z, h, g, s) for s, y, z, h, g in raw], [], n, b, V, val, rng, 400)
        if cur:
            return [(mul(y, B), mul(z, B), h, g, s) for y, z, h, g, s in cur], masks, moves, it
    return None


def apply_block_solution(sl, terms_out, masks, pool, holes, reach, targets, w, dead, k):
    F = [reach[i] for i in sl]
    for j, m in enumerate(masks):
        hh = holes[sl[j]]
        for h_i in bits(m):
            if h_i < len(pool):
                *head, s = pool[h_i]
                pool[h_i] = (*head, s ^ F[j])
            else:
                for a in hh[h_i - len(pool)]:
                    for q in bits(F[j]):
                        assert dead[a, 5 * k + q // 7], f"Not dead at a={a}, col={5*k+q//7}"
                        targets[q] ^= 1 << a
                        w[a, 5 * k + q // 7] ^= 1 << (q % 7)
    for y, z, h, g, s in terms_out:
        pool.append((y, z, h, g, mul(s, F)))


def build_super_loader(k, w_in, tree_edges, out_dir, seed=101, strategy="auto"):
    """Synthesize a single C-4 Narrow(V) loader k with aggressive multi-block hole optimization.
    Returns (best_ccx, best_w_slice, report_dict) and writes angle_k_{k}.plan into out_dir.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    w_orig = w_in.copy()
    dead = deadmask(w_orig, tree_edges)
    forb = detect_forbidden_next_bits(w_orig, k)

    cache0 = Cache()
    targets0 = wordcols(w_orig[:, k * 5 : k * 5 + 5] ^ w_orig[:, k * 5 - 5 : k * 5])
    out, reach = basis(cache0, targets0)
    r = len(out)
    K, pure = c4kernel(targets0, out, reach)
    rng0 = Random(seed + 1009 * k)

    # Pick V maximizing paired holes (sample 256 valid V's)
    best_V = None
    best_V_score = None
    for _ in range(256):
        V_cand = mul(rng0.getrandbits(len(K)), K)
        if not (V_cand >> 75):
            continue
        hh = paired_holes_for_V(w_orig, dead, k, reach, V_cand, forb)
        lens = sorted(len(x) for x in hh)
        sc = (sum(lens[6:]), lens[-6], sum(lens))
        if best_V_score is None or sc > best_V_score:
            best_V_score = sc
            best_V = V_cand
    assert best_V is not None
    V = best_V
    holes0 = paired_holes_for_V(w_orig, dead, k, reach, V, forb)
    lens0 = [len(x) for x in holes0]
    print(f"[k={k:2d} r={r} forb={sorted(forb)}] sorted_holes={sorted(lens0)}", flush=True)

    # Generate candidate block partitions (orderings of 0..r-1 into blocks [0..5], [6..11], [12..17], [18..r-1])
    by_holes = sorted(range(r), key=lambda i: (lens0[i], out[i] // 7, out[i]))
    orderings = []

    # Ordering 1: Standard ascending (lowest holes in Block 0, highest in Block 3)
    orderings.append(("asc", list(by_holes)))

    # Ordering 2: Push top-hole outputs into Block 1 (so Block 1 hits 36 or 37!),
    # keeping enough high-hole outputs for Block 3!
    if r == 24:
        o_b1 = by_holes[:6] + by_holes[18:24] + by_holes[6:12] + by_holes[12:18]
        orderings.append(("b1_top6", o_b1))
        o_bal = by_holes[:6] + by_holes[12:18] + by_holes[6:12] + by_holes[18:24]
        orderings.append(("b1_mid6", o_bal))
        # Balanced Block 2 & Block 3 (huge for k=4, k=6 where top 4 holes are 47/30!)
        o_ev = by_holes[:6] + by_holes[6:12] + [by_holes[12], by_holes[13], by_holes[16], by_holes[17], by_holes[20], by_holes[21]] + [by_holes[14], by_holes[15], by_holes[18], by_holes[19], by_holes[22], by_holes[23]]
        orderings.append(("even_b2b3", o_ev))
        # Put top-hole in Block 2 last slot (for last1 on Block 2!)
        o_b2hi = by_holes[:6] + by_holes[6:12] + by_holes[12:17] + [by_holes[23]] + by_holes[17:23]
        orderings.append(("b2_last_hi", o_b2hi))
    elif r == 23:
        o_b1_meet = by_holes[:6] + by_holes[15:21] + by_holes[6:12] + [by_holes[12], by_holes[13], by_holes[14], by_holes[21], by_holes[22]]
        orderings.append(("b1_37_b3_meet", o_b1_meet))
        # Keep top 5 in Block 3 (for 31 on k=3!) and boost Block 2 with middle-high!
        o_b2_hi = by_holes[:6] + by_holes[6:12] + [by_holes[12], by_holes[13], by_holes[14], by_holes[15], by_holes[16], by_holes[17]] + by_holes[18:23]
        orderings.append(("b3_top5_b", o_b2_hi))
        # For k=10: put 1 of the 44-hole outputs last in Block 2 (hits 36!), keep three 44s in Block 3 (hits 33!)
        o_k10 = by_holes[:6] + by_holes[6:12] + [by_holes[12], by_holes[13], by_holes[15], by_holes[16], by_holes[17], by_holes[22]] + [by_holes[14], by_holes[18], by_holes[19], by_holes[20], by_holes[21]]
        orderings.append(("b2_boost_b3_33", o_k10))
    elif r == 22:
        # Block 3 has b=4 -> needs min_cap >= 150 (holes >= 38) for 26 products!
        # Put 4 top outputs in Block 3, next 6 highest in Block 1 (for 37!), middle 6 in Block 2!
        o_22a = by_holes[:6] + by_holes[12:18] + by_holes[6:12] + by_holes[18:22]
        orderings.append(("r22_b1_top", o_22a))
        o_22b = by_holes[:6] + by_holes[14:20] + by_holes[6:12] + by_holes[12:14] + by_holes[20:22]
        orderings.append(("r22_b1_hi", o_22b))

    best_ccx = 9999
    best_w = None
    best_rep = None

    for o_name, idx in orderings:
        w = w_orig.copy()
        targets = targets0.copy()
        rng = Random(seed + 1009 * k + abs(hash(o_name)) % 10000)
        cache = Narrow(V, Random(seed + 77 * k))
        pool = []
        groups = []
        failed = False

        for j in range(0, r, 6):
            sl = list(idx[j : j + 6])
            b = len(sl)
            # Sort sl ascending by hole count so highest-hole outputs are LAST (for last1 / meet2!)
            sl.sort(key=lambda i: (lens0[i], out[i] // 7, out[i]))
            X = [mixed(targets[out[i]])[:75] for i in sl]
            need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
            hh_sl = [holes0[i] for i in sl]
            caps = [len(pool) + len(h) for h in hh_sl]
            min_c, max_c = min(caps), max(caps)

            res = None
            how = ""
            if j == 0:
                # Block 0: try idx[:6] with multiple c4solve attempts FIRST without disturbing idx[6:12]!
                # Only if idx[:6] truly fails, swap 1 element with the lowest-hole non-Block-0 output (never polluting top holes!).
                for att in range(30):
                    if att == 0:
                        t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                    elif att < 5:
                        # Different V parity? No, retry random good_extension on same sl!
                        t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                    else:
                        # Swap one element from idx[:6] with lowest-hole element in idx[6:18] (preserving Block 1 if o_name starts with b1_!)
                        swap_pool = list(range(12, 18)) if o_name.startswith("b1_") else list(range(6, 12))
                        a_s = rng.randrange(6)
                        b_s = rng.choice(swap_pool)
                        idx[a_s], idx[b_s] = idx[b_s], idx[a_s]
                        sl = list(idx[:6])
                        need = sum((((pure[out[i]] & V).bit_count()) & 1) << u for u, i in enumerate(sl))
                        t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 1)
                    if t:
                        terms_out, maps_c4, moves, tr = t
                        res = (terms_out, maps_c4, moves, tr)
                        how = "c4_38"
                        break
            elif b == 6:
                # Try 36 (direct -> last1 -> meet2) -> 37 -> 38!
                if min_c >= 117:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "direct", effort=35)
                    if res: how = "b6_36_dir"
                if res is None and min_c >= 101 and max_c >= 113:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "last1", effort=60)
                    if res: how = "b6_36_last1"
                if res is None and min_c >= 89 and caps[-2] >= 103:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "meet2", effort=50)
                    if res: how = "b6_36_meet2"
                if res is None and min_c >= 89:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 1, "direct", effort=45)
                    if res: how = "b6_37_dir"
                if res is None:
                    t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 25)
                    if t:
                        res = t
                        how = "c4_38"
            elif b == 5:
                # Try 31 -> 32 -> 33 -> 35!
                if min_c >= 195:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "direct", effort=35)
                    if res: how = "b5_31_dir"
                if res is None and min_c >= 180 and max_c >= 193:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "last1", effort=45)
                    if res: how = "b5_31_last1"
                if res is None and min_c >= 165:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "direct", effort=45)
                    if res: how = "b5_32_dir"
                if res is None and min_c >= 150 and max_c >= 162:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "last1", effort=45)
                    if res: how = "b5_32_last1"
                if res is None and min_c >= 135 and caps[-2] >= 145:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "meet2", effort=60)
                    if res: how = "b5_32_meet2"
                if res is None and min_c >= 135:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "direct", effort=35)
                    if res: how = "b5_33_dir"
                if res is None and min_c >= 120 and max_c >= 132:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "last1", effort=35)
                    if res: how = "b5_33_last1"
                if res is None and min_c >= 105:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "meet2", effort=45)
                    if res: how = "b5_33_meet2"
                if res is None:
                    # Fallback 35 products via 1 low col kill (n=14)
                    t = reduce_final([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 5, 25)
                    if t:
                        res = t
                        how = "b5_35_low"
            elif b == 4:
                # Try 26 (2 low kills) -> 28 (1 low kill)
                if min_c >= 150:
                    res = solve_b4_low(X, need, pool, hh_sl, V, rng, 2, effort=35)
                    if res: how = "b4_26_2low"
                if res is None and min_c >= 75:
                    res = solve_b4_low(X, need, pool, hh_sl, V, rng, 1, effort=25)
                    if res: how = "b4_28_1low"

            if res is None:
                failed = True
                break
            terms_out, masks, moves, tr = res
            apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
            groups.append(dict(indices=sl, products=len(terms_out), how=how, caps=caps, moves=moves, trial=tr))

        if failed:
            print(f"  [{o_name}] FAILED at j={j}", flush=True)
            continue

        tmp_plan = out_dir / f"_tmp_k_{k}.plan"
        cost = cache.compile(targets, pool, tmp_plan)
        prods = [g_i["products"] for g_i in groups]
        hows = [g_i["how"] for g_i in groups]
        # Verify dead-cell safety!
        diff = w != w_orig
        assert not np.any(diff & ~dead), "Modified a LIVE cell!"
        print(f"  [k={k:2d} {o_name:15s}] CCX={cost} prods={prods} hows={hows} dead_edits={int(diff.sum())}", flush=True)
        if cost < best_ccx:
            best_ccx = cost
            best_w = w.copy()
            best_rep = dict(k=k, ccx=cost, rank=r, ordering=o_name, bank_parity=hex(V),
                            groups=groups, dead_edits=int(diff.sum()), seed=seed)
            (out_dir / f"angle_k_{k}.plan").write_bytes(tmp_plan.read_bytes())

    assert best_rep is not None, f"All orderings failed for k={k}"
    (out_dir / f"super_k_{k}.json").write_text(json.dumps(best_rep, indent=2) + "\n")
    return best_ccx, best_w, best_rep


def run_all_coded(npz_path, out_dir, seed=101, ks=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    d = dict(np.load(npz_path))
    w = d["angle_words"].astype(np.int64).copy()
    tree = d["tree_edges"].astype(np.int64)
    if ks is None:
        ks = CODED
    reps = []
    t0 = time.time()
    for k in ks:
        t_k = time.time()
        ccx, w, rep = build_super_loader(k, w, tree, out_dir, seed=seed)
        rep["seconds"] = round(time.time() - t_k, 2)
        reps.append(rep)
        d["angle_words"] = w
        np.savez(out_dir / "factor.npz", **d)
        (out_dir / "summary.json").write_text(json.dumps(reps, indent=2) + "\n")
    tot = sum(r["ccx"] for r in reps)
    print(f"\n=== TOTAL CODED ({len(reps)} loaders): {tot} CCX in {time.time()-t0:.1f}s ===", flush=True)
    for r in reps:
        print(f"  k={r['k']:2d} (r={r['rank']}): {r['ccx']}  prods={[g['products'] for g in r['groups']]}  hows={[g['how'] for g in r['groups']]}", flush=True)


if __name__ == "__main__":
    npz_path = sys.argv[1]
    out_dir = sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 101
    ks = list(map(int, sys.argv[4:])) if len(sys.argv) > 4 else None
    run_all_coded(npz_path, out_dir, seed, ks)
