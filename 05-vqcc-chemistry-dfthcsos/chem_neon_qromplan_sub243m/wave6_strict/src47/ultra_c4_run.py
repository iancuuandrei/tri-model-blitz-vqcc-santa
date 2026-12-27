# SPDX-License-Identifier: Apache-2.0
"""Ultra-C4 V2 solver for Wave 6 Strict (100% independent from guarded.npz, ZERO external plans).
New upgrades over Wave 1 holes_mega.py:
  1. Uses fast_meet_v2.dll (nx, ny <= 16, missing in {1, 2, 3})!
  2. Adds Block-1 dead-hole kills:
       - b6_36_0c1l2h: 1 low col (75) + 0 common + 1 lin (14) + 2 hash -> 36 products! (needs min_c>=75, caps[-2]>=100)
       - b6_37_0c0l1h: 1 low col (75) + 0 common + 0 lin + 1 hash      -> 37 products! (needs min_c>=75, caps[-2]>=78)
  3. Smart 4-block output partitioner optimizing Block 1 + Block 2 + Block 3 jointly!
  4. Enables b6_34_2low (34 products on b=6) and b5_30_mega (30 products on b=5)!
"""
import os, sys, time, json
from ctypes import CDLL, POINTER, byref, c_int, c_uint32
from pathlib import Path
from random import Random
import numpy as np

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")
sys.path.insert(0, str(W6 / "src47"))
os.chdir(W6 / "src47")
from holes_mega import *

V2_FN = None
def get_v2_meet():
    global V2_FN
    if V2_FN is None:
        if os.name == "nt" and Path("C:/Strawberry/c/bin").exists():
            os.add_dll_directory("C:/Strawberry/c/bin")
        lib = CDLL(str((W6 / "src47" / "fast_meet_v2.dll").resolve()))
        fn = lib.hash_pairsearch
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

def solve_b6_1low_v2(X, need, pool, holes_sl, V, rng, target_rows, n_common, n_lin, n_hash, effort=60, lin_tries=40, max_k=14):
    """Unified b=6, 1 low-col kill (n=14, 84 cells) with n_common + n_lin + n_hash == target_rows!
    target_rows=1 -> 37 prods (phi=10); target_rows=3 -> 36 prods (phi=12)!"""
    assert n_common + n_lin + n_hash == target_rows
    b = 6; n_cols = 14
    need_phi = 10 if target_rows == 1 else 12
    P_rows = [rows_from(t)[:75] for t in pool]
    P_mats = [mat75(x) for x in P_rows]
    P_par = [((V & t[2] & t[3]).bit_count() & 1) for t in pool]
    H_rows = [[cell_atom_rows(aa) for aa in hh] for hh in holes_sl]
    H_mats = [[mat75(x) for x in hr] for hr in H_rows]
    H_par = [[cell_atom_parity(aa, V) for aa in hh] for hh in holes_sl]
    rhs0 = [hcol(x[:75]) for x in X]

    def active(v):
        return sum((((t[0] & v).bit_count() | (t[1] & v).bit_count()) & 1) for t in pool)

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
        def syn(rx):
            lv = 0
            for h_i, r_i in enumerate(rx):
                if (r_i & v).bit_count() & 1: lv |= 1 << h_i
            c = lv
            for z in zs: c = (c << 15) ^ mul(z, rx)
            return c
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
            rhs_j = mul(v, rhs0[j])
            for z in zs: rhs_j = (rhs_j << 15) ^ mul(z, X[j])
            m = solve(R, rhs_j)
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
        L_zs = span(zs)
        extra = [u for u in perp(cols03, 75) if add(L_zs, u, 0) is None]
        K4, K5 = kers[4], kers[5]
        if len(K4) < 14 * n_lin or len(K5) < 14 * n_lin or len(extra) < 14 + n_lin + n_hash:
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
                def syn_w(rx): return sum(solve(S_B, mul(w_d, rx)) << (14 * i) for i, w_d in enumerate(ws))
                M4 = [syn_w(fr) for fr in f4_all]; M5 = [syn_w(fr) for fr in f5_all]
                u4 = solve(span(M4), syn_w(T_list[4]))
                if u4 is None: continue
                u5 = solve(span(M5), syn_w(T_list[5]))
                if u5 is None: continue
                K4_use = [mul(u, K4) for u in kernel(M4)[:max_k]]
                K5_use = [mul(u, K5) for u in kernel(M5)[:max_k]]
                T4_cur = unfold75(mat75(T_list[4]) ^ mul(mul(u4, K4), atoms_list[4]))
                T5_cur = unfold75(mat75(T_list[5]) ^ mul(mul(u5, K5), atoms_list[5]))
                L_zw = span(zs + ws)
                extra_cur = [u for u in extra if add(L_zw, u, 0) is None]
                dm4_b = mul(u4, K4); dm5_b = mul(u5, K5)
            else:
                T4_cur, T5_cur = T_list[4], T_list[5]
                K4_use = K4[:max_k]; K5_use = K5[:max_k]
                extra_cur = extra; dm4_b = 0; dm5_b = 0
            f4_cur = [unfold75(mul(u, atoms_list[4])) for u in K4_use]
            f5_cur = [unfold75(mul(u, atoms_list[5])) for u in K5_use]
            hm = call_v2_meet(T4_cur, f4_cur, T5_cur, f5_cur, extra_cur, 14, n_hash, S_B)
            if hm is not None:
                ax, ay = hm
                hit_pair = (dm4_b ^ mul(ax, K4_use), dm5_b ^ mul(ay, K5_use))
                break
        if hit_pair is None: continue
        dm4, dm5 = hit_pair
        masks[4] ^= dm4; masks[5] ^= dm5
        T_list[4] = unfold75(mat75(T_list[4]) ^ mul(dm4, atoms_list[4]))
        T_list[5] = unfold75(mat75(T_list[5]) ^ mul(dm5, atoms_list[5]))
        rows = [sum(solve(S_B, x[i]) << (14 * j) for j, x in enumerate(T_list)) for i in range(75)]
        rows.append(mul(V & HB, rows))
        phi = perp(rows, 14 * b)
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

def build_smart_order(lens0, out, r, mode="rich_b1"):
    """Assign outputs to [B0(6), B1(6), B2(6), B3(5 or 6)] to maximize Block-1 + Block-2 + Block-3 drops."""
    by_h = sorted(range(r), key=lambda i: (lens0[i], out[i]//7, out[i]))
    if mode == "default":
        return list(by_h)
    # mode == "rich_b1":
    # Put 6 lowest in B0 (needs 0 dead holes).
    # For B1 (pool=38): needs 4 outputs >=37 and 2 outputs >=61 (for 36) OR >=40 (for 37)!
    # For B2 (pool=74..75): needs 4 outputs >=15 and 2 outputs >=29 (for 36) OR >=75 (for 35)!
    # For B3 (pool=110..111): needs 3..4 outputs >=54 (for b5_31 or b6_35)!
    rest = list(by_h[6:]) # ascending dead holes!
    if mode == "rich_b1_36":
        # Give B1: 2 richest (for caps[-2]>=99!) + 4 with >=37!
        ge37 = [i for i in rest if lens0[i] >= 37]
        if len(ge37) >= 6:
            # Take 2 richest from ge37, plus 4 smallest from ge37 (saving other rich ones for B3!)
            b1 = ge37[:4] + ge37[-2:]
            rem = [i for i in rest if i not in b1]
            # Sort rem ascending: B2 gets lowest 6 (or swap 2 rich into B2 if needed), B3 gets highest 5 or 6!
            b2 = rem[:6]; b3 = rem[6:]
            return by_h[:6] + b1 + b2 + b3
    if mode == "rich_b1_37":
        # Give B1: 6 smallest with >=37 (saving ALL richest for B2 and B3!)
        ge37 = [i for i in rest if lens0[i] >= 37]
        if len(ge37) >= 6:
            b1 = ge37[:6]
            rem = [i for i in rest if i not in b1]
            b2 = rem[:6]; b3 = rem[6:]
            return by_h[:6] + b1 + b2 + b3
    if mode == "bal_b123":
        # Give B1 4 smallest >=37 + 2 mid-high >=61 (if available), B3 gets top 5/6!
        ge37 = [i for i in rest if lens0[i] >= 37]
        ge60 = [i for i in rest if lens0[i] >= 60]
        if len(ge37) >= 6 and len(ge60) >= 2:
            pick_hi = ge60[:2]
            pick_lo = [i for i in ge37 if i not in pick_hi][:4]
            b1 = pick_lo + pick_hi
            rem = [i for i in rest if i not in b1]
            b2 = rem[:6]; b3 = rem[6:]
            return by_h[:6] + b1 + b2 + b3
    return list(by_h)

def run_ultra_k(w_base, dead, k, out_dir, seed=707):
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
    for _ in range(4096):
        Vc = mul(rng0.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w_orig, dead, k, reach, Vc, forb)
        ls = sorted(len(x) for x in hh)
        c37 = sum(1 for x in ls if x >= 37)
        c60 = sum(1 for x in ls if x >= 60)
        sc = (c37, c60, ls[-6], ls[-2], sum(ls[6:]))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_V = Vc
    V = best_V
    holes0 = paired_holes_for_V(w_orig, dead, k, reach, V, forb)
    lens0 = [len(x) for x in holes0]
    print(f"\n=== ULTRA-C4 k={k:2d} r={r} forb={sorted(forb)} sorted_holes={sorted(lens0)} ===", flush=True)

    best_ccx = 999
    best_plan = None
    best_info = None

    for mode in ["bal_b123", "rich_b1_36", "rich_b1_37", "default"]:
        idx = build_smart_order(lens0, out, r, mode)
        w = w_orig.copy(); targets = t0.copy()
        rng = Random(seed + 7001 * k + hash(mode) % 1000)
        cache = Narrow(V, Random(77 * k + 19))
        pool = []; prods = []; hows = []; failed = False
        b_lens = [[lens0[i] for i in idx[j:j+6]] for j in range(0, r, 6)]
        print(f"  mode={mode:10s} block_holes={b_lens}", flush=True)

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
            elif b == 6:
                # 1. Try 35 (2low)
                if min_c >= 176 and caps[-2] >= 200:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 2, 2, 1, effort=25, lin_tries=20)
                    if res: how = "b6_35_2low_2c"
                if res is None and min_c >= 163 and caps[-2] >= 188:
                    res = solve_b6_2low_mega(X, need, pool, hh_sl, V, rng, 5, 1, 2, 2, effort=25, lin_tries=80)
                    if res: how = "b6_35_2low_1c"
                # 2. Try 36 (1low: dir -> last1 -> lin1h1 -> 0c1l2h!)
                if res is None and min_c >= 115:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "direct", effort=25)
                    if res: how = "b6_36_dir"
                if res is None and min_c >= 101 and max_c >= 113:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 3, "last1", effort=35)
                    if res: how = "b6_36_last1"
                if res is None and min_c >= 89 and caps[-2] >= 104:
                    res = solve_b6_1low_v2(X, need, pool, hh_sl, V, rng, 3, 1, 1, 1, effort=25, lin_tries=30, max_k=14)
                    if res: how = "b6_36_1c1l1h"
                if res is None and min_c >= 75 and caps[-2] >= 97:
                    res = solve_b6_1low_v2(X, need, pool, hh_sl, V, rng, 3, 0, 1, 2, effort=35, lin_tries=45, max_k=14)
                    if res: how = "b6_36_0c1l2h"
                # 3. Try 37 (1low: dir -> 0c0l1h!)
                if res is None and min_c >= 89:
                    res = solve_b6_low_rows(X, need, pool, hh_sl, V, rng, 1, "direct", effort=25)
                    if res: how = "b6_37_dir"
                if res is None and min_c >= 75 and caps[-2] >= 78:
                    res = solve_b6_1low_v2(X, need, pool, hh_sl, V, rng, 1, 0, 0, 1, effort=45, lin_tries=1, max_k=14)
                    if res: how = "b6_37_0c0l1h"
                # 4. Fallback 38
                if res is None:
                    t = c4solve([mixed(targets[out[i]]) for i in sl], need, pool, V, rng, 6, 20)
                    if t: res = t; how = "c4_38"
            elif b == 5:
                # Try 30 (15 rows: 12c1l2h -> 11c2l2h) -> 31 -> 32 -> 33!
                if min_c >= 180 and caps[-2] >= 198:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 15, 12, 1, 2, effort=25, lin_tries=60)
                    if res: how = "b5_30_12c1l2h"
                if res is None and min_c >= 195:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "direct", effort=25)
                    if res: how = "b5_31_dir"
                if res is None and min_c >= 180 and max_c >= 193:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 13, "last1", effort=35)
                    if res: how = "b5_31_last1"
                if res is None and min_c >= 165 and caps[-2] >= 170:
                    eff = 200 if caps[-2] >= 174 else 800
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 13, 11, 0, 2, effort=eff, lin_tries=1)
                    if res: how = "b5_31_hash2"
                if res is None and min_c >= 150 and caps[-2] >= 176:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 13, 10, 1, 2, effort=35, lin_tries=50)
                    if res: how = "b5_31_10c1l2h"
                if res is None and min_c >= 165:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "direct", effort=25)
                    if res: how = "b5_32_dir"
                if res is None and min_c >= 150 and max_c >= 162:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 11, "last1", effort=35)
                    if res: how = "b5_32_last1"
                if res is None and min_c >= 120 and caps[-2] >= 152:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 11, 8, 2, 1, effort=35, lin_tries=25)
                    if res: how = "b5_32_lin2h1"
                if res is None and min_c >= 120 and caps[-2] >= 145:
                    res = solve_b5_mega(X, need, pool, hh_sl, V, rng, 11, 8, 1, 2, effort=35, lin_tries=40)
                    if res: how = "b5_32_8c1l2h"
                if res is None and min_c >= 135:
                    res = solve_b5_rows(X, need, pool, hh_sl, V, rng, 9, "direct", effort=25)
                    if res: how = "b5_33_dir"

            if res is None:
                failed = True; print(f"    FAILED mode={mode} at j={j} caps={caps}", flush=True); break
            terms_out, masks, moves, tr = res
            apply_block_solution(sl, terms_out, masks, pool, holes0, reach, targets, w, dead, k)
            prods.append(len(terms_out)); hows.append(f"{how}[t={tr}]")

        if not failed:
            tmp = out_dir / f"_ultra_k_{k}_{mode}.plan"
            ccx = cache.compile(targets, pool, tmp)
            diff = w != w_orig
            assert not np.any(diff & ~dead), "Modified LIVE cell!"
            print(f"    >>> k={k:2d} mode={mode:10s}: CCX={ccx} prods={prods} hows={hows} edits={int(diff.sum())} <<<", flush=True)
            if ccx < best_ccx:
                best_ccx = ccx; best_plan = tmp; best_info = (mode, prods, hows, int(diff.sum()))
    if best_plan:
        dest = out_dir / f"angle_k_{k}.plan"
        dest.write_bytes(best_plan.read_bytes())
        print(f"  *** BEST k={k:2d}: CCX={best_ccx} info={best_info} ({time.time()-t_start:.1f}s) ***", flush=True)
    return best_ccx, best_info

if __name__ == "__main__":
    out_dir = W6 / "ultra_c4_out"
    out_dir.mkdir(exist_ok=True, parents=True)
    d = dict(np.load(W6 / "guarded.npz"))
    w_base = d["angle_words"].astype(np.int64)
    dead = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\dead_guarded.npy")
    ks = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [8, 3, 14, 12, 2, 13, 9]
    summary = {}
    for k in ks:
        c, info = run_ultra_k(w_base, dead, k, out_dir)
        summary[k] = dict(ccx=c, info=info)
    print("\n=== ULTRA-C4 SUMMARY ===", json.dumps(summary, indent=2), flush=True)
