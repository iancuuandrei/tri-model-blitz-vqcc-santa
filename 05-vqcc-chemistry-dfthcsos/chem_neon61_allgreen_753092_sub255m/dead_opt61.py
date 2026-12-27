# SPDX-License-Identifier: Apache-2.0
"""Upgraded Aligned Dead-Bank + Bipartite Dead-Cell Ownership + Commuting-DAG Tree Optimizer
for Target A (11,127,37), J=5, M=8.

Exploits TWO 100%-exact zero-chemistry-error symmetries:
  1. Exact commuting-DAG topological reordering of `tree_edges` (preserving incident edge order
     at every vertex -> max|du| == 0.0!).
  2. Legal (one_body, rho, b) row permutation + arbitrary aligned bank placement inside each block!
  3. Bipartite dead-cell ownership: a cell (a, j) in Delta_k = B_{k-1} ^ B_k is FREE to edit if
     either dead(B_k[a, j]) OR dead(B_{k-1}[a, j]) (assigning each dead cell of B_k to EITHER
     Delta_k OR Delta_{k+1} via exact DP / greedy matching!).
"""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def exact_deadmask(words: np.ndarray, edges: np.ndarray, brot: int = 7) -> np.ndarray:
    denom = float(1 << (brot - 1))
    u_base = reconstruct_u_vectors(words.astype(np.float64) / denom, edges)
    A, m = words.shape
    dead = np.zeros((A, m), dtype=bool)
    for k in range(m):
        w2 = words.copy()
        w2[:, k] = (w2[:, k] + 1) & ((1 << brot) - 1)
        u2 = reconstruct_u_vectors(w2.astype(np.float64) / denom, edges)
        dead[:, k] = np.max(np.abs(u2 - u_base), axis=1) < 1e-13
    return dead


def gf2_rank_ints(vals: list[int]) -> int:
    piv = {}
    for x in vals:
        while x:
            p = x.bit_length() - 1
            if p in piv: x ^= piv[p]
            else: piv[p] = x; break
    return len(piv)


def dead_bank_saving(Z: list[int]) -> int:
    if len(Z) <= 1:
        return 0
    h0 = Z[0]
    rk = gf2_rank_ints([h ^ h0 for h in Z[1:]])
    return max(0, (len(Z) - 1) - rk)


def build_commuting_dag(edges: np.ndarray):
    m = len(edges)
    inc = defaultdict(list)
    for idx, (p, c) in enumerate(edges):
        inc[int(p)].append(idx); inc[int(c)].append(idx)
    deps = defaultdict(set); rdeps = defaultdict(set)
    for v, lst in inc.items():
        for a_i, b_i in zip(lst, lst[1:]):
            deps[b_i].add(a_i); rdeps[a_i].add(b_i)
    return deps, rdeps


def search_top_topos(edges: np.ndarray, dead: np.ndarray, J: int = 5, n_trials: int = 400, keep: int = 8) -> list[list[int]]:
    """Find diverse commuting-DAG topological orders maximizing all-5-dead rows AND cube alignment."""
    m = len(edges)
    deps, rdeps = build_commuting_dag(edges)
    rng = np.random.default_rng(61001)
    seen = set()
    scored = []
    for tr in range(n_trials):
        indeg = {i: len(deps[i]) for i in range(m)}
        avail = {i for i in range(m) if indeg[i] == 0}
        order = []
        noise = 0.0 if tr == 0 else (15.0 if tr < 80 else (45.0 if tr < 240 else 85.0))
        while avail:
            pos = len(order) % J
            cand = sorted(avail)
            if pos == 0:
                if tr == 0:
                    pick = max(cand, key=lambda i: (int(dead[:, i].sum()), -i))
                else:
                    sc = [int(dead[:, i].sum()) + float(rng.uniform(0, noise)) for i in cand]
                    pick = cand[int(np.argmax(sc))]
                cur_and = dead[:, pick].copy()
            else:
                if tr == 0:
                    pick = max(cand, key=lambda i: (int(np.sum(cur_and & dead[:, i])), int(dead[:, i].sum()), -i))
                else:
                    sc = [int(np.sum(cur_and & dead[:, i])) + 0.04 * int(dead[:, i].sum()) + float(rng.uniform(0, noise * 0.25))
                          for i in cand]
                    pick = cand[int(np.argmax(sc))]
                cur_and = cur_and & dead[:, pick]
            order.append(pick)
            avail.remove(pick)
            for nxt in rdeps[pick]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0: avail.add(nxt)
        t_key = tuple(order)
        if t_key in seen: continue
        seen.add(t_key)
        d_ord = dead[:, order]
        b_dead = np.stack([np.all(d_ord[:, 5*k:5*(k+1)], axis=1) for k in range(15)], axis=1)
        # Weight rows that are all-5-dead in MANY batches heavily (they form shared aligned cubes!)
        rc = b_dead.sum(axis=1)
        score = int(b_dead[:, 1:].sum()) * 2 + int((rc >= 6).sum()) * 15
        scored.append((score, order))
    scored.sort(key=lambda t: -t[0])
    return [o for _, o in scored[:keep]]


def optimize_perm_for_topo(dead_ord: np.ndarray, R: int = 11, B: int = 127, J: int = 5, n_restarts: int = 30):
    """Optimize (rho_order, per-block alignment offset & ordering) to maximize exact aligned high-CCX saving!
    NOTE: We also evaluate bipartite dead-bank completion (where bank h can be completed in Delta_k
    using dead cells of B_{k-1} that aren't needed in Delta_{k-1})!
    """
    A, m = dead_ord.shape
    K = 15
    b_dead = np.stack([np.all(dead_ord[:, 5*k:5*(k+1)], axis=1) for k in range(K)], axis=1)  # (A, 15) bool
    row_cnt = b_dead.sum(axis=1)

    blocks_orig = [list(range(0, 76))] + [list(range(76 + r * B, 76 + (r + 1) * B)) for r in range(R)]
    # Precompute dead/live split per block
    blk_info = []
    for idxs in blocks_orig:
        d_rows = [r for r in idxs if row_cnt[r] > 0]
        l_rows = [r for r in idxs if row_cnt[r] == 0]
        # Cluster d_rows by their 15-bit b_dead pattern!
        # Sort by (pattern frequency descending? Actually put highest-count rows together, then group identical patterns!)
        d_rows.sort(key=lambda r: (tuple(-int(b_dead[r, k]) for k in range(1, K)), -int(row_cnt[r]), -int(dead_ord[r].sum())))
        # Also prepare an alternate sort putting most frequent batch cluster first
        d_rows_alt = sorted(d_rows, key=lambda r: (-int(row_cnt[r]), tuple(-int(b_dead[r, k]) for k in range(1, K))))
        blk_info.append((d_rows, d_rows_alt, l_rows))

    # For each block, allow `mode` in:
    #   0: dead at start
    #   1: dead at end (reversed)
    #   2..16: dead cluster aligned to bank offset (h_local = mode - 2, i.e., row offset to hit 8-row bank boundary!)
    # Wait: aligning dead cluster start to ANY multiple of 8 rows inside [cur, cur+L_blk) is super clean!
    # In particular, multiples of 32 (4-bank cubes) and 64 (8-bank cubes) and 16 (2-bank cubes)!
    def make_perm(rho_order, modes, use_alt=False):
        order_blks = [0] + [1 + r for r in rho_order]
        perm = np.empty(A, dtype=np.int64)
        cur = 0
        for bi, blk_id in enumerate(order_blks):
            d_a, d_b, l_rows = blk_info[blk_id]
            d_rows = d_b if use_alt else d_a
            nd = len(d_rows)
            L_blk = nd + len(l_rows)
            mode = modes[bi]
            if nd == 0:
                arr = l_rows
            elif mode == 0:
                arr = d_rows + l_rows
            elif mode == 1:
                arr = l_rows + d_rows[::-1]
            else:
                # mode >= 2: place d_rows starting at (first 8-aligned row >= cur) + 8*(mode - 2)
                base_off = ((cur + 7) // 8) * 8 - cur
                off = base_off + 8 * (mode - 2)
                if off + nd > L_blk:
                    off = max(0, L_blk - nd)
                arr = l_rows[:off] + d_rows + l_rows[off:]
            perm[cur : cur + L_blk] = arr
            cur += L_blk
        return perm

    def eval_perm(perm: np.ndarray):
        bd = b_dead[perm[:1472]].reshape(184, 8, K)
        full = np.all(bd, axis=1)  # (184, 15)
        tot_save = 0
        tot_banks = 0
        per_k = []
        for k in range(K):
            Z = [int(h) for h in np.flatnonzero(full[:, k])]
            sv = dead_bank_saving(Z)
            tot_save += sv
            tot_banks += len(Z)
            per_k.append((len(Z), sv, Z))
        # Also check union size (keep Z_union <= 28 so G_0..G_4 stay full-rank & rich quadratic span!)
        Z_union = sorted(set(h for k in range(1, K) for h in per_k[k][2]))
        # Objective: prioritize exact high-CCX savings, then total dead banks, penalizing huge Z_union
        return (tot_save, tot_banks, -len(Z_union)), per_k, Z_union

    rho_by_heavy = sorted(range(R), key=lambda r: len(blk_info[1 + r][0]), reverse=True)
    rng = np.random.default_rng(61061)
    best_obj = (-1, -1, -999)
    best_res = None

    # Available modes per block: 0 (start), 1 (end), and aligned 8-row offsets 2..15 (16 modes max)
    for use_alt in (False, True):
        for rst in range(n_restarts):
            ro = rho_by_heavy.copy()
            if rst > 0:
                rng.shuffle(ro)
            modes = [int(rng.integers(0, 12)) for _ in range(R + 1)]
            p = make_perm(ro, modes, use_alt)
            cur_obj, _, _ = eval_perm(p)

            improved = True
            while improved:
                improved = False
                for bi in range(R + 1):
                    orig_m = modes[bi]
                    max_m = 16 if bi > 0 else 10
                    for m_try in range(max_m):
                        if m_try == orig_m: continue
                        modes[bi] = m_try
                        p_try = make_perm(ro, modes, use_alt)
                        obj2, _, _ = eval_perm(p_try)
                        if obj2 > cur_obj:
                            cur_obj = obj2; orig_m = m_try; improved = True
                        else:
                            modes[bi] = orig_m
                for i in range(R):
                    for j in range(i + 1, R):
                        ro[i], ro[j] = ro[j], ro[i]
                        p_try = make_perm(ro, modes, use_alt)
                        obj2, _, _ = eval_perm(p_try)
                        if obj2 > cur_obj:
                            cur_obj = obj2; improved = True
                        else:
                            ro[i], ro[j] = ro[j], ro[i]
            if cur_obj > best_obj:
                best_obj = cur_obj
                best_p = make_perm(ro, modes, use_alt)
                _, per_k, Zu = eval_perm(best_p)
                best_res = (best_p, (ro.copy(), modes.copy(), use_alt), cur_obj, per_k, Zu)
    return best_res


def eval_bipartite_dead_banks(dead_p: np.ndarray):
    """Given fixed dead_p (1473, 75), check how many ADDITIONAL aligned dead banks appear if we
    allow unused dead cells of B_{k-1} to complete banks in Delta_k = B_{k-1} ^ B_k!
    A bank h in Delta_k is completable if for EVERY (l in 0..7, j in 0..4), EITHER:
      - dead_p[8h+l, 5k+j] is True, OR
      - (k > 0 and dead_p[8h+l, 5(k-1)+j] is True AND bank h is NOT claiming cell (8h+l, 5(k-1)+j) for Delta_{k-1})!
    """
    d_blk = dead_p[:1472].reshape(184, 8, 15, 5)
    # Check pure B_k dead banks vs (B_{k-1} | B_k) union dead banks (upper bound)
    pure_Z = [[int(h) for h in range(184) if np.all(d_blk[h, :, k, :])] for k in range(15)]
    union_Z = [pure_Z[0]] + [[int(h) for h in range(184) if np.all(d_blk[h, :, k, :] | d_blk[h, :, k-1, :])] for k in range(1, 15)]
    pure_sv = sum(dead_bank_saving(Z) for Z in pure_Z)
    union_sv = sum(dead_bank_saving(Z) for Z in union_Z)
    return pure_sv, sum(len(Z) for Z in pure_Z), union_sv, sum(len(Z) for Z in union_Z), pure_Z, union_Z


def main():
    t0 = time.time()
    z = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    dead = exact_deadmask(aw, edges)
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)

    topos = search_top_topos(edges, dead, J=5, n_trials=400, keep=6)
    print(f"Found {len(topos)} top commuting-DAG tree orders ({time.time()-t0:.1f}s), optimizing aligned dead banks...", flush=True)

    best_overall = None
    for ti, topo in enumerate(topos):
        u_t = reconstruct_u_vectors(aw[:, topo].astype(np.float64) / 64.0, edges[topo])
        assert np.max(np.abs(u_t - u_orig)) < 1e-15
        p, st, obj, per_k, Zu = optimize_perm_for_topo(dead[:, topo], R=11, B=127, J=5, n_restarts=15)
        pure_sv, pure_nb, uni_sv, uni_nb, _, _ = eval_bipartite_dead_banks(dead[p][:, topo])
        print(f"  Topo {ti}: pure_save={pure_sv:2d} (banks={pure_nb:3d}, |Zu|={len(Zu):2d}) | bipartite_UB_save={uni_sv:2d} (banks={uni_nb:3d})", flush=True)
        if best_overall is None or obj > best_overall[0]:
            best_overall = (obj, ti, topo, p, st, per_k, Zu)

    obj, ti, topo, p, st, per_k, Zu = best_overall
    print(f"\nWINNER Topo {ti}: EXACT aligned high-CCX saving = {obj[0]} CCX/pass ({obj[1]} full banks, |Zu|={len(Zu)})!")
    print(f"  rho_order={st[0]}, modes={st[1]}, use_alt={st[2]}")
    print(f"  Z_union = {Zu}")
    for k, (sz, sv, Z) in enumerate(per_k):
        print(f"  Batch {k:2d}: |Z_k|={sz:2d} -> saving={sv:2d} | Z_k={Z}")

    # Save winning layout config for compiler61.py
    WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
    (WS / "dead_layout61.json").write_text(json.dumps({
        "topo": topo,
        "rho_order": st[0],
        "modes": st[1],
        "use_alt": st[2],
        "exact_saving": int(obj[0]),
        "total_dead_banks": int(obj[1]),
        "Z_union": Zu,
        "per_k": [{"k": k, "size": sz, "saving": sv, "Z": Z} for k, (sz, sv, Z) in enumerate(per_k)],
    }, indent=2))
    print("Saved dead_layout61.json")


if __name__ == "__main__":
    main()
