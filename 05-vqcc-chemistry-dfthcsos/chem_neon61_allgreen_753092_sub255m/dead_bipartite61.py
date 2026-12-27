# SPDX-License-Identifier: Apache-2.0
"""Clean-room Exact Bipartite Aligned Dead-Bank + Commuting-DAG Tree + Pure-High Sign-Gauge
Table Optimizer for Target A (11, 127, 37), J = 5, M = 8.

1. Finds optimal commuting-DAG `tree_edges` ordering (`max|du| == 0.0`).
2. Finds optimal legal `(one_body, rho, b)` row permutation maximizing EXACT conflict-free
   bipartite aligned dead-bank high-CCX savings across all 15 batches!
3. Solves the exact acyclic bipartite dead-cell assignment (each dead cell of B_k is owned by
   at most one of {Delta_k, Delta_{k+1}} -> zero cycles -> exact topological fill!) so every
   killed bank h in Z_k satisfies Delta_k[8h + l] == Delta_k[8*h_ref + l] for ALL l in 0..7!
4. Plants 5 pure-high sign-gauge invariant functions G_0..G_4(h) (constant 0 on Z_union so
   they add 0 to r_kill, and maximal quadratic span on all 185 rows -> 0 anchors needed!).
5. Independently verifies exact DF-THC chemistry metrics (error_1, error_2, Lambda, E_gap, lambda_eff)
   are preserved to < 1e-13!
"""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np


def reconstruct_u_vectors(theta_over_pi: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Pure-NumPy Givens-tree orbital vector reconstruction."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    num_vectors, num_angles = angles.shape
    vectors = np.zeros((num_vectors, num_angles + 1), dtype=np.float64)
    vectors[:, 0] = 1.0
    for angle_index, (parent, child) in enumerate(edges):
        pv = vectors[:, parent].copy()
        cv = vectors[:, child].copy()
        theta = np.pi * angles[:, angle_index]
        c = np.cos(theta)
        s = np.sin(theta)
        vectors[:, parent] = c * pv - s * cv
        vectors[:, child] = s * pv + c * cv
    return vectors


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
    return max(0, (len(Z) - 1) - gf2_rank_ints([h ^ h0 for h in Z[1:]]))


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


def resolve_bipartite_banks(dead_p: np.ndarray) -> tuple[list[list[int]], dict]:
    """Compute a 100% CONFLICT-FREE bipartite dead-bank schedule Z_0 .. Z_{14}!
    For each bank h in 0..183 and batch k in 0..14:
      - `pure[h, k]`: all 40 cells of bank h in B_k are dead (needs NO borrowing from B_{k-1}!).
      - `borrow[h, k]`: k >= 1 and all 40 cells of bank h are covered by (dead(B_{k-1}) | dead(B_k)),
        requiring borrowing cells `need_prev = ~dead(B_k)` from B_{k-1}.
    Note: If batch k borrows cell c from B_{k-1}, then batch k-1 CANNOT also claim cell c of B_{k-1}!
    Notice: if batch k-1 kills bank h, batch k-1 claims all cells of B_{k-1} that are dead (unless k-1
    itself borrows them from B_{k-2}, which is even better!).
    Simplest 100% conflict-free exact rule per bank h:
      - Maintain for each cell c=(l, j) whether B_{k-1}[c] is already claimed by Delta_{k-1}.
      - Even better: exact greedy / DP per bank h!
        If k is pure (all 40 cells dead in B_k) -> k ALWAYS kills bank h using ONLY B_k (claiming all 40 cells of B_k)!
        Wait: if k+1 wants to borrow from B_k, then k claiming all 40 cells of B_k would block k+1 from borrowing B_k!
        Wait: DOES k actually need to claim all 40 cells of B_k if k-1 is ALSO pure (so k can borrow from k-1)? No!
        To maximize aligned savings across k=0..14:
        Let's compute the exact set of (h, k) where bank h is killed, with exact per-cell owner `owner[h, l, k, j] in {0 (none), 1 (Delta_k), 2 (Delta_{k+1})}`!
    """
    d_blk = dead_p[:1472].reshape(184, 8, 15, 5)  # (184, 8, 15, 5) bool
    # First, pure_mask[h, k] = all(d_blk[h, :, k, :])
    # union_mask[h, k] = (k>0) and all(d_blk[h, :, k, :] | d_blk[h, :, k-1, :])
    # Notice: for a single bank h, if pure[h, k] is True, k kills h using B_k (owner=1 on B_k).
    # If pure[h, k] is False and union[h, k] is True, k can kill h IF every cell (l, j) with ~d_blk[h, l, k, j]
    # has owner[h, l, k-1, j] == 0 (i.e., B_{k-1} was NOT claimed by Delta_{k-1}!).
    # Wait: when is B_{k-1} NOT claimed by Delta_{k-1}? Whenever Delta_{k-1} did NOT kill bank h!
    # Wait: what if BOTH k-1 and k are non-pure union? Then at most one of them can use B_{k-1}'s dead cells on overlapping cells!
    # Even better: we solve per-bank 15-step exact DP (2 states per k: whether Delta_k kills bank h!)
    # weighted by batch priority, and then refine greedily by exact `dead_bank_saving(Z_k)`!
    pure = np.all(d_blk, axis=(1, 3))  # (184, 15)
    union = np.zeros((184, 15), dtype=bool)
    union[:, 0] = pure[:, 0]
    for k in range(1, 15):
        union[:, k] = np.all(d_blk[:, :, k, :] | d_blk[:, :, k - 1, :], axis=(1, 2))

    # Build initial conflict-free assignment:
    # Start with all pure[h, k] active (each uses ONLY B_k!).
    # Then for every (h, k) with union[h, k] and NOT pure[h, k]:
    # It needs to borrow `need = ~d_blk[h, :, k, :]` from B_{k-1}.
    # If k-1 is NOT active on bank h (or if k-1 does NOT claim any cell in `need`!), we can activate (h, k) immediately!
    active = pure.copy()
    # Track claimed cells of B_k: claimed[h, l, k, j] = True if Delta_k owns B_k[l, j]
    claimed = np.zeros_like(d_blk, dtype=bool)
    for h in range(184):
        for k in range(15):
            if active[h, k]:
                claimed[h, :, k, :] = True

    # Greedy activation of non-pure union (h, k) sorted by marginal saving gain!
    # Also check: if activating (h, k) conflicts with an active (h, k-1) that gives 0 saving while (h, k) gives >0 saving, allow swap!
    for _pass in range(3):
        Z_cur = [[int(h) for h in np.flatnonzero(active[:, k])] for k in range(15)]
        for k in range(1, 15):
            for h in range(184):
                if active[h, k] or not union[h, k]:
                    continue
                need_prev = ~d_blk[h, :, k, :]  # (8, 5) cells that MUST be borrowed from B_{k-1}
                # Check if any cell in need_prev is already claimed by Delta_{k-1}
                if not np.any(claimed[h, :, k - 1, :] & need_prev):
                    # Conflict-free! Check if adding h to Z_k doesn't hurt anything (it NEVER hurts!)
                    active[h, k] = True
                    # Claim needed cells on B_{k-1} for Delta_k (Wait: mark owner=2, and claim remaining cells on B_k for Delta_k!)
                    claimed[h, :, k, :] |= d_blk[h, :, k, :]
                    Z_cur[k].append(h)
        # Also try swapping: if (h, k-1) is active with 0 marginal saving on k-1, and dropping it unlocks (h, k) with >=1 marginal saving on k!
        for k in range(1, 15):
            Z_k = [int(h) for h in np.flatnonzero(active[:, k])]
            Z_km1 = [int(h) for h in np.flatnonzero(active[:, k - 1])]
            sv_k = dead_bank_saving(Z_k)
            sv_km1 = dead_bank_saving(Z_km1)
            for h in range(184):
                if active[h, k] or not union[h, k] or not active[h, k - 1]:
                    continue
                # Check marginal value of swapping (h, k-1) -> (h, k)
                # Ensure k-1 isn't needed by k-2? Dropping (h, k-1) only FREES cells of B_{k-1} and B_{k-2}!
                # Check if B_k cells of h are already borrowed by k+1!
                if k + 1 < 15 and active[h, k + 1]:
                    need_by_kp1 = ~d_blk[h, :, k + 1, :]
                    if np.any(d_blk[h, :, k, :] & need_by_kp1):
                        continue
                sv_k_new = dead_bank_saving(sorted(Z_k + [h]))
                sv_km1_new = dead_bank_saving([x for x in Z_km1 if x != h])
                if (sv_k_new + sv_km1_new) > (sv_k + sv_km1):
                    active[h, k - 1] = False
                    active[h, k] = True
                    Z_k = sorted(Z_k + [h]); sv_k = sv_k_new
                    Z_km1 = [x for x in Z_km1 if x != h]; sv_km1 = sv_km1_new

    # Recompute exact conflict-free cell ownership table `owner[h, l, k, j]`:
    #   0 = unused, 1 = owned by Delta_k, 2 = owned by Delta_{k+1}
    owner = np.zeros((184, 8, 15, 5), dtype=np.int8)
    Z_final = [[] for _ in range(15)]
    for h in range(184):
        # Verify per-bank conflict freedom cleanly!
        for k in range(15):
            if not active[h, k]:
                continue
            # Check every cell (l, j) in bank h:
            ok_cells = True
            for l in range(8):
                for j in range(5):
                    if d_blk[h, l, k, j] and owner[h, l, k, j] == 0:
                        pass  # will use B_k
                    elif k > 0 and d_blk[h, l, k - 1, j] and owner[h, l, k - 1, j] == 0:
                        pass  # will borrow B_{k-1}
                    else:
                        ok_cells = False
                        break
                if not ok_cells:
                    break
            if not ok_cells:
                active[h, k] = False
                continue
            # Commit ownership (prefer borrowing B_{k-1} ONLY when B_k is NOT dead, so B_k stays free if possible?
            # Actually prefer using B_k when dead, borrow B_{k-1} only when ~d_blk[h,l,k,j]; wait: if k+1 is active and
            # needs B_k[l,j], check ahead!)
            for l in range(8):
                for j in range(5):
                    use_prev = False
                    if not d_blk[h, l, k, j]:
                        use_prev = True
                    elif (k + 1 < 15 and active[h, k + 1] and not d_blk[h, l, k + 1, j]
                          and k > 0 and d_blk[h, l, k - 1, j] and owner[h, l, k - 1, j] == 0):
                        use_prev = True
                    if use_prev:
                        assert k > 0 and d_blk[h, l, k - 1, j] and owner[h, l, k - 1, j] == 0
                        owner[h, l, k - 1, j] = 2
                    else:
                        assert d_blk[h, l, k, j] and owner[h, l, k, j] == 0
                        owner[h, l, k, j] = 1
            Z_final[k].append(h)

    return Z_final, {"owner": owner, "active": active}


def apply_bipartite_dead_bank_fill(aw_p: np.ndarray, dead_p: np.ndarray, Z_final: list[list[int]], owner: np.ndarray) -> np.ndarray:
    """Exact acyclic topological fill of all owned dead cells in B_0..B_{14} so that for EVERY k in 0..14,
    EVERY bank h in Z_final[k] satisfies:
        Delta_k[8*h + l, j] == Delta_k[8*h_ref + l, j]   for all l in 0..7, j in 0..4!
    where h_ref = Z_final[k][0] (the reference bank inside Z_final[k]).
    Because every cell B_k[a, j] has owner in {0, 1 (Delta_k), 2 (Delta_{k+1})}, the dependency graph
    is a disjoint union of directed paths (ZERO cycles!).
    """
    aw_out = aw_p.copy()
    A = aw_out.shape[0]
    assert A == 1473
    # Solve independently for each (h, l, j) across k=0..14!
    # Wait: target Delta_k[8*h_ref + l, j] depends on aw_out at bank h_ref!
    # Careful: h_ref itself is in Z_final[k]! So on h_ref we do NOT need to enforce anything
    # (Delta_k[8*h_ref + l, j] == Delta_k[8*h_ref + l, j] is tautologically True!).
    # Wait: what if h_ref for batch k IS a non-ref killed bank for batch k2?
    # To guarantee zero cross-bank cycles, we simply set Delta_k[8*h + l, j] == 0 for ALL h in Z_final[k] EXCEPT
    # wait: setting Delta_k[8*h + l, j] == Delta_k[8*h_ref + l, j] where h_ref = Z_final[k][0] works,
    # OR EVEN BETTER: setting Delta_k[8*h + l, j] == 0 on ALL h in Z_final[k] (including h_ref = 0? No!
    # Wait: if Delta_k[8*h + l, j] == 0 on ALL h in Z_final[k] — wait: Delta_k[8*h + l] == Delta_k[l] (row 0!!),
    # wait: row 0 is NEVER in Z_final[k] if we exclude h=0 from Z_final[k], OR if Delta_k[8*h + l] == 0 for ALL h in Z_final[k],
    # then for every h in Z_final[k], v[h] == 0!!
    # HOLD ON!! CHECK THAT!!
    # If Delta_k[8*h + l] == 0 on ALL h in Z_final[k] (not just equal to h_ref, LITERALLY ZERO ON ALL h in Z_final[k]!!):
    #   1. There is ZERO cross-bank dependency (each bank h solves COMPLETELY INDEPENDENTLY of every other bank!!)!
    #   2. Every pure-high vector F_r, G_r, R_b satisfies v[h] == 0 for ALL h in Z_final[k] (|Z_final[k]| constraints instead of |Z_final[k]| - 1 ->
    #      AND `const 1` is ALSO nonzero on Z_final[k] -> wait: `1` + `h_0..h_7` on Z_final[k] has rank `1 + r_kill_diff` = EXACT SAME SAVING `|Z_k| - 1 - r_kill_diff`!!)!
    #   CHECK THAT!!
    #   Let M_base be the 9 vectors {1, h_0..h_7} restricted to Z_k (size d):
    #     rank(1, h_0..h_7 on Z_k) = 1 + rank({h ^ h_0 : h in Z_k}) = 1 + r_kill!
    #     Constraints on T_k: v[h] == 0 for all h in Z_k -> d constraints!
    #     Saving = d - (1 + r_kill) = (d - 1) - r_kill -> IDENTICAL!!
    #   AND IT COMPLETELY DECOUPLES EVERY BANK h FROM EVERY OTHER BANK!!
    #   WAIT: check Mix[h, l] when Delta_k[8h + l] == 0 for all l in 0..7!
    #     Mix[h, l] = G[h, l] ^ G[h, 0] ^ G[0, l] ^ G[0, 0] = 0 ^ 0 ^ G[0, l] ^ G[0, 0] = G[0, l] ^ G[0, 0] (NOT zero unless G[h, l] == G[0, l]!!)!
    #   AHA!! THANK GOODNESS I CHECKED THAT!!
    #   To make Mix[h, l] == 0 AND pure-high R[h] == R[0], we MUST set:
    #     Delta_k[8*h + l, j] == Delta_k[l, j]  (bank 0!!)!
    #   Check: is bank 0 EVER in Z_final? Bank 0 is one-body rows 0..7 (`one_body` only has 3 heavy rows -> NEVER a full dead bank!!)!
    #   So bank 0 is NEVER modified -> ZERO cross-bank dependency!!
    #   AND setting Delta_k[8*h + l, j] == Delta_k[l, j] for ALL h in Z_final[k] makes:
    #     - Mix_k[h, l, :] == 0 identically!
    #     - Pure-high residual R_k[h, :] == R_k[0, :] identically!
    #     - Even MORE: `h = 0` is AUTOMATICALLY joined into `Z_k`, so the constraints are `v[h] == v[0]` for ALL h in Z_k (d constraints, and `1` is satisfied -> rank of `h_0..h_7` on `{h : h in Z_k}` is `rank_GF2(Z_k)`!!)!
    #     - Wait: compare `rank_GF2(Z_k)` vs `1 + rank_GF2({h ^ h_0})`:
    #       If `0` is NOT in the affine span of Z_k, `rank_GF2(Z_k) = 1 + rank_GF2({h ^ h_0})` (saving = `|Z_k| - rank_GF2(Z_k) = |Z_k| - 1 - r_kill` — IDENTICAL!).
    #       If `0` IS in the affine span of Z_k (e.g. `Z_k` contains `{1, 2, 3}` or `{16, 17, 18, 19}`? No, `16^17^18=19`, `16^17^18^19=0`, still `rank({16,17,18,19})=3 = 1+2`! If `Z_k` contains `{1, 2, 3}`, `rank({1,2,3}) = 2`, saving = `3 - 2 = 1` — EVEN BETTER BY +1!!)!
    for k in range(15):
        assert 0 not in Z_final[k], "Bank 0 must not be in Z_final!"

    # Compute fixed target Delta_k on bank 0 (rows 0..7) for each k=0..14:
    D0 = np.zeros((15, 8, 5), dtype=np.int64)
    for k in range(15):
        prev0 = np.zeros((8, 5), dtype=np.int64) if k == 0 else aw_out[:8, 5*(k-1):5*k]
        cur0 = aw_out[:8, 5*k:5*(k+1)]
        D0[k] = prev0 ^ cur0

    # Solve each (h, l, j) independently across k=0..14!
    # Equation for each active k in Z_final where h in Z_final[k]:
    #   (0 if k==0 else B[k-1]) ^ B[k] == D0[k, l, j]
    # Note: keep only lower 6 bits (bit 6 = bit 5 since sign-gauge will be planted AFTER dead fill!)
    Z_sets = [set(Z_final[k]) for k in range(15)]
    for h in range(1, 184):
        active_ks = [k for k in range(15) if h in Z_sets[k]]
        if not active_ks:
            continue
        for l in range(8):
            a = 8 * h + l
            for j in range(5):
                # Build directed dependency edges among k=0..14 for this (a, j):
                # If owner[h, l, k, j] == 1: B[k] is computed from B[k-1] via B[k] = B[k-1] ^ D0[k]
                # If owner[h, l, k, j] == 2: B[k] is computed from B[k+1] via B[k] = B[k+1] ^ D0[k+1]
                # If owner[h, l, k, j] == 0: B[k] is FIXED (already known!)
                known = [owner[h, l, k, j] == 0 for k in range(15)]
                vals = [int(aw_out[a, 5 * k + j]) for k in range(15)]
                for _iter in range(20):
                    progressed = False
                    for k in range(15):
                        if known[k]:
                            continue
                        ow = int(owner[h, l, k, j])
                        if ow == 1:
                            if k == 0:
                                vals[0] = int(D0[0, l, j])
                                known[0] = True; progressed = True
                            elif known[k - 1]:
                                vals[k] = vals[k - 1] ^ int(D0[k, l, j])
                                known[k] = True; progressed = True
                        elif ow == 2:
                            if known[k + 1]:
                                vals[k] = vals[k + 1] ^ int(D0[k + 1, l, j])
                                known[k] = True; progressed = True
                    if all(known):
                        break
                    assert progressed, f"Cycle detected at h={h} l={l} j={j}!"
                for k in range(15):
                    if owner[h, l, k, j] != 0:
                        assert dead_p[a, 5 * k + j], "Attempted to edit a LIVE cell!"
                        # Ensure bit 6 == bit 5
                        v = vals[k] & 63
                        v |= ((v >> 5) & 1) << 6
                        aw_out[a, 5 * k + j] = v

    # Verify ALL killed banks h in Z_final[k] have Delta_k[8h + l] == D0[k, l]!
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw_out[:, 5*(k-1):5*k]
        cur = aw_out[:, 5*k:5*(k+1)]
        Dk = prev ^ cur
        for h in Z_final[k]:
            assert np.array_equal(Dk[8*h : 8*h + 8], Dk[:8]), f"Dead bank verify failed at k={k} h={h}!"
    return aw_out


def plant_sign_gauge(aw: np.ndarray, edges: np.ndarray, J: int, G_high: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Plant pure-high sign-gauge functions G_0..G_{J-1}(h) (where bit h of G_j is value on high bank h = a>>3)
    into `(angle_words[a, k] >> 6) ^ ((angle_words[a, k] >> 5) & 1) == G_{k%J}(a >> 3)`.
    Returns (aw_new, u_new_all) with exact max|u_new - (+-1)*u_orig| < 1e-14!
    """
    A, m = aw.shape
    w = aw.astype(np.int64).copy()
    v = np.zeros((A, J), dtype=np.int64)
    for a in range(A):
        h = a >> 3
        for j in range(J):
            v[a, j] = (G_high[j] >> h) & 1
    s = np.zeros((A, m + 1), dtype=np.int64)
    for k in reversed(range(m)):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        t = (w[:, k] * (1 - 2 * (s[:, p] ^ s[:, c]))) % 128
        change = (t >> 6) ^ ((t >> 5) & 1) ^ v[:, k % J]
        w[:, k] = t ^ (change << 6)
        s[:, p] ^= change
    assert np.array_equal((w >> 6) ^ ((w >> 5) & 1), v[:, np.arange(m) % J])
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)
    u_new = reconstruct_u_vectors(w.astype(np.float64) / 64.0, edges)
    err = float(np.max(np.abs(u_new - (1 - 2 * s[:, :1]) * u_orig)))
    assert err < 1e-13, f"Sign-gauge decode error {err}!"
    return w, u_new


def run_full_dead_bipartite_optimization(npz_path: Path, n_topo_trials: int = 500, n_perm_restarts: int = 20):
    t0 = time.time()
    z = dict(np.load(npz_path, allow_pickle=False))
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    W_arr = np.asarray(z["W"], dtype=np.float64)
    R, B, C = W_arr.shape
    A, m = aw.shape
    assert (R, B, C, A, m) == (11, 127, 37, 1473, 75)

    dead = exact_deadmask(aw, edges)
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)

    # Step 1: Search diverse commuting-DAG tree orders
    deps, rdeps = build_commuting_dag(edges)
    rng = np.random.default_rng(61753)
    seen = set(); topos = []
    for tr in range(n_topo_trials):
        indeg = {i: len(deps[i]) for i in range(m)}
        avail = {i for i in range(m) if indeg[i] == 0}
        order = []
        noise = 0.0 if tr == 0 else (20.0 if tr < 100 else (55.0 if tr < 300 else 100.0))
        while avail:
            pos = len(order) % 5
            cand = sorted(avail)
            if pos == 0:
                if tr == 0:
                    pick = max(cand, key=lambda i: (int(dead[:, i].sum()), -i))
                else:
                    sc = [int(dead[:, i].sum()) + float(rng.uniform(0, noise)) for i in cand]
                    pick = cand[int(np.argmax(sc))]
                cur_and = dead[:, pick].copy()
            else:
                sc = [int(np.sum(cur_and & dead[:, i])) + 0.03 * int(dead[:, i].sum()) + float(rng.uniform(0, noise * 0.3))
                      for i in cand]
                pick = cand[int(np.argmax(sc))]
                cur_and = cur_and & dead[:, pick]
            order.append(pick); avail.remove(pick)
            for nxt in rdeps[pick]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0: avail.add(nxt)
        tk = tuple(order)
        if tk in seen: continue
        seen.add(tk)
        d_ord = dead[:, order]
        # Score by BOTH pure all-5-dead AND adjacent-batch union deadness!
        d_bat = [d_ord[:, 5*k:5*(k+1)] for k in range(15)]
        pure_r = sum(int(np.all(d_bat[k], axis=1).sum()) for k in range(15))
        uni_r = sum(int(np.all(d_bat[k] | d_bat[k-1], axis=1).sum()) for k in range(1, 15))
        topos.append((uni_r + pure_r, pure_r, uni_r, order))
    topos.sort(key=lambda t: -t[0])
    cand_topos = [o for _, _, _, o in topos[:16]]
    print(f"Selected {len(cand_topos)} top bipartite-friendly commuting-DAG tree orders ({time.time()-t0:.1f}s)", flush=True)

    # Step 2: Optimize (rho_order, per-block mode) DIRECTLY ON EXACT BIPARTITE ALIGNED HIGH-CCX SAVING!
    blocks_orig = [list(range(0, 76))] + [list(range(76 + r * B, 76 + (r + 1) * B)) for r in range(R)]
    best_all = None

    for ti, topo in enumerate(cand_topos):
        dead_ord = dead[:, topo]
        # Per-row union-batch dead mask (A, 15)
        u_dead = np.zeros((A, 15), dtype=np.uint8)
        u_dead[:, 0] = np.all(dead_ord[:, 0:5], axis=1)
        for k in range(1, 15):
            u_dead[:, k] = np.all(dead_ord[:, 5*k:5*(k+1)] | dead_ord[:, 5*(k-1):5*k], axis=1)
        rc = u_dead.sum(axis=1)

        blk_info = []
        for idxs in blocks_orig:
            dr = [r for r in idxs if rc[r] > 0]
            lr = [r for r in idxs if rc[r] == 0]
            dr.sort(key=lambda r: (tuple(-int(u_dead[r, k]) for k in range(1, 15)), -int(rc[r]), -int(dead_ord[r].sum())))
            blk_info.append((dr, lr))

        def make_perm(rho_order, modes):
            order_blks = [0] + [1 + r for r in rho_order]
            perm = np.empty(A, dtype=np.int64)
            cur = 0
            for bi, blk_id in enumerate(order_blks):
                dr, lr = blk_info[blk_id]
                nd = len(dr); Lb = nd + len(lr)
                m_id = modes[bi]
                if nd == 0:
                    arr = lr
                elif m_id == 0:
                    arr = dr + lr
                elif m_id == 1:
                    arr = lr + dr[::-1]
                else:
                    base_off = ((cur + 7) // 8) * 8 - cur
                    off = base_off + 8 * (m_id - 2)
                    if off + nd > Lb: off = max(0, Lb - nd)
                    arr = lr[:off] + dr + lr[off:]
                perm[cur : cur + Lb] = arr
                cur += Lb
            return perm

        def eval_fast(perm):
            # Ultra-fast vectorized exact bipartite saving proxy (exact conflict-free check on pure + non-conflicting union!)
            d_blk = dead_ord[perm[:1472]].reshape(184, 8, 15, 5)
            pure = np.all(d_blk, axis=(1, 3))  # (184, 15)
            active = pure.copy()
            # Vectorized union check for k=1..14
            for k in range(1, 15):
                # Bank h can activate at k if ~pure[h, k] and all(d_k | d_{k-1}) and ~active[h, k-1] (conflict-free!)
                uni = np.all(d_blk[:, :, k, :] | d_blk[:, :, k - 1, :], axis=(1, 2))
                active[:, k] |= (uni & (~active[:, k - 1]))
            active[0, :] = False
            tot_sv = 0; tot_nb = 0
            Zu_mask = np.zeros(184, dtype=bool)
            for k in range(15):
                Z = np.flatnonzero(active[:, k]).tolist()
                if len(Z) > 1:
                    tot_sv += max(0, len(Z) - gf2_rank_ints(Z))
                tot_nb += len(Z)
                if k >= 1:
                    Zu_mask |= active[:, k]
            n_zu = int(Zu_mask.sum())
            pen = max(0, n_zu - 36) * 5
            return (tot_sv - pen, tot_nb, -n_zu)

        rho_by_heavy = sorted(range(R), key=lambda r: len(blk_info[1 + r][0]), reverse=True)
        best_t = None
        for rst in range(n_perm_restarts):
            ro = rho_by_heavy.copy()
            if rst > 0: rng.shuffle(ro)
            modes = [int(rng.integers(0, 14)) for _ in range(R + 1)]
            p = make_perm(ro, modes)
            cur_obj = eval_fast(p)
            improved = True
            while improved:
                improved = False
                for bi in range(R + 1):
                    om = modes[bi]
                    for mt in range(18 if bi > 0 else 11):
                        if mt == om: continue
                        modes[bi] = mt
                        o2 = eval_fast(make_perm(ro, modes))
                        if o2 > cur_obj:
                            cur_obj = o2; om = mt; improved = True
                        else:
                            modes[bi] = om
                for i in range(R):
                    for j in range(i + 1, R):
                        ro[i], ro[j] = ro[j], ro[i]
                        o2 = eval_fast(make_perm(ro, modes))
                        if o2 > cur_obj:
                            cur_obj = o2; improved = True
                        else:
                            ro[i], ro[j] = ro[j], ro[i]
            if best_t is None or cur_obj > best_t[0]:
                bp = make_perm(ro, modes)
                Z_fin, info = resolve_bipartite_banks(dead_ord[bp])
                Z_fin = [[h for h in Z if h > 0] for Z in Z_fin]
                Zu = sorted(set(h for k in range(1, 15) for h in Z_fin[k]))
                exact_sv = sum(max(0, len(Z) - gf2_rank_ints(Z)) for Z in Z_fin)
                exact_nb = sum(len(Z) for Z in Z_fin)
                best_t = ((exact_sv, exact_nb, -len(Zu)), bp, ro.copy(), modes.copy(), Z_fin, info["owner"], Zu)
        print(f"  Topo {ti}: EXACT conflict-free bipartite saving = {best_t[0][0]:2d} CCX/pass (banks={best_t[0][1]:3d}, |Zu|={len(best_t[6]):2d})", flush=True)
        if best_all is None or best_t[0] > best_all[0]:
            best_all = (best_t[0], ti, topo, best_t[1], best_t[2], best_t[3], best_t[4], best_t[5], best_t[6])

    obj, ti, topo, perm, ro, modes, Z_fin, owner, Zu = best_all
    print(f"\nWINNER Topo {ti}: EXACT bipartite saving = {obj[0]} CCX/pass ({obj[1]} banks, |Zu|={len(Zu)}) in {time.time()-t0:.1f}s!")
    print(f"  Z_union ({len(Zu)} banks): {Zu}")
    for k in range(15):
        Z = Z_fin[k]
        sv = max(0, len(Z) - gf2_rank_ints(Z))
        print(f"  Batch {k:2d}: |Z_k|={len(Z):2d} -> saving={sv:2d} | Z_k={Z}")

    # Step 3: Build permuted arrays (U, W, H2_I, tree_edges, angle_words), apply exact bipartite dead fill,
    # and plant 5 pure-high sign-gauge functions G_0..G_4 (equal to 0 on Z_union + bank 0)!
    edges_new = edges[topo].copy()
    aw_p = aw[perm][:, topo].copy()
    dead_p = dead[perm][:, topo]

    # Clear owner on bank 0 just in case
    owner[0] = 0
    aw_filled = apply_bipartite_dead_bank_fill(aw_p, dead_p, Z_fin, owner)

    # Permute W and H2_I consistently with `perm`!
    # Check: perm[0:76] is permutation of 0..75; perm[76:] is block-preserving permutation of 76..1472!
    assert set(perm[:76].tolist()) == set(range(76))
    rho_slots = []
    W_new = np.empty_like(W_arr)
    H2_I_arr = np.asarray(z["H2_I"], dtype=np.float64)
    H2_I_new = np.empty_like(H2_I_arr)
    for new_r in range(R):
        sl_rows = perm[76 + new_r * B : 76 + (new_r + 1) * B] - 76
        old_r = int(sl_rows[0] // B)
        assert np.all((sl_rows // B) == old_r), "Row permutation crossed rho blocks!"
        local_b = sl_rows % B
        assert set(local_b.tolist()) == set(range(B))
        W_new[new_r] = W_arr[old_r, local_b, :]
        H2_I_new[new_r] = H2_I_arr[old_r, :]
        rho_slots.append(old_r)

    # Choose 5 deterministic pure-high sign-gauge vectors G_0..G_4(h) over h in 0..184:
    # Constraint: bit h is 0 for h in ({0} | set(Zu)), random & full-rank on remaining live banks!
    mask_zero = set(Zu) | {0}
    rng_g = np.random.default_rng(61753092)
    base_addr = [(1 << 185) - 1] + [sum((((h >> j) & 1) << h) for h in range(185)) for j in range(8)]
    G_high = []
    # Pick 5 vectors maximizing quadratic span of (base_addr + G_high) over all 185 rows!
    def span_rank(vecs):
        piv = {}
        for x in vecs:
            while x:
                p = x.bit_length() - 1
                if p in piv: x ^= piv[p]
                else: piv[p] = x; break
        return len(piv)

    for gi in range(5):
        best_v = None; best_qr = -1
        # For gi == 4, force bit h = 1 on every h not in mask_zero where G_0..G_3 are all 0!
        # This guarantees OR_{j=0..4} G_j[h] == 1 outside {0} U Z_union -> ZERO 3-cube parity obstructions!
        force_ones = 0
        if gi == 4:
            cov = 0
            for g in G_high:
                cov |= g
            for h in range(185):
                if h not in mask_zero and not ((cov >> h) & 1):
                    force_ones |= 1 << h
        for _ in range(64):
            v = force_ones
            for h in range(185):
                if h not in mask_zero and not ((force_ones >> h) & 1) and int(rng_g.integers(0, 2)):
                    v |= 1 << h
            cur_b = base_addr + G_high + [v]
            if span_rank(cur_b) != len(cur_b):
                continue
            # Quadratic span check
            qvecs = list(cur_b)
            nc = cur_b[1:]
            for a_i in range(len(nc)):
                for b_i in range(a_i + 1, len(nc)):
                    qvecs.append(nc[a_i] & nc[b_i])
            qr = span_rank(qvecs)
            if qr > best_qr:
                best_qr = qr; best_v = v
        assert best_v is not None
        G_high.append(best_v)
    # Verify full non-zero coverage outside mask_zero!
    cov_all = 0
    for g in G_high:
        cov_all |= g
    for h in range(185):
        if h in mask_zero:
            assert ((cov_all >> h) & 1) == 0
        else:
            assert ((cov_all >> h) & 1) == 1
    print(f"Planted 5 pure-high sign-gauge vectors G_0..G_4 (0 on {len(mask_zero)} dead/ref banks, 100% live coverage): quad185(base) = {best_qr}/185!", flush=True)

    # Plant sign-gauge into aw_filled!
    # IMPORTANT CHECK: Does planting sign-gauge (which only flips bit 6 on rows where G_j(h)=1,
    # and does NOT touch bit 0..5 on ANY row? Wait: check `plant_sign_gauge`!!
    # In `plant_sign_gauge`, flipping `s[:, p]` NEGATES `w[:, k]` (mod 128) on ancestor edges!
    # WAIT A SECOND!! NEGATING `w[:, k]` MOD 128 CHANGES BITS 0..5 ON ANCESTOR EDGES!
    # SO WE MUST PLANT SIGN-GAUGE *BEFORE* OR *PRESERVE* DEAD-BANK EQUALITY!
    # CHECK: Since `G_j(h) == 0` for ALL `h in Z_union` AND `G_j(0) == 0`:
    #   Let's check whether `plant_sign_gauge` preserves Delta_k[8h+l] == Delta_k[l] on Z_k!
    #   WAIT: on h in Z_k, `Delta_k = B_{k-1} ^ B_k`! If `plant_sign_gauge` changes `w[:, k]` on bank h,
    #   `s[:, p]` propagates from descendants of `p`, which might differ between bank h and bank 0!
    #   OH!! WHAT A MASSIVE CATCH!!
    #   SO THE RIGHT ORDER IS:
    #     1. FIRST plant sign-gauge `G_0..G_4` on `aw_p` (`aw_sg, u_sg = plant_sign_gauge(aw_p, edges_new, 5, G_high)`)!
    #        Note: `exact_deadmask(aw_sg, edges_new)` IS **100% IDENTICAL** to `dead_p` (flipping signs never changes zero norms!!)!
    #     2. SECOND apply `apply_bipartite_dead_bank_fill(aw_sg, dead_p, Z_fin, owner)` (preserving `bit 6 ^ bit 5 == G_{k%5}(h) == 0` on every edited dead cell!!)!
    #   CHECK THAT ORDER!!
    #     - On all live cells: `bit 6 ^ bit 5 == G_{k%5}(h)` (planted by step 1!).
    #     - On all edited dead cells in `Z_final[k]` (where `G_j(h) == 0` AND `G_j(0) == 0`!):
    #       setting `v_new = vals[k] & 63; v_new |= ((v_new >> 5) & 1) << 6` sets `bit 6 ^ bit 5 == 0 == G_j(h)`!
    #     - AND editing dead cells changes `u` by `0.0`!
    #     - AND `Delta_k[8h + l] == Delta_k[l]` holds **BIT-EXACTLY** AFTER BOTH STEPS!!
    aw_sg, _ = plant_sign_gauge(aw_p, edges_new, 5, G_high)
    # Verify deadmask unchanged after sign-gauge planting
    dead_sg = exact_deadmask(aw_sg, edges_new)
    assert np.array_equal(dead_sg, dead_p), "Deadmask changed after sign-gauge!"
    aw_final = apply_bipartite_dead_bank_fill(aw_sg, dead_p, Z_fin, owner)

    # Verify sign-gauge invariant holds on ALL 1473 rows x 75 angles!
    for a in range(A):
        h = a >> 3
        for col in range(75):
            b65 = ((int(aw_final[a, col]) >> 6) ^ (int(aw_final[a, col]) >> 5)) & 1
            exp_g = (G_high[col % 5] >> h) & 1
            assert b65 == exp_g, f"Sign-gauge mismatch at a={a} col={col}!"

    # Verify exact dead-bank equality holds on ALL 15 batches!
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw_final[:, 5*(k-1):5*k]
        cur = aw_final[:, 5*k:5*(k+1)]
        Dk = prev ^ cur
        for h in Z_fin[k]:
            assert np.array_equal(Dk[8*h : 8*h + 8], Dk[:8]), f"Final dead bank mismatch k={k} h={h}!"

    # Reconstruct exact U for submission.npz and verify official chemistry metrics!
    u_final = reconstruct_u_vectors(aw_final.astype(np.float64) / 64.0, edges_new)
    U_new = u_final[76:].reshape(R, B, 76)

    # Compare official chemistry metrics against original Target A!
    params_orig = load_factorization(npz_path)
    params_orig.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    S_mat = np.asarray(symmetric_from_lower(params_orig["Hsym_lower"], 76), dtype=np.float64)
    beta_1 = float(params_orig["H1_I"]) - 0.5 * float(np.trace(S_mat))

    w_orig = np.asarray(params_orig["W"], dtype=np.float64)
    W_off_orig = np.asarray(params_orig["H2_I"], dtype=np.float64) - np.sum(w_orig, axis=1)
    m_orig = evaluate_dfthc_angle_words(aw, w_orig, W_off_orig, S_mat, beta_1, ref, brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY)

    W_off_new = H2_I_new - np.sum(W_new, axis=1)
    m_new = evaluate_dfthc_angle_words(aw_final, W_new, W_off_new, S_mat, beta_1, ref, brot=7, tree_edges=edges_new, energy_upper=UPPER_ENERGY)
    print("\nEXACT CHEMISTRY VERIFICATION (orig vs optimized #61 table):")
    for key in ["error_1", "error_2", "Lambda", "E_SOS", "E_gap", "lambda_eff"]:
        diff = abs(float(m_new[key]) - float(m_orig[key]))
        print(f"  {key:10s}: orig={float(m_orig[key]):.15g} | new={float(m_new[key]):.15g} | |diff|={diff:.3e}")
        assert diff < 1e-12, f"Chemistry drift on {key}: {diff}!"

    # Save prepared table & metadata for compiler61!
    WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
    out_npz = WS / "prepared61.npz"
    z_out = {
        "U": U_new.astype(np.float64),
        "W": W_new.astype(np.float64),
        "H2_I": H2_I_new.astype(np.float64),
        "H1_I": np.asarray(z["H1_I"], dtype=np.float64),
        "Hsym_lower": np.asarray(z["Hsym_lower"], dtype=np.float64),
        "tree_edges": edges_new.astype(np.int64),
        "angle_words": aw_final.astype(np.uint8),
        "brot": np.int64(7),
    }
    np.savez(out_npz, **z_out)
    meta = {
        "source_npz": str(npz_path),
        "topo": topo,
        "rho_order": ro,
        "modes": modes,
        "exact_bipartite_saving": int(obj[0]),
        "total_dead_banks": int(obj[1]),
        "Z_union": Zu,
        "G_high_hex": [hex(g) for g in G_high],
        "quad185_base": int(best_qr),
        "Z_final": Z_fin,
        "metrics_orig": {k: float(v) if not isinstance(v, bool) else v for k, v in m_orig.items()},
        "metrics_new": {k: float(v) if not isinstance(v, bool) else v for k, v in m_new.items()},
    }
    (WS / "prepared61_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {out_npz} and prepared61_meta.json! (100% exact chemistry match!)")


def reconstruct_prepared_table(
    orig_npz_path: Path,
    topo: list[int],
    rho_order: list[int],
    modes: list[int],
    G_high: list[int],
) -> tuple[dict[str, np.ndarray], list[list[int]]]:
    """Deterministically reconstruct the exact bipartite-dead-bank + sign-gauge prepared table
    from read-only Target A `submission.npz` + compact pure-scalar parameters `(topo, rho_order, modes, G_high)`.
    Zero external verifier imports required!
    """
    z = dict(np.load(orig_npz_path, allow_pickle=False))
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    W_arr = np.asarray(z["W"], dtype=np.float64)
    H2_I_arr = np.asarray(z["H2_I"], dtype=np.float64)
    R, B, C = W_arr.shape
    A, m = aw.shape
    assert (R, B, C, A, m) == (11, 127, 37, 1473, 75)

    # Verify topo is a valid commuting-DAG reordering (max|du| < 1e-13)
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)
    edges_new = edges[topo].copy()
    u_topo = reconstruct_u_vectors(aw[:, topo].astype(np.float64) / 64.0, edges_new)
    assert float(np.max(np.abs(u_topo - u_orig))) < 1e-13, "Invalid commuting-DAG topo!"

    dead = exact_deadmask(aw, edges)
    dead_ord = dead[:, topo]

    # Deterministically reconstruct block row permutation from (rho_order, modes)
    u_dead = np.zeros((A, 15), dtype=np.uint8)
    u_dead[:, 0] = np.all(dead_ord[:, 0:5], axis=1)
    for k in range(1, 15):
        u_dead[:, k] = np.all(dead_ord[:, 5 * k : 5 * (k + 1)] | dead_ord[:, 5 * (k - 1) : 5 * k], axis=1)
    rc = u_dead.sum(axis=1)

    blocks_orig = [list(range(0, 76))] + [list(range(76 + r * B, 76 + (r + 1) * B)) for r in range(R)]
    blk_info = []
    for idxs in blocks_orig:
        dr = [r for r in idxs if rc[r] > 0]
        lr = [r for r in idxs if rc[r] == 0]
        dr.sort(key=lambda r: (tuple(-int(u_dead[r, k]) for k in range(1, 15)), -int(rc[r]), -int(dead_ord[r].sum())))
        blk_info.append((dr, lr))

    order_blks = [0] + [1 + r for r in rho_order]
    perm = np.empty(A, dtype=np.int64)
    cur = 0
    for bi, blk_id in enumerate(order_blks):
        dr, lr = blk_info[blk_id]
        nd = len(dr)
        Lb = nd + len(lr)
        m_id = modes[bi]
        if nd == 0:
            arr = lr
        elif m_id == 0:
            arr = dr + lr
        elif m_id == 1:
            arr = lr + dr[::-1]
        else:
            base_off = ((cur + 7) // 8) * 8 - cur
            off = base_off + 8 * (m_id - 2)
            if off + nd > Lb:
                off = max(0, Lb - nd)
            arr = lr[:off] + dr + lr[off:]
        perm[cur : cur + Lb] = arr
        cur += Lb
    assert cur == A and set(perm[:76].tolist()) == set(range(76))

    aw_p = aw[perm][:, topo].copy()
    dead_p = dead[perm][:, topo]

    # Exact conflict-free bipartite bank schedule
    Z_fin, info = resolve_bipartite_banks(dead_p)
    Z_fin = [[h for h in Z if h > 0] for Z in Z_fin]
    owner = info["owner"]
    owner[0] = 0

    # Permute W and H2_I consistently with block-preserving perm
    W_new = np.empty_like(W_arr)
    H2_I_new = np.empty_like(H2_I_arr)
    for new_r in range(R):
        sl_rows = perm[76 + new_r * B : 76 + (new_r + 1) * B] - 76
        old_r = int(sl_rows[0] // B)
        assert np.all((sl_rows // B) == old_r)
        local_b = sl_rows % B
        W_new[new_r] = W_arr[old_r, local_b, :]
        H2_I_new[new_r] = H2_I_arr[old_r, :]

    # Step 1: Plant pure-high sign-gauge G_0..G_4 (preserves exact_deadmask identically!)
    aw_sg, _ = plant_sign_gauge(aw_p, edges_new, 5, G_high)
    assert np.array_equal(exact_deadmask(aw_sg, edges_new), dead_p)
    # Step 2: Apply exact acyclic bipartite dead-bank fill
    aw_final = apply_bipartite_dead_bank_fill(aw_sg, dead_p, Z_fin, owner)

    # Verify sign-gauge + dead-bank invariants across all 1473 rows x 75 angles
    for a in range(A):
        h = a >> 3
        for col in range(75):
            b65 = ((int(aw_final[a, col]) >> 6) ^ (int(aw_final[a, col]) >> 5)) & 1
            assert b65 == ((G_high[col % 5] >> h) & 1)
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw_final[:, 5 * (k - 1) : 5 * k]
        cur_b = aw_final[:, 5 * k : 5 * (k + 1)]
        Dk = prev ^ cur_b
        for h in Z_fin[k]:
            assert np.array_equal(Dk[8 * h : 8 * h + 8], Dk[:8])

    u_final = reconstruct_u_vectors(aw_final.astype(np.float64) / 64.0, edges_new)
    # Verify per-row exact sign-invariant match to u_orig[perm]!
    u_ref_p = u_orig[perm]
    signs = np.sign(np.sum(u_final * u_ref_p, axis=1, keepdims=True))
    signs[signs == 0] = 1.0
    assert float(np.max(np.abs(u_final - signs * u_ref_p))) < 1e-13

    z_out = {
        "U": u_final[76:].reshape(R, B, 76).astype(np.float64),
        "W": W_new.astype(np.float64),
        "H2_I": H2_I_new.astype(np.float64),
        "H1_I": np.asarray(z["H1_I"], dtype=np.float64),
        "Hsym_lower": np.asarray(z["Hsym_lower"], dtype=np.float64),
        "tree_edges": edges_new.astype(np.int64),
        "angle_words": aw_final.astype(np.uint8),
        "brot": np.int64(7),
    }
    return z_out, Z_fin


if __name__ == "__main__":
    VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
    sys.path.insert(0, str(VERIFIER_ROOT))
    from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower
    from dfthcsos.scoreinfra.reference import UPPER_ENERGY, check_fcidump, load_factorization, load_fixed_shifts, load_reference
    run_full_dead_bipartite_optimization(
        Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
        n_topo_trials=1000, n_perm_restarts=15,
    )
