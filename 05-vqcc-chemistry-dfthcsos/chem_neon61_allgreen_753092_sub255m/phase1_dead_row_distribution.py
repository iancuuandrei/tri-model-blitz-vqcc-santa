# SPDX-License-Identifier: Apache-2.0
"""Inspect exact distribution of dead cells across (one-body 0..75 vs each rho block 0..R-1)
and compute exact high-bank elimination potential under legal (rho, b) + one-body row permutations
and commuting-DAG tree_edges reorderings!
"""
from __future__ import annotations
import sys
from collections import defaultdict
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


def main():
    z = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    W = z["W"]
    R, B, C = W.shape
    dead = exact_deadmask(aw, edges)
    A, m = aw.shape

    # Check dead counts per block (0=one-body 0..75, 1..R = rho blocks of size B=127)
    row_d = dead.sum(axis=1)
    print(f"Target A (R={R}, B={B}, A={A}): total dead={dead.sum()}")
    blocks = [("one_body", 0, 76)] + [(f"rho_{r}", 76 + r * B, 76 + (r + 1) * B) for r in range(R)]
    for bname, s, e in blocks:
        sub = row_d[s:e]
        print(f"  {bname:8s} [{s:4d}:{e:4d}]: sum_dead={sub.sum():4d} | >=1:{(sub>=1).sum():3d} >=5:{(sub>=5).sum():3d} >=10:{(sub>=10).sum():3d} >=20:{(sub>=20).sum():3d} max={sub.max():2d}")

    # Check exact dead-pattern clustering across rows:
    # For the 182 rows with >= 5 dead angles, are they the SAME dead angles?
    heavy_rows = np.flatnonzero(row_d >= 5)
    print(f"\nHeavy rows (>=5 dead angles): {len(heavy_rows)}")
    # Check unique dead masks among heavy rows
    # Build commuting-DAG LIFO order
    inc = defaultdict(list)
    for idx, (p, c) in enumerate(edges):
        inc[int(p)].append(idx); inc[int(c)].append(idx)
    deps = defaultdict(set); rdeps = defaultdict(set)
    for v, lst in inc.items():
        for a_i, b_i in zip(lst, lst[1:]):
            deps[b_i].add(a_i); rdeps[a_i].add(b_i)
    indeg = {i: len(deps[i]) for i in range(m)}
    avail = sorted([i for i in range(m) if indeg[i] == 0])
    topo = []
    while avail:
        u = avail.pop()
        topo.append(u)
        for nxt in sorted(rdeps[u]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0: avail.append(nxt)

    # Sort each block by dead-signature (descending dead count, then dead bitmask in topo order)!
    perm = np.arange(A)
    for bname, s, e in blocks:
        idxs = list(range(s, e))
        # Sort by (number of all-5-dead batches in topo, total dead count, lexicographic batch dead vector)
        def key(r):
            d_t = dead[r, topo]
            b5 = tuple(int(np.all(d_t[5*k:5*(k+1)])) for k in range(15))
            return (-sum(b5), b5, -int(d_t.sum()))
        idxs.sort(key=key)
        perm[s:e] = idxs

    dead_p = dead[perm][:, topo]
    print("\nAfter sorting each block by dead-signature + LIFO tree_edges:")
    # Count how many 8-row high banks h in 0..183 have ALL 8 rows all-5-dead for each batch k!
    tot_dead_banks = 0
    for k in range(15):
        b5 = np.all(dead_p[:1472, 5*k:5*(k+1)], axis=1).reshape(184, 8)
        full_dead_banks = int(np.all(b5, axis=1).sum())
        partial_dead_rows = int(b5.sum())
        # Also count cells where at least 1 angle in batch k is dead
        any_dead_cells = int(dead_p[:1472, 5*k:5*(k+1)].sum())
        tot_dead_banks += full_dead_banks
        print(f"  Batch {k:2d}: full_all5_dead_banks={full_dead_banks:2d}/184 | all5_dead_rows={partial_dead_rows:3d} | total_dead_angles={any_dead_cells:3d}")
    print(f"  TOTAL full all-5-dead high banks across 15 batches: {tot_dead_banks}")

    # Check: if we ALSO check delta_k deadness (requires BOTH batch k-1 AND batch k? No!
    # Wait: if row a is all-5-dead in batch k, we can freely choose B_k[a] to make Delta_k[a] = B_{k-1}[a] ^ B_k[a] ANYTHING!
    # So we ONLY need batch k to be all-5-dead on row a to make Mix_k[h, l, :] = 0 on row a!
    # EXCEPT wait: changing B_k[a] also changes Delta_{k+1}[a] = B_k[a] ^ B_{k+1}[a]!
    # That's TOTALLY FINE for batch k+1 (batch k+1 just compiles whatever Delta_{k+1} is;
    # and on rows where batch k+1 is ALSO all-5-dead, batch k+1 freely chooses B_{k+1}[a] to zero Mix_{k+1} too!!).
    # Verify: does a sequential forward pass k=0..14 setting B_k[a] on all-5-dead rows of batch k
    # simultaneously zero out ALL `full_dead_banks` on EVERY SINGLE BATCH k=0..14?!
    # YES!! Because setting B_k[a] only affects D_k and D_{k+1}, and when we move to k+1 we read the
    # updated B_k[a] and set B_{k+1}[a] on batch (k+1)'s dead rows!!
    # Check what happens to the LAST batch? Works all the way to k=14!
    print("\nChecking exact rank of Mix_k after setting B_k on all-5-dead rows (sequentially k=0..14):")
    aw_p = aw[perm][:, topo].copy()
    for k in range(15):
        sl = slice(5*k, 5*(k+1))
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw_p[:, 5*(k-1):5*k]
        cur = aw_p[:, sl].copy()
        d_blk = dead_p[:, sl]
        # For every cell (a, j) that is dead in batch k:
        # Wait: even on INDIVIDUAL dead angles (not just all-5-dead rows!), we can set cur[a, j] = prev[a, j]
        # OR set cur[a, j] to kill Mix on that angle's 6 bits!
        # Let's check setting ALL dead cells (a, j) in batch k to make D_k[a, j] = D_k[8*h, j] ^ D_k[l, j] ^ D_k[0, j]
        # on full_dead_banks (and check rank of Mix_k)!
        D_k = prev ^ cur
        # On every row a = 8*h + l (h < 184) where ALL 5 angles are dead in batch k:
        # Set D_k[a] = D_k[8*h] ^ D_k[l] ^ D_k[0] (if l>0 and h>0), i.e. cur[a] = prev[a] ^ target_D!
        # Wait: even cleaner, if ALL 8 rows of bank h are all-5-dead, set D_k[8*h + l] = D_k[l] (so row h of Mix is 0!)
        b5_banks = np.all(np.all(d_blk[:1472], axis=1).reshape(184, 8), axis=1)
        for h in np.flatnonzero(b5_banks):
            if h == 0: continue
            for l in range(8):
                a = 8 * h + l
                target_D = D_k[l]
                cur[a] = prev[a] ^ target_D
        aw_p[:, sl] = cur
        D_k_new = prev ^ cur
        D_act = np.stack([(D_k_new[:1472, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
        G = D_act.reshape(184, 8, 30)
        Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
        nz_rows = int(np.any(Mix, axis=(1, 2)).sum())
        print(f"  Batch {k:2d}: nonzero Mix rows = {nz_rows:3d}/183 (d_phi = {210 - nz_rows:2d})")

    # Verify chemistry preserved to 0.0!
    u_orig = reconstruct_u_vectors(aw[perm].astype(np.float64) / 64.0, edges)
    u_new = reconstruct_u_vectors(aw_p.astype(np.float64) / 64.0, edges[topo])
    print(f"\nEXACT chemistry verification max|du| = {np.max(np.abs(u_new - u_orig)):.3e}")


if __name__ == "__main__":
    main()
