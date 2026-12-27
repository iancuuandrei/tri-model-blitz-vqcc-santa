# SPDX-License-Identifier: Apache-2.0
"""Audit the exact subtree structure and batch-packing potential of the 5,994 dead cells
in Target A (11,127,37) and 6,907 dead cells in Target B (28,63,24,columns).
Also test:
  1. Valid topological reorderings of tree_edges (DFS subtree packing vs BFS).
  2. How many full 5-angle batches become dead on the same rows!
  3. Whether setting dead cells to match previous batch (Delta=0) or arbitrary values reduces
     per-batch active rank or mixed rank H_mix!
  4. Whether Target A's 5,994 dead cells can break W=95 (d=20) or even W=90!
"""
from __future__ import annotations
import sys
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


def dfs_order_edges(edges: np.ndarray) -> list[int]:
    """Return a valid parent-before-child permutation of edge indices packing subtrees contiguously!"""
    children = defaultdict(list)
    for idx, (p, c) in enumerate(edges):
        children[int(p)].append((int(c), idx))
    # Sort children by subtree size so compact subtrees group cleanly
    def sz(u):
        return 1 + sum(sz(v) for v, _ in children[u])
    order = []
    def dfs(u):
        ch = sorted(children[u], key=lambda t: sz(t[0]))
        for v, idx in ch:
            order.append(idx)
            dfs(v)
    dfs(0)
    assert len(order) == len(edges)
    # Verify parent-before-child validity
    visited = {0}
    for idx in order:
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        assert p in visited and c not in visited
        visited.add(c)
    return order


def inspect_dead(name: str, path: str):
    z = np.load(path, allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    dead = exact_deadmask(aw, edges)
    A, m = aw.shape

    # Check if DFS reordering preserves decoded u EXACTLY (Note: Givens rotations sharing a vertex do NOT commute!
    # Wait: edges sharing the SAME parent p DO NOT commute! Only disjoint subtrees commute!
    # Let's check exact max|du| for DFS order!)
    order_dfs = dfs_order_edges(edges)
    denom = 64.0
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / denom, edges)
    u_dfs = reconstruct_u_vectors(aw[:, order_dfs].astype(np.float64) / denom, edges[order_dfs])
    print(f"\n=== {name} (A={A}) ===")
    print(f"  DFS reorder max|du| = {np.max(np.abs(u_dfs - u_orig)):.3e}")

    # Check TRUE valid commutativity: edges (p, c1) and (p, c2) with the SAME parent p do NOT commute,
    # while edges in disjoint subtrees (after their ancestor edge) DO commute!
    # Build exact DAG of non-commuting pairs: edge i < j cannot swap if they share ANY vertex!
    # Wait: in a rooted tree, edge i=(p, c) touches p and c. So for any vertex p, all edges incident to p
    # must stay in their EXACT relative order!
    # Verify that preserving relative order of incident edges at every vertex gives EXACT max|du| == 0!
    incident_order = defaultdict(list)
    for idx, (p, c) in enumerate(edges):
        incident_order[int(p)].append(idx)
        incident_order[int(c)].append(idx)
    deps = defaultdict(set)
    rdeps = defaultdict(set)
    for v, lst in incident_order.items():
        for a_i, b_i in zip(lst, lst[1:]):
            deps[b_i].add(a_i)
            rdeps[a_i].add(b_i)
    # Generate a DFS-like topological order respecting ALL vertex incident orders
    indeg = {i: len(deps[i]) for i in range(m)}
    avail = sorted([i for i in range(m) if indeg[i] == 0])
    topo = []
    # Prefer deepest / most-dead-correlated available edge
    while avail:
        # pick last (LIFO = DFS!)
        u = avail.pop()
        topo.append(u)
        for nxt in sorted(rdeps[u]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                avail.append(nxt)
    u_topo = reconstruct_u_vectors(aw[:, topo].astype(np.float64) / denom, edges[topo])
    print(f"  Exact commuting-DAG LIFO reorder max|du| = {np.max(np.abs(u_topo - u_orig)):.3e}")

    # Check dead-row overlap in original order vs commuting-DAG LIFO order at J=5:
    for label, ord_idx in [("orig", list(range(m))), ("lifo", topo)]:
        d_ord = dead[:, ord_idx]
        all5_counts = []
        any_counts = []
        tot_counts = []
        for k in range(15):
            blk = d_ord[:, 5*k : 5*(k+1)]
            all5_counts.append(int(np.all(blk, axis=1).sum()))
            any_counts.append(int(np.any(blk, axis=1).sum()))
            tot_counts.append(int(blk.sum()))
        print(f"  [{label}] J=5 per-batch all-5-dead rows: {all5_counts} (sum={sum(all5_counts)})")
        print(f"  [{label}] J=5 per-batch total dead cells: {tot_counts} (sum={sum(tot_counts)})")

    # Check pairwise dead overlap: for every pair of angles (i, j), how many rows are dead in BOTH?
    # And how many rows have >= 5 dead angles ANYWHERE in the 75 angles?
    row_dead_cnt = dead.sum(axis=1)
    print(f"  Rows with >=1 dead angle: {(row_dead_cnt>=1).sum()}, >=5 dead: {(row_dead_cnt>=5).sum()}, >=10 dead: {(row_dead_cnt>=10).sum()}, max dead/row: {row_dead_cnt.max()}")


if __name__ == "__main__":
    inspect_dead("TargetA_11_127_37", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")
    inspect_dead("TargetB_28_63_24_col", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz")
