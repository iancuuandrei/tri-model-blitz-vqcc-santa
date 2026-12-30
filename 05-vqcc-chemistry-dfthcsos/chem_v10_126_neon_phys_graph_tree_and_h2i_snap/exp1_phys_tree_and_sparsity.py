# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 1: FeMoCo Physical Spatial/Exchange-Graph Givens Trees (T_phys) & Bit-Width Collapse.

Extracts FeMoCo's clean-room orbital-interaction graph from H1_THC and M.npy (mmap),
builds a family of physical spatial/exchange/co-support Givens trees, and measures:
  1. Exact 7-bit direct snap e2_snap, don't-care-zeroed snap e2_dc_snap,
     conditional Cholesky PSD W refit e2_psd, and matched CPU post-sweep e2_sweep
     on 15/95/29 (12.48 mHa), 24/63/24 (13.47 mHa), and 11/127/37 (12.52 mHa).
  2. Exact per-edge |theta| distributions, bit-plane entropy, zero fractions,
     count of edges with |theta| < pi/16 (3-bit) or < pi/8 (4-bit) or q==0 (>75%),
     and exact M16/M8 mixed ranks under legal topological batching.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from guard126 import (
    D,
    DIR_100,
    DIR_105,
    DIR_106,
    N,
    ROOT,
    SCALE,
    STEP,
    TRIL_I,
    TRIL_J,
    M_frobenius_sq,
    audit_mixed_ranks,
    build_Y_flat,
    cpu_psd_refit,
    decode_words,
    encode_canonical_angles,
    fast_e2_mHa,
    load_M_mmap,
    load_checkpoint_11_127_37_cont,
    load_context,
    load_fixed_shifts,
    load_h1_thc,
    peak_rss_bytes,
    save_json,
    theta_to_canonical_words,
    unpack_sym,
    validate_tree,
    words_to_signed,
)
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# 1. Clean-Room Physical Orbital-Interaction Graph Extraction
# ---------------------------------------------------------------------------


def extract_physical_graphs(M_mmap: np.ndarray, h1_thc: np.ndarray, S: np.ndarray) -> dict[str, np.ndarray]:
    """Extract 76x76 physical orbital interaction matrices cleanly from M.npy (mmap) & h1_thc."""
    K_exch = np.zeros((N, N), dtype=np.float64)
    C_eri = np.zeros((N, N), dtype=np.float64)
    J_coul = np.zeros((N, N), dtype=np.float64)

    diag_idx = np.flatnonzero(TRIL_I == TRIL_J)
    # Stream M_mmap in chunks to compute exact diagonal and row norms (low RSS)
    m_diag = np.empty(D, dtype=np.float64)
    m_row_norm = np.empty(D, dtype=np.float64)
    for s in range(0, D, 256):
        e = min(D, s + 256)
        blk = np.asarray(M_mmap[s:e, :], dtype=np.float64)
        for k in range(s, e):
            m_diag[k] = blk[k - s, k]
        m_row_norm[s:e] = np.linalg.norm(blk, axis=1)

    for k in range(D):
        i, j = int(TRIL_I[k]), int(TRIL_J[k])
        if i != j:
            # M[k,k] = 2 * (ij|ij) exactly (shift S only touches I==J)
            K_exch[i, j] = K_exch[j, i] = 0.5 * abs(m_diag[k])
            C_eri[i, j] = C_eri[j, i] = m_row_norm[k] / math.sqrt(2.0)

    # Coulomb J_{ij} = (ii|jj) = M[diag(i), diag(j)] - 0.5*(S[i,i] + S[j,j])
    M_dd = np.asarray(M_mmap[np.ix_(diag_idx, diag_idx)], dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j:
                J_coul[i, j] = abs(M_dd[i, j] - 0.5 * (S[i, i] + S[j, j]))

    H1_abs = np.abs(h1_thc)
    np.fill_diagonal(H1_abs, 0.0)

    def norm01(mat: np.ndarray) -> np.ndarray:
        mx = float(np.max(mat))
        return mat / mx if mx > 0 else mat.copy()

    # Combined pure-physics affinity (zero dependence on U or W!)
    W_phys = 0.45 * norm01(K_exch) + 0.35 * norm01(H1_abs) + 0.20 * norm01(C_eri)
    W_phys = 0.5 * (W_phys + W_phys.T)
    np.fill_diagonal(W_phys, 0.0)

    return dict(K_exch=K_exch, C_eri=C_eri, J_coul=J_coul, H1_abs=H1_abs, W_phys=W_phys)


def row_two_body_mass(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact row sensitivity weights g_{rho,b} = 4 sum_c (w (w^T G w))_{b,c} w_{b,c}."""
    r, b, _ = w.shape
    g = np.empty((r, b), dtype=np.float64)
    for idx in range(r):
        K = (u[idx] @ u[idx].T) ** 2
        G = w[idx].T @ K @ w[idx]
        g[idx] = 4.0 * np.sum(w[idx] * (w[idx] @ G), axis=-1)
    return np.maximum(g, 0.0)


def extract_cosupport(u: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute weighted co-support A_u[i,j] = sum g u_i^2 u_j^2, orbital mass, and PR stats."""
    g = row_two_body_mass(u, w).ravel()
    U_flat = u.reshape(-1, N)
    U2 = U_flat * U_flat
    pr = 1.0 / np.maximum(np.sum(U2 * U2, axis=1), 1e-30)
    A_u = (U2 * g[:, None]).T @ U2
    np.fill_diagonal(A_u, 0.0)
    A_u = 0.5 * (A_u + A_u.T)
    orb_mass = g @ U2  # (76,)
    stats = dict(
        pr_median=float(np.median(pr)),
        pr_mean=float(np.mean(pr)),
        pr_p10=float(np.percentile(pr, 10)),
        pr_p25=float(np.percentile(pr, 25)),
        pr_p75=float(np.percentile(pr, 75)),
        pr_p90=float(np.percentile(pr, 90)),
        frac_pr_le_4=float(np.mean(pr <= 4.0)),
        frac_pr_le_8=float(np.mean(pr <= 8.0)),
    )
    return A_u, orb_mass, stats


# ---------------------------------------------------------------------------
# 2. Givens Tree Builders (Always Rooted at 0, Parent-Before-Child Order)
# ---------------------------------------------------------------------------


def binary_tree_to_edges(node, orb_mass: np.ndarray | None = None) -> np.ndarray:
    """Convert nested binary tuple tree over leaves {0..75} into valid (75, 2) tree_edges rooted at 0.

    Rule: any subtree containing vertex 0 MUST have representative 0 (so root == 0).
    Any other subtree picks its highest-mass orbital (or min index if orb_mass is None) as representative,
    which routes the dominant mass along the parent (cos theta) wire!
    """
    out: list[tuple[int, int, int]] = []

    def visit(t, depth: int) -> int:
        if isinstance(t, int):
            return t
        la = visit(t[0], depth + 1)
        lb = visit(t[1], depth + 1)
        if la == 0:
            p, c = la, lb
        elif lb == 0:
            p, c = lb, la
        elif orb_mass is not None:
            p, c = (la, lb) if orb_mass[la] >= orb_mass[lb] else (lb, la)
        else:
            p, c = (la, lb) if la < lb else (lb, la)
        out.append((depth, p, c))
        return p

    root = visit(node, 0)
    assert root == 0
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return validate_tree(np.array([(p, c) for _, p, c in out], dtype=np.int64))


def tree_from_linkage(affinity: np.ndarray, method: str = "average", orb_mass: np.ndarray | None = None) -> np.ndarray:
    """Build hierarchical cluster Givens tree from 76x76 symmetric affinity matrix."""
    A = np.maximum(affinity, 0.0).copy()
    np.fill_diagonal(A, 0.0)
    mx = float(np.max(A))
    sim = A / mx if mx > 0 else np.zeros_like(A)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method=method)
    nodes: list = list(range(N))
    for row in Z:
        c1, c2 = int(row[0]), int(row[1])
        nodes.append((nodes[c1], nodes[c2]))
    return binary_tree_to_edges(nodes[-1], orb_mass=orb_mass)


def tree_balanced_indices() -> np.ndarray:
    def rec(ids: list[int]):
        if len(ids) == 1:
            return ids[0]
        h = len(ids) // 2
        return (rec(ids[:h]), rec(ids[h:]))

    return binary_tree_to_edges(rec(list(range(N))), orb_mass=None)


def tree_spectral_bisection(affinity: np.ndarray, ncut: bool = False, orb_mass: np.ndarray | None = None) -> np.ndarray:
    """Recursive spectral Fiedler bisection (balanced or natural Normalized-Cut)."""
    A = np.maximum(affinity, 0.0).copy()
    np.fill_diagonal(A, 0.0)
    # Add tiny ridge so disconnected subgraphs still order cleanly
    A_reg = A + 1e-12

    def split(ids: np.ndarray):
        if len(ids) == 1:
            return int(ids[0])
        if len(ids) == 2:
            return (int(ids[0]), int(ids[1]))
        sub = A_reg[np.ix_(ids, ids)]
        deg = sub.sum(axis=1)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-30))
        L_norm = np.eye(len(ids)) - (inv_sqrt[:, None] * sub) * inv_sqrt[None, :]
        L_norm = 0.5 * (L_norm + L_norm.T)
        _, vecs = np.linalg.eigh(L_norm)
        fiedler = vecs[:, 1] * inv_sqrt
        order = ids[np.argsort(fiedler)]
        if not ncut:
            h = len(order) // 2
        else:
            # Choose cut k along Fiedler order minimizing Normalized Cut!
            sub_ord = A[np.ix_(order, order)]
            lo = max(1, int(round(0.15 * len(order))))
            hi = len(order) - lo
            best_nc = float("inf")
            best_k = len(order) // 2
            tot_deg = sub_ord.sum(axis=1)
            for k in range(lo, hi + 1):
                volA = float(tot_deg[:k].sum()) + 1e-15
                volB = float(tot_deg[k:].sum()) + 1e-15
                cut = float(sub_ord[:k, k:].sum())
                nc = cut / volA + cut / volB
                if nc < best_nc:
                    best_nc = nc
                    best_k = k
            h = best_k
        return (split(order[:h]), split(order[h:]))

    return binary_tree_to_edges(split(np.arange(N)), orb_mass=orb_mass)


def tree_mst(affinity: np.ndarray) -> np.ndarray:
    """Maximum Spanning Tree of affinity graph rooted at vertex 0 (BFS parent-before-child)."""
    A = np.maximum(affinity, 0.0).copy()
    np.fill_diagonal(A, -1.0)
    in_tree = {0}
    edges = []
    while len(in_tree) < N:
        best_w = -1.0
        best_e = (0, 1)
        for p in in_tree:
            for c in range(N):
                if c not in in_tree and A[p, c] > best_w:
                    best_w = float(A[p, c])
                    best_e = (p, c)
        edges.append(best_e)
        in_tree.add(best_e[1])
    return validate_tree(np.array(edges, dtype=np.int64))


def tree_cluster_star(affinity: np.ndarray, n_clusters: int = 10, orb_mass: np.ndarray | None = None) -> np.ndarray:
    """Partition orbitals into K tight clusters; build local subtree inside each cluster,
    then hang cluster roots off the cluster containing 0 in a star/comb (isolated bridge edges!)."""
    from scipy.cluster.hierarchy import fcluster

    A = np.maximum(affinity, 0.0).copy()
    np.fill_diagonal(A, 0.0)
    mx = float(np.max(A))
    dist = 1.0 - (A / mx if mx > 0 else A)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    # Build local binary subtree for each cluster
    cluster_trees = []
    for cl in sorted(set(labels.tolist())):
        members = np.flatnonzero(labels == cl)
        if len(members) == 1:
            t_loc = int(members[0])
        elif len(members) == 2:
            t_loc = (int(members[0]), int(members[1]))
        else:
            sub_dist = dist[np.ix_(members, members)]
            Z_loc = linkage(squareform(sub_dist, checks=False), method="average")
            nodes: list = [int(m) for m in members]
            for row in Z_loc:
                nodes.append((nodes[int(row[0])], nodes[int(row[1])]))
            t_loc = nodes[-1]
        has0 = bool(0 in members)
        mass_cl = float(orb_mass[members].sum()) if orb_mass is not None else float(len(members))
        cluster_trees.append((has0, mass_cl, t_loc, members.tolist()))

    # Put cluster containing 0 first, then remaining clusters in descending mass order
    cluster_trees.sort(key=lambda x: (not x[0], -x[1]))
    # Connect via comb/star: ((((C0, C1), C2), C3) ... C_{K-1})
    # Wait: in binary_tree_to_edges, (A, B) has edge (rep(A), rep(B)) at top!
    # So to hang C1..CK directly off root 0 in order, nest right-to-left or left-to-right:
    # Let's explicitly construct edges: first all bridge edges (0, rep_c) for c=1..K-1, then internal cluster edges!
    def subtree_edges_and_rep(node) -> tuple[int, list[tuple[int, int]]]:
        if isinstance(node, int):
            return node, []
        ra, ea = subtree_edges_and_rep(node[0])
        rb, eb = subtree_edges_and_rep(node[1])
        if ra == 0:
            p, c = ra, rb
        elif rb == 0:
            p, c = rb, ra
        elif orb_mass is not None:
            p, c = (ra, rb) if orb_mass[ra] >= orb_mass[rb] else (rb, ra)
        else:
            p, c = (ra, rb) if ra < rb else (rb, ra)
        return p, [(p, c)] + ea + eb

    reps = []
    local_edge_lists = []
    for _, _, t_loc, _ in cluster_trees:
        rep, elist = subtree_edges_and_rep(t_loc)
        reps.append(rep)
        local_edge_lists.append(elist)
    assert reps[0] == 0
    # Bridge edges first (0 -> rep_1, ..., 0 -> rep_{K-1}), then cluster-0 edges, then cluster-1..K-1 edges
    all_edges = [(0, r) for r in reps[1:]]
    for elist in local_edge_lists:
        all_edges.extend(elist)
    return validate_tree(np.array(all_edges, dtype=np.int64))


def edges_to_binary_tree(edges: np.ndarray):
    e = validate_tree(edges)
    nodes: list = [i for i in range(N)]
    for p, c in e[::-1]:
        nodes[int(p)] = (nodes[int(p)], nodes[int(c)])
    return nodes[0]


def leaf_mask(node) -> int:
    if isinstance(node, int):
        return 1 << node
    return leaf_mask(node[0]) | leaf_mask(node[1])


def cpu_local_tree_refine(start_edges: np.ndarray, u: np.ndarray, w: np.ndarray, sweeps: int = 8) -> np.ndarray:
    """Fast CPU local subtree-swap search minimizing exact 2-body angle quantization proxy + small-angle mass."""
    U_flat = u.reshape(-1, N)
    U2 = U_flat * U_flat
    g = row_two_body_mass(u, w).ravel()
    # Focus on top 400 highest-mass rows for fast CPU tree pricing
    top = np.argsort(-g)[: min(400, len(g))]
    U2_sub = U2[top]
    g_sub = g[top]
    cost_cache: dict[tuple[int, int], float] = {}

    def split_cost(m1: int, m2: int) -> float:
        key = (m1, m2) if m1 < m2 else (m2, m1)
        if key in cost_cache:
            return cost_cache[key]
        idx1 = [i for i in range(N) if (m1 >> i) & 1]
        idx2 = [i for i in range(N) if (m2 >> i) & 1]
        a2 = U2_sub[:, idx1].sum(axis=1)
        b2 = U2_sub[:, idx2].sum(axis=1)
        s = g_sub * (a2 + b2)
        th = np.arctan2(np.sqrt(b2), np.sqrt(a2)) / STEP
        rnd = (th - np.rint(th)) ** 2
        # Reward exact grid / near-zero angles (rnd == 0 when a2==0 or b2==0!)
        val = float(np.sum(s * (0.15 + 12.0 * rnd)))
        cost_cache[key] = val
        return val

    def tree_cost(node) -> float:
        if isinstance(node, int):
            return 0.0
        return split_cost(leaf_mask(node[0]), leaf_mask(node[1])) + tree_cost(node[0]) + tree_cost(node[1])

    def options(node):
        a, b = node
        yield node
        for i, j in ((a, b), (b, a)):
            if isinstance(i, tuple):
                l, r = i
                yield ((l, j), r)
                yield ((r, j), l)
        if isinstance(a, tuple) and isinstance(b, tuple):
            yield ((a[0], b[0]), (a[1], b[1]))
            yield ((a[1], b[0]), (a[0], b[1]))

    def local_step(node):
        if isinstance(node, int):
            return node
        best = min(options(node), key=tree_cost)
        if best != node:
            return best
        return (local_step(node[0]), local_step(node[1]))

    cur = edges_to_binary_tree(start_edges)
    for _ in range(sweeps):
        nxt = local_step(cur)
        if nxt == cur:
            break
        cur = nxt
    orb_mass = g @ U2
    return binary_tree_to_edges(cur, orb_mass=orb_mass)


# ---------------------------------------------------------------------------
# 3. Topological Legal Edge Reordering & Sparsity / Bit-Width Diagnostics
# ---------------------------------------------------------------------------


def legal_order_by_score(edges: np.ndarray, edge_score: np.ndarray, low_first: bool = True) -> np.ndarray:
    """Return a legal permutation of edges respecting parent-before-child + sibling order,
    sorting low-score (narrow/sparse) edges together (either prefix or suffix!)."""
    e = validate_tree(edges)
    last = {0: -1}
    prior = []
    for j, (p, c) in enumerate(e):
        prior.append(last[int(p)])
        last[int(p)] = last[int(c)] = j
    prior_arr = np.array(prior, dtype=int)

    if low_first:
        # Greedily peel available roots (whose prior is already placed) picking SMALLEST score first!
        placed = set()
        order = []
        while len(order) < len(e):
            avail = [j for j in range(len(e)) if j not in placed and (prior_arr[j] == -1 or prior_arr[j] in placed)]
            chosen = min(avail, key=lambda j: (float(edge_score[j]), j))
            order.append(chosen)
            placed.add(chosen)
        return np.array(order, dtype=int)
    else:
        # Reverse leaf peeling: place SMALLEST score at the END (suffix batches B10..B14)!
        todo = set(range(len(e)))
        rev_order = []
        while todo:
            blocked = {int(prior_arr[j]) for j in todo if prior_arr[j] >= 0}
            avail = todo - blocked
            chosen = min(avail, key=lambda j: (float(edge_score[j]), -j))
            rev_order.append(chosen)
            todo.remove(chosen)
        return np.array(rev_order[::-1], dtype=int)


def bit_entropy(col_u8: np.ndarray) -> float:
    p = float(np.mean(col_u8))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def analyze_words_sparsity(q_all: np.ndarray, edges: np.ndarray) -> dict:
    """Measure per-edge |q| quantiles, active bit-width, zero fractions, and M16/M8 ranks."""
    qs = words_to_signed(q_all)  # (A, 75), values in [-32, 31]
    abs_q = np.abs(qs)
    A = len(q_all)
    # Effective active bit-width per edge after bit6^bit5 carrier strip:
    # A signed value q in [-2^(w-1), 2^(w-1)-1] uses at most w independent bits (bits 0..w-2 + sign=bit w-1..6).
    edge_width_100 = np.zeros(75, dtype=int)
    edge_width_95 = np.zeros(75, dtype=int)
    edge_zero_frac = np.mean(qs == 0, axis=0)
    edge_lt_pi16_frac = np.mean(abs_q <= 4, axis=0)  # |theta| <= pi/16 (4*pi/64)
    edge_3bit_frac = np.mean((qs >= -4) & (qs <= 3), axis=0)  # exact signed 3-bit!
    edge_4bit_frac = np.mean((qs >= -8) & (qs <= 7), axis=0)  # exact signed 4-bit!
    edge_ent_sum = np.zeros(75, dtype=np.float64)

    for k in range(75):
        col = qs[:, k]
        # Exact signed bit width covering 100% of rows
        for w_bits in (0, 1, 2, 3, 4, 5, 6):
            if w_bits == 0:
                ok = bool(np.all(col == 0))
            else:
                lo, hi = -(1 << (w_bits - 1)), (1 << (w_bits - 1)) - 1
                ok = bool(np.all((col >= lo) & (col <= hi)))
            if ok:
                edge_width_100[k] = w_bits
                break
        # 95% coverage width
        for w_bits in (0, 1, 2, 3, 4, 5, 6):
            if w_bits == 0:
                frac = float(np.mean(col == 0))
            else:
                lo, hi = -(1 << (w_bits - 1)), (1 << (w_bits - 1)) - 1
                frac = float(np.mean((col >= lo) & (col <= hi)))
            if frac >= 0.95:
                edge_width_95[k] = w_bits
                break
        # Bit-plane entropy over the 6 non-redundant bits (0..5)
        u_col = q_all[:, k]
        edge_ent_sum[k] = sum(bit_entropy((u_col >> b) & 1) for b in range(6))

    # Legal topological ordering putting narrowest/lowest-entropy edges together (test BOTH prefix and suffix!)
    score = edge_width_100 * 100.0 + edge_width_95 * 10.0 + edge_ent_sum
    ord_low_first = legal_order_by_score(edges, score, low_first=True)
    ord_low_last = legal_order_by_score(edges, score, low_first=False)

    rank_orig = audit_mixed_ranks(q_all)
    rank_pre = audit_mixed_ranks(q_all[:, ord_low_first])
    rank_suf = audit_mixed_ranks(q_all[:, ord_low_last])
    best_ord_name, best_rank = min(
        [("orig", rank_orig), ("narrow_first", rank_pre), ("narrow_last", rank_suf)],
        key=lambda kv: (kv[1]["sum_M16"], kv[1]["sum_M8"]),
    )

    return dict(
        edges_exact_0bit=int(np.sum(edge_width_100 == 0)),
        edges_exact_le3bit=int(np.sum(edge_width_100 <= 3)),
        edges_exact_le4bit=int(np.sum(edge_width_100 <= 4)),
        edges_exact_le5bit=int(np.sum(edge_width_100 <= 5)),
        edges_95pct_le3bit=int(np.sum(edge_width_95 <= 3)),
        edges_95pct_le4bit=int(np.sum(edge_width_95 <= 4)),
        edges_gt75pct_zero=int(np.sum(edge_zero_frac >= 0.75)),
        edges_gt85pct_zero=int(np.sum(edge_zero_frac >= 0.85)),
        edges_gt90pct_zero=int(np.sum(edge_zero_frac >= 0.90)),
        edges_gt75pct_lt_pi16=int(np.sum(edge_lt_pi16_frac >= 0.75)),
        edges_gt90pct_lt_pi16=int(np.sum(edge_lt_pi16_frac >= 0.90)),
        edges_gt75pct_4bit=int(np.sum(edge_4bit_frac >= 0.75)),
        edges_gt90pct_4bit=int(np.sum(edge_4bit_frac >= 0.90)),
        mean_zero_frac=float(np.mean(edge_zero_frac)),
        mean_active_entropy_per_edge=float(np.mean(edge_ent_sum)),
        total_active_entropy_bits=float(np.sum(edge_ent_sum)),
        best_order_mode=best_ord_name,
        M16_ranks=best_rank["M16"],
        M8_ranks=best_rank["M8"],
        sum_M16=best_rank["sum_M16"],
        sum_M8=best_rank["sum_M8"],
        active_after_cx=best_rank["active_after_carrier_cx"],
        per_edge_width_100=edge_width_100.tolist(),
        per_edge_width_95=edge_width_95.tolist(),
        per_edge_zero_frac=[round(float(x), 4) for x in edge_zero_frac],
        per_edge_ent=[round(float(x), 3) for x in edge_ent_sum],
    )


# ---------------------------------------------------------------------------
# 4. Matched Fast CPU Discrete Angle-Word Sweep + PSD Refit
# ---------------------------------------------------------------------------


def cpu_two_body_sweep(
    q2: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    M_mmap: np.ndarray,
    M_norm2: float,
    rounds: int = 3,
    psd_sweeps: int = 6,
    lo_bound: np.ndarray | None = None,
    hi_bound: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Matched CPU discrete +/-1 word coordinate descent on 2-body rows + conditional Cholesky PSD W refit.

    Refreshes exact group residual RY_g = (Y^T Y - M) Y_g^T per group and applies exact-guarded updates
    (zero overshoot, <120 MB RSS).
    """
    r, b, c = w.shape
    q = q2.astype(np.int64).copy().reshape(r, b, 75)
    w_cur = w.copy()

    # Precompute level schedule for fast 150-candidate batch decode
    occ = np.zeros(N, dtype=int)
    levs = []
    for a, ch in edges:
        levs.append(int(occ[a]))
        occ[ch] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.array(levs) == d) for d in range(max(levs) + 1))]

    def fw_batch(words_arr: np.ndarray) -> np.ndarray:
        th = words_arr.astype(np.float64) * STEP
        cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(words_arr), N), dtype=np.float64)
        v[:, 0] = 1.0
        for k, a, ch in levels:
            amp = v[:, a]
            v[:, ch] = amp * sn[:, k]
            v[:, a] = amp * cs[:, k]
        return v

    deltas = np.vstack((np.eye(75, dtype=np.int64), -np.eye(75, dtype=np.int64)))  # (150, 75)
    lo_b = np.full(75, -32, dtype=np.int64) if lo_bound is None else np.asarray(lo_bound, dtype=np.int64)
    hi_b = np.full(75, 31, dtype=np.int64) if hi_bound is None else np.asarray(hi_bound, dtype=np.int64)

    u_cur = decode_words(q.reshape(-1, 75), edges).reshape(r, b, N)
    best_e2 = fast_e2_mHa(u_cur, w_cur, M_mmap, M_norm2)

    for rd in range(rounds):
        Y = build_Y_flat(u_cur, w_cur)  # (RC, D)
        # Precompute YM[g] = Y[g] @ M for all groups once (10 MB)
        YM = np.empty_like(Y)
        for s in range(0, D, 256):
            e = min(D, s + 256)
            YM[:, s:e] = Y @ M_mmap[:, s:e]

        for g in range(r):
            sl = slice(g * c, (g + 1) * c)
            Yg = Y[sl]  # (C, D)
            # Exact RY_g = (Y_g @ Y^T) @ Y - Y_g @ M
            RYg = (Yg @ Y.T) @ Y - YM[sl]  # (C, D)
            A_g = w_cur[g] @ Yg  # (B, D)
            RA_g = w_cur[g] @ RYg  # (B, D)
            normA2 = np.sum(A_g * A_g, axis=1)

            proposals = []
            for i in range(b):
                if normA2[i] < 1e-18:
                    continue
                qi_s = np.where(q[g, i] >= 64, q[g, i] - 128, q[g, i])
                alts_s = qi_s[None, :] + deltas
                valid = np.all((alts_s >= lo_b[None, :]) & (alts_s <= hi_b[None, :]), axis=1)
                if not np.any(valid):
                    continue
                alts_u = (alts_s[valid] % 128).astype(np.uint8)
                v_cands = fw_batch(alts_u)
                u_i = u_cur[g, i]
                Gi = unpack_sym(RA_g[i])
                Hi = unpack_sym(A_g[i])
                g0_val = float(u_i @ Gi @ u_i)
                h0_val = float(u_i @ Hi @ u_i)
                gv = np.einsum("ij,ij->i", v_cands @ Gi, v_cands) - g0_val
                hv = np.einsum("ij,ij->i", v_cands @ Hi, v_cands) - h0_val
                dots = v_cands @ u_i
                dp2 = 2.0 * np.maximum(0.0, 1.0 - dots * dots)
                dF = 4.0 * gv + 2.0 * normA2[i] * dp2 + 2.0 * (hv * hv)
                best_idx = int(np.argmin(dF))
                if float(dF[best_idx]) < -1e-12:
                    proposals.append((float(dF[best_idx]), i, alts_u[best_idx], v_cands[best_idx]))

            if not proposals:
                continue
            # Sort best proposals first and accept a safe batch (halving if exact group update doesn't improve)
            proposals.sort(key=lambda x: x[0])
            k_try = min(len(proposals), max(8, b // 4))
            q_save = q[g].copy()
            u_save = u_cur[g].copy()
            while k_try >= 1:
                q[g] = q_save
                u_cur[g] = u_save
                for _, i, q_cand, v_cand in proposals[:k_try]:
                    q[g, i] = q_cand
                    u_cur[g, i] = v_cand
                Pg = (u_cur[g][:, TRIL_I] * u_cur[g][:, TRIL_J]) * SCALE[None, :]
                Yg_new = w_cur[g].T @ Pg
                # Fast exact e2 check by updating only group g in Y and YM!
                Y_old_g = Y[sl].copy()
                YM_old_g = YM[sl].copy()
                Y[sl] = Yg_new
                YM_new_g = np.empty_like(Yg_new)
                for s in range(0, D, 256):
                    e = min(D, s + 256)
                    YM_new_g[:, s:e] = Yg_new @ M_mmap[:, s:e]
                YM[sl] = YM_new_g
                gram = Y @ Y.T
                val = M_norm2 - 2.0 * float(np.sum(YM * Y)) + float(np.sum(gram * gram))
                e2_try = 1000.0 * math.sqrt(max(0.0, val))
                if e2_try < best_e2 - 1e-9:
                    best_e2 = e2_try
                    break
                Y[sl] = Y_old_g
                YM[sl] = YM_old_g
                q[g] = q_save
                u_cur[g] = u_save
                k_try //= 2

        # Conditional exact Cholesky PSD W refit
        w_try = cpu_psd_refit(u_cur, w_cur, M_mmap, sweeps=psd_sweeps)
        e2_w = fast_e2_mHa(u_cur, w_try, M_mmap, M_norm2)
        if e2_w < best_e2:
            w_cur = w_try
            best_e2 = e2_w

    return q.reshape(-1, 75).astype(np.uint8), w_cur, best_e2


# ---------------------------------------------------------------------------
# 5. Main Benchmark
# ---------------------------------------------------------------------------


def evaluate_tree_on_checkpoint(
    tree_name: str,
    edges: np.ndarray,
    u_cont: np.ndarray,
    w_cont: np.ndarray,
    o_cont: np.ndarray,
    ctx: dict,
    M_mmap: np.ndarray,
    M_norm2: float,
    run_sweep: bool = True,
) -> dict:
    r, b, c = w_cont.shape
    Y_cont = build_Y_flat(u_cont, w_cont)
    h1p = ctx["base"] - unpack_sym(o_cont.ravel() @ Y_cont)
    ev1, V1 = np.linalg.eigh(h1p)

    # Encode 1-body + 2-body continuous vectors
    u_all_cont = np.vstack((V1.T, u_cont.reshape(-1, N)))
    th_all, amp2_all = encode_canonical_angles(u_all_cont, edges)
    q_raw = theta_to_canonical_words(th_all)

    u2_raw = decode_words(q_raw[N:], edges).reshape(r, b, N)
    e2_snap = fast_e2_mHa(u2_raw, w_cont, M_mmap, M_norm2)

    # 1-body direct snap error
    u1_raw = decode_words(q_raw[:N], edges)
    _, col_idx = linear_sum_assignment(-np.abs(u1_raw @ V1))
    e1_snap = float(np.linalg.norm((u1_raw.T * ev1[col_idx]) @ u1_raw - h1p)) * 1000.0

    # Conditional PSD refit on raw snapped words
    w_psd = cpu_psd_refit(u2_raw, w_cont, M_mmap, sweeps=8)
    e2_psd = fast_e2_mHa(u2_raw, w_psd, M_mmap, M_norm2)

    # Don't-care zeroing sweep over amplitude thresholds tau!
    dc_results = []
    q_dc_1e3 = None
    for tau in (1e-4, 1e-3, 5e-3, 1e-2, 2e-2):
        q_dc = q_raw.copy()
        q_dc[amp2_all < tau] = 0
        u2_dc = decode_words(q_dc[N:], edges).reshape(r, b, N)
        e2_dc = fast_e2_mHa(u2_dc, w_cont, M_mmap, M_norm2)
        zero_frac = float(np.mean(q_dc == 0))
        sp_dc = analyze_words_sparsity(q_dc, edges) if tau in (1e-3, 1e-2) else None
        dc_rec = dict(
            tau=tau,
            e2_dc_snap_mHa=round(e2_dc, 4),
            delta_e2_mHa=round(e2_dc - e2_snap, 4),
            frac_zero_total=round(zero_frac, 4),
        )
        if sp_dc is not None:
            dc_rec.update(
                edges_gt75pct_zero=sp_dc["edges_gt75pct_zero"],
                edges_gt85pct_zero=sp_dc["edges_gt85pct_zero"],
                edges_95pct_le3bit=sp_dc["edges_95pct_le3bit"],
                edges_exact_le3bit=sp_dc["edges_exact_le3bit"],
                edges_exact_le4bit=sp_dc["edges_exact_le4bit"],
                mean_active_entropy=round(sp_dc["mean_active_entropy_per_edge"], 3),
                sum_M16=sp_dc["sum_M16"],
                sum_M8=sp_dc["sum_M8"],
                M16_ranks=sp_dc["M16_ranks"],
            )
        if tau == 1e-3:
            q_dc_1e3 = q_dc
        dc_results.append(dc_rec)

    # Full sparsity analysis on RAW snapped words
    sp_raw = analyze_words_sparsity(q_raw, edges)

    # Matched CPU post-sweep (2 rounds discrete +/-1 coordinate descent + PSD refit)
    e2_sweep = None
    if run_sweep:
        _, _, e2_sweep = cpu_two_body_sweep(q_raw[N:], edges, w_psd, M_mmap, M_norm2, rounds=2, psd_sweeps=6)

    # Tree depth stats weighted by orbital mass
    depths = np.zeros(N, dtype=int)
    for p, ch in edges:
        depths[ch] = depths[p] + 1
        depths[p] = depths[p] + 1
    g = row_two_body_mass(u_cont, w_cont).ravel()
    orb_mass = g @ (u_cont.reshape(-1, N) ** 2)
    orb_mass /= np.sum(orb_mass)
    weighted_depth = float(depths @ orb_mass)

    return dict(
        tree=tree_name,
        max_depth=int(np.max(depths)),
        mean_depth=float(np.mean(depths)),
        mass_weighted_depth=round(weighted_depth, 3),
        e1_snap_mHa=round(e1_snap, 4),
        e2_snap_mHa=round(e2_snap, 4),
        e2_psd_mHa=round(e2_psd, 4),
        e2_sweep_mHa=round(e2_sweep, 4) if e2_sweep is not None else None,
        sparsity_raw=sp_raw,
        dont_care_sweep=dc_results,
    )


def run_all() -> None:
    t0 = time.perf_counter()
    M_mmap = load_M_mmap()
    M_norm2 = M_frobenius_sq(M_mmap)
    ctx = load_context()
    h1_thc = load_h1_thc()
    _, S, _ = load_fixed_shifts()

    print("=== 1. Extracting FeMoCo Clean-Room Physical Orbital-Interaction Graphs ===", flush=True)
    phys = extract_physical_graphs(M_mmap, h1_thc, S)

    # Load all three continuous checkpoints
    with np.load(DIR_105 / "checkpoints" / "15_95_29.npz", allow_pickle=False) as z:
        u_15, w_15, h2i_15 = z["U"].astype(float), z["W"].astype(float), z["H2_I"].astype(float)
        o_15 = h2i_15 - w_15.sum(axis=1)
    with np.load(DIR_105 / "checkpoints" / "24_63_24.npz", allow_pickle=False) as z:
        u_24, w_24, h2i_24 = z["U"].astype(float), z["W"].astype(float), z["H2_I"].astype(float)
        o_24 = h2i_24 - w_24.sum(axis=1)
    with np.load(DIR_105.parent / "chem_astra_v6apex_rtx5050_allgreen" / "submission_base_11_127_37.npz", allow_pickle=False) as z:
        u_11 = np.array(z["U"], dtype=np.float64)
        u_11 /= np.linalg.norm(u_11, axis=-1, keepdims=True)
        w_11 = np.array(z["W"], dtype=np.float64)
        o_11 = np.array(z["H2_I"], dtype=np.float64) - w_11.sum(axis=1)

    e2_cont_15 = fast_e2_mHa(u_15, w_15, M_mmap, M_norm2)
    e2_cont_24 = fast_e2_mHa(u_24, w_24, M_mmap, M_norm2)
    e2_cont_11 = fast_e2_mHa(u_11, w_11, M_mmap, M_norm2)
    print(f"  Continuous baselines: 15/95/29={e2_cont_15:.4f} | 24/63/24={e2_cont_24:.4f} | 11/127/37={e2_cont_11:.4f} mHa", flush=True)

    A_u15, mass_15, pr_15 = extract_cosupport(u_15, w_15)
    A_u24, mass_24, pr_24 = extract_cosupport(u_24, w_24)
    A_u11, mass_11, pr_11 = extract_cosupport(u_11, w_11)
    print(f"  Participation ratios: 15/95/29 med={pr_15['pr_median']:.2f} (mean={pr_15['pr_mean']:.2f}, <=4: {pr_15['frac_pr_le_4']*100:.1f}%)", flush=True)
    print(f"                        24/63/24 med={pr_24['pr_median']:.2f} (mean={pr_24['pr_mean']:.2f}, <=4: {pr_24['frac_pr_le_4']*100:.1f}%)", flush=True)
    print(f"                        11/127/37 med={pr_11['pr_median']:.2f} (mean={pr_11['pr_mean']:.2f}, <=4: {pr_11['frac_pr_le_4']*100:.1f}%)", flush=True)

    # Check Spearman correlation between pure physical graphs and trained u_b co-support!
    iu, ju = np.triu_indices(N, k=1)
    corrs = {
        "spearman_K_vs_Au15": float(spearmanr(phys["K_exch"][iu, ju], A_u15[iu, ju]).statistic),
        "spearman_H1_vs_Au15": float(spearmanr(phys["H1_abs"][iu, ju], A_u15[iu, ju]).statistic),
        "spearman_Ceri_vs_Au15": float(spearmanr(phys["C_eri"][iu, ju], A_u15[iu, ju]).statistic),
        "spearman_Wphys_vs_Au15": float(spearmanr(phys["W_phys"][iu, ju], A_u15[iu, ju]).statistic),
        "spearman_Wphys_vs_Au24": float(spearmanr(phys["W_phys"][iu, ju], A_u24[iu, ju]).statistic),
        "spearman_Au15_vs_Au24": float(spearmanr(A_u15[iu, ju], A_u24[iu, ju]).statistic),
    }
    print("  Graph correlations:", {k: round(v, 4) for k, v in corrs.items()}, flush=True)

    # Physical cluster localization check (K = 8, 10, 12 clusters on W_phys)
    from scipy.cluster.hierarchy import fcluster

    W_p = phys["W_phys"]
    dist_p = 1.0 - W_p / max(float(W_p.max()), 1e-12)
    np.fill_diagonal(dist_p, 0.0)
    Z_p = linkage(squareform(dist_p, checks=False), method="average")
    cluster_diag = {}
    for K in (8, 10, 12, 16):
        labs = fcluster(Z_p, t=K, criterion="maxclust")
        sizes = [int(np.sum(labs == c)) for c in range(1, K + 1)]
        U2 = u_15.reshape(-1, N) ** 2
        cl_mass = np.column_stack([U2[:, labs == c].sum(axis=1) for c in range(1, K + 1)])
        top1 = np.max(cl_mass, axis=1)
        top2 = np.sort(cl_mass, axis=1)[:, -2:].sum(axis=1)
        cluster_diag[f"K={K}"] = dict(
            sizes=sorted(sizes, reverse=True),
            median_top1_cluster_mass=round(float(np.median(top1)), 4),
            mean_top1_cluster_mass=round(float(np.mean(top1)), 4),
            median_top2_cluster_mass=round(float(np.median(top2)), 4),
            frac_rows_gt90pct_in_1cluster=round(float(np.mean(top1 >= 0.90)), 4),
            frac_rows_gt95pct_in_1cluster=round(float(np.mean(top1 >= 0.95)), 4),
        )
    print("  Physical cluster mass capture (15/95/29):", cluster_diag, flush=True)

    # Build tree candidates
    with np.load(DIR_106 / "exports" / "15_95_29_margin.npz", allow_pickle=False) as z:
        T_106 = validate_tree(z["tree_edges"])
    T_100 = validate_tree(np.load(DIR_100 / "release" / "tree_edges.npy"))

    # Combined affinity (normalized physical + co-support)
    def norm01(m):
        mx = float(np.max(m))
        return m / mx if mx > 0 else m

    W_comb = 0.50 * norm01(phys["W_phys"]) + 0.50 * norm01(A_u15)
    # Also try log-compressed co-support so moderate couplings aren't drowned by top pair
    W_log = 0.40 * norm01(np.log1p(100.0 * norm01(phys["W_phys"]))) + 0.60 * norm01(np.log1p(100.0 * norm01(A_u15)))

    trees: dict[str, np.ndarray] = {
        "T_106_margin": T_106,
        "T_100_champ": T_100,
        "T_balanced_idx": tree_balanced_indices(),
        "T_phys_exch_avg": tree_from_linkage(phys["W_phys"], "average", orb_mass=None),
        "T_phys_exch_complete": tree_from_linkage(phys["W_phys"], "complete", orb_mass=None),
        "T_phys_exch_mst": tree_mst(phys["W_phys"]),
        "T_phys_spectral_bal": tree_spectral_bisection(phys["W_phys"], ncut=False, orb_mass=None),
        "T_phys_spectral_ncut": tree_spectral_bisection(phys["W_phys"], ncut=True, orb_mass=None),
        "T_phys_cluster_star10": tree_cluster_star(phys["W_phys"], n_clusters=10, orb_mass=mass_15),
        "T_phys_cosupp_avg": tree_from_linkage(W_log, "average", orb_mass=mass_15),
        "T_phys_cosupp_ncut": tree_spectral_bisection(W_log, ncut=True, orb_mass=mass_15),
        "T_phys_cosupp_star12": tree_cluster_star(W_log, n_clusters=12, orb_mass=mass_15),
    }
    print("\n=== 2. Building Locally-Refined Physical Tree T_phys_schur_opt (CPU) ===", flush=True)
    trees["T_phys_schur_opt"] = cpu_local_tree_refine(trees["T_phys_cosupp_avg"], u_15, w_15, sweeps=10)

    # Save all trees to trees_phys/
    tdir = ROOT / "trees_phys"
    tdir.mkdir(parents=True, exist_ok=True)
    for tname, ed in trees.items():
        np.save(tdir / f"{tname}.npy", ed)

    # Evaluate ALL trees on 15/95/29 (with sweep!), and top trees + baselines on 24/63/24 and 11/127/37!
    print("\n=== 3. Evaluating All 13 Trees on 15/95/29 (12.48 mHa continuous) ===", flush=True)
    res_15 = []
    for tname, ed in trees.items():
        rec = evaluate_tree_on_checkpoint(tname, ed, u_15, w_15, o_15, ctx, M_mmap, M_norm2, run_sweep=True)
        res_15.append(rec)
        sp = rec["sparsity_raw"]
        dc1 = rec["dont_care_sweep"][1]  # tau=1e-3
        dc3 = rec["dont_care_sweep"][3]  # tau=1e-2
        print(
            f"  {tname:22s} | d_w={rec['mass_weighted_depth']:4.2f} | "
            f"snap={rec['e2_snap_mHa']:6.2f} psd={rec['e2_psd_mHa']:6.2f} swp={rec['e2_sweep_mHa']:6.2f} e1={rec['e1_snap_mHa']:5.2f} | "
            f"RAW: ent={sp['mean_active_entropy_per_edge']:.2f} M16={sp['sum_M16']:3d} | "
            f"DC(1e-3): dE={dc1['delta_e2_mHa']:+5.2f} >75%0={dc1['edges_gt75pct_zero']:2d} 95%<=3b={dc1['edges_95pct_le3bit']:2d} M16={dc1['sum_M16']:3d} | "
            f"DC(1e-2): dE={dc3['delta_e2_mHa']:+5.2f} >75%0={dc3['edges_gt75pct_zero']:2d} M16={dc3['sum_M16']:3d}",
            flush=True,
        )

    # Pick baselines + top 5 trees by e2_sweep_mHa and DC sparsity for 24/63/24 and 11/127/37!
    top_names = list(
        dict.fromkeys(
            ["T_106_margin", "T_100_champ", "T_balanced_idx"]
            + [r["tree"] for r in sorted(res_15, key=lambda x: x["e2_sweep_mHa"])[:5]]
            + [r["tree"] for r in sorted(res_15, key=lambda x: -x["dont_care_sweep"][1]["edges_gt75pct_zero"])[:3]]
        )
    )

    print(f"\n=== 4. Evaluating {len(top_names)} Trees on 24/63/24 (13.47 mHa continuous) ===", flush=True)
    res_24 = []
    for tname in top_names:
        rec = evaluate_tree_on_checkpoint(tname, trees[tname], u_24, w_24, o_24, ctx, M_mmap, M_norm2, run_sweep=True)
        res_24.append(rec)
        dc1 = rec["dont_care_sweep"][1]
        print(
            f"  {tname:22s} | snap={rec['e2_snap_mHa']:6.2f} psd={rec['e2_psd_mHa']:6.2f} swp={rec['e2_sweep_mHa']:6.2f} "
            f"e1={rec['e1_snap_mHa']:5.2f} | DC(1e-3): dE={dc1['delta_e2_mHa']:+5.2f} >75%0={dc1['edges_gt75pct_zero']:2d} M16={dc1['sum_M16']:3d}",
            flush=True,
        )

    print(f"\n=== 5. Evaluating {len(top_names)} Trees on 11/127/37 (12.52 mHa continuous) ===", flush=True)
    res_11 = []
    for tname in top_names:
        rec = evaluate_tree_on_checkpoint(tname, trees[tname], u_11, w_11, o_11, ctx, M_mmap, M_norm2, run_sweep=True)
        res_11.append(rec)
        dc1 = rec["dont_care_sweep"][1]
        print(
            f"  {tname:22s} | snap={rec['e2_snap_mHa']:6.2f} psd={rec['e2_psd_mHa']:6.2f} swp={rec['e2_sweep_mHa']:6.2f} "
            f"e1={rec['e1_snap_mHa']:5.2f} | DC(1e-3): dE={dc1['delta_e2_mHa']:+5.2f} >75%0={dc1['edges_gt75pct_zero']:2d} M16={dc1['sum_M16']:3d}",
            flush=True,
        )

    out = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_bytes=peak_rss_bytes(),
        continuous_e2_mHa={"15_95_29": e2_cont_15, "24_63_24": e2_cont_24, "11_127_37": e2_cont_11},
        participation_ratios={"15_95_29": pr_15, "24_63_24": pr_24, "11_127_37": pr_11},
        graph_correlations=corrs,
        physical_clusters=cluster_diag,
        results_15_95_29=res_15,
        results_24_63_24=res_24,
        results_11_127_37=res_11,
    )
    save_json(ROOT / "exp1_phys_tree_results.json", out)
    print(f"\nDONE exp1 in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
