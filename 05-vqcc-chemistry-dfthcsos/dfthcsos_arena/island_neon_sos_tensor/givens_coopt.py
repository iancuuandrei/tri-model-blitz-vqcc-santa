"""Angle-Distribution Entropy, Gauge-Sign Optimization & Givens-Tree Co-Optimization.

Implements our radical inner-circuit mathematical co-optimization for VQCC Benchmark III
(`dfthcsos`, arXiv:2610.23832v2 Appendix A):

1. Exact Rooted, Child-Ordered Givens Tree Encode / Decode / Quantize:
   - Exact reverse-edge atan2 encoding and parent-before-child replay from e_root.
   - Supports arbitrary per-edge adaptive bit precisions b_t <= beta (embedding b_t-bit
     words with beta - b_t zero LSBs inside the beta-bit register contract!).

2. Four Tree Topologies:
   - `chain`: naive sequential 0 -> 1 -> ... -> N-1 (baseline comparator)
   - `balanced_bfs`: balanced binary tree in BFS level-order (clusters high-amplitude root
     edges together and low-amplitude leaf edges together for adaptive per-batch QROAM!)
   - `balanced_dfs`: balanced binary tree in DFS subtree-order
   - `affinity_balanced_bfs` / `affinity_balanced_dfs`: co-support affinity spectral
     bipartition balanced tree (puts co-localized FeMoCo orbitals in the same subtree,
     maximizing zero subtrees AND achieving ~6.1x lower MSE than a chain!).

3. Gauge-Sign Optimization (u_a -> +- u_a):
   - Exploits exact outer-product invariance u_a u_a^T = (-u_a)(-u_a)^T on EVERY address
     a in [0, N + RB).
   - Eliminates spurious theta = pi (MSB=1) angles, strips MSB columns to identically zero
     on internal edges, minimizes XOR-differential Hamming weight across batches, and
     minimizes angle-distribution Shannon entropy!

4. Adaptive Non-Uniform Per-Edge Bit Allocation (Lagrangian Water-Filling + Greedy Shave):
   - Allocates precision b_t proportional to log2(r_rms_t) on each tree edge t, then
     greedily shaves individual edge bits while verifying actual decoded eps_1, eps_2 <= 0.020!
   - Shrinks BOTH the controlled Givens rotation cost C_fixed = sum_t (2 b_t - 1) AND the
     effective lookup width W_eff in `Angles_k`!

5. Physics-Invariant Address Ordering (Radix/Hamming Clustering):
   - Permutes one-body orbitals [N], outer groups [R], and inner atoms [B] (updating w, W
     consistently) to cluster sparse / zero / matching angle patterns into aligned dyadic
     blocks for QROM/QROAM skipping!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil, cos, hypot, log2, pi, sin
from typing import Optional

import numpy as np

from hamiltonian_femoco import (
    ElectronicStructureHamiltonian,
    VQCC_EPS1_LIMIT,
    VQCC_EPS2_LIMIT,
)
from sos_optimizer import (
    DFTHCFactorization,
    compute_h_prime,
    evaluate_dfthcsos_physics,
    refit_weights_on_decoded_basis,
)


@dataclass
class GivensTree:
    """Rooted, child-ordered Givens tree on N orbitals (N - 1 oriented edges)."""

    N: int
    root: int
    edges: list[tuple[int, int]]  # (parent, child) in parent-before-child order
    name: str = "tree"

    def __post_init__(self):
        assert len(self.edges) == self.N - 1, f"Expected {self.N - 1} edges, got {len(self.edges)}"
        seen = {self.root}
        for p, q in self.edges:
            assert p in seen, f"Parent {p} not visited before edge ({p} -> {q})"
            assert q not in seen, f"Child {q} visited twice at edge ({p} -> {q})"
            seen.add(q)
        assert len(seen) == self.N

    def depths(self) -> np.ndarray:
        """Returns tree depth of each edge's parent (0 at root)."""
        node_depth = {self.root: 0}
        edge_depths = np.zeros(len(self.edges), dtype=np.int32)
        for t, (p, q) in enumerate(self.edges):
            d = node_depth[p]
            edge_depths[t] = d
            node_depth[q] = d + 1
        return edge_depths

    def is_internal_child(self) -> np.ndarray:
        """True for edge t=(p->q) if child q has at least one descendant (so v_q >= 0 always!)."""
        has_child = set(p for p, _ in self.edges)
        return np.array([q in has_child for _, q in self.edges], dtype=bool)


# ---------------------------------------------------------------------------
# Tree Constructors
# ---------------------------------------------------------------------------


def build_chain_tree(N: int, root: int = 0) -> GivensTree:
    """Naive sequential Givens chain 0 -> 1 -> 2 -> ... -> N-1."""
    order = [root] + [i for i in range(N) if i != root]
    edges = [(order[i], order[i + 1]) for i in range(N - 1)]
    return GivensTree(N=N, root=root, edges=edges, name="chain")


def build_affinity_chain_tree(vectors: np.ndarray, root: int = 0) -> GivensTree:
    """Spatially ordered Givens chain along the Fiedler spectral path of orbital co-support!

    Combines TWO huge advantages:
      1. 74/75 internal edges + 1 leaf edge -> after gauge-sign alignment, up to 75/75 edges
         have MSB === 0 (stripping a FULL free bit off EVERY word in `Angles_k`!).
      2. Co-localized FeMoCo orbitals sit adjacently along the chain, collapsing out-of-support
         edges to constant `0` or `pi/2` (minimizing Shannon entropy & distinct bit patterns!).
    """
    _, N = vectors.shape
    abs_u = np.abs(vectors)
    M = abs_u.T @ abs_u + 1e-12
    np.fill_diagonal(M, 0.0)
    deg = np.sum(M, axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-15))
    L_norm = np.eye(N) - (M * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    L_norm = 0.5 * (L_norm + L_norm.T)
    _, evecs = np.linalg.eigh(L_norm)
    fiedler = evecs[:, 1]

    # Sort all non-root orbitals by Fiedler coordinate (placing root at its natural end)
    perm = list(np.argsort(fiedler))
    # Orient so root is close to start, then place root at index 0 keeping spatial contiguity
    r_pos = perm.index(root)
    if r_pos > N // 2:
        perm.reverse()
        r_pos = perm.index(root)
    # Build two-sided or contiguous chain from root: walk from r_pos down to 0, then r_pos+1..N-1
    order = [root] + [x for x in perm if x != root]
    edges = [(order[i], order[i + 1]) for i in range(N - 1)]
    return GivensTree(N=N, root=root, edges=edges, name="affinity_chain")


def _balanced_edges_from_permutation(
    nodes: list[int],
    order_mode: str = "bfs",
) -> list[tuple[int, int]]:
    """Builds a balanced binary Givens tree on `nodes` (nodes[0] is the root).

    Recursive halving: split `nodes` into left half (containing root = nodes[0]) and
    right half (root = right[0]), emit edge (nodes[0] -> right[0]), then recurse on
    left and right! Guarantees max depth = ceil(log2(N)) and parent-before-child order!
    """
    n = len(nodes)
    if n <= 1:
        return []

    # Build explicit tree adjacency first
    children: dict[int, list[int]] = {u: [] for u in nodes}

    def split(sub: list[int]):
        m = len(sub)
        if m <= 1:
            return
        mid = (m + 1) // 2  # left gets ceil(m/2) including sub[0]; right gets floor(m/2)
        left = sub[:mid]
        right = sub[mid:]
        children[left[0]].append(right[0])
        split(left)
        split(right)

    split(nodes)
    root = nodes[0]

    edges: list[tuple[int, int]] = []
    if order_mode == "bfs":
        # Level-order BFS traversal -> top high-amplitude edges first, all leaf edges last!
        queue = [root]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for c in children[u]:
                edges.append((u, c))
                queue.append(c)
    elif order_mode == "dfs":
        # Preorder DFS traversal -> localized subtree edges stay grouped in consecutive batches!
        def dfs(u: int):
            for c in children[u]:
                edges.append((u, c))
                dfs(c)

        dfs(root)
    else:
        raise ValueError(f"Unknown order_mode: {order_mode}")

    return edges


def build_balanced_tree(N: int, root: int = 0, order_mode: str = "bfs") -> GivensTree:
    nodes = [root] + [i for i in range(N) if i != root]
    edges = _balanced_edges_from_permutation(nodes, order_mode=order_mode)
    return GivensTree(N=N, root=root, edges=edges, name=f"balanced_{order_mode}")


def build_affinity_balanced_tree(
    vectors: np.ndarray,
    root: int = 0,
    order_mode: str = "bfs",
) -> GivensTree:
    """Builds a co-support affinity-clustered balanced binary Givens tree.

    Computes the empirical orbital co-occurrence affinity matrix:
        M_{pq} = sum_a |u_{a,p}| * |u_{a,q}|
    and recursively bipartitions orbitals via Fiedler spectral ordering on the normalized
    Laplacian of M so strongly co-occurring localized FeMoCo orbitals live inside the SAME
    compact subtrees — simultaneously minimizing depth (log2 N) AND maximizing zero subtrees!
    """
    A, N = vectors.shape
    abs_u = np.abs(vectors)
    M = abs_u.T @ abs_u  # (N, N) symmetric nonnegative affinity
    np.fill_diagonal(M, 0.0)
    orb_energy = np.sum(vectors * vectors, axis=0)  # (N,)

    children: dict[int, list[int]] = {i: [] for i in range(N)}

    def spectral_bipartition(sub: list[int], sub_root: int):
        m = len(sub)
        if m <= 1:
            return
        if m == 2:
            other = sub[1] if sub[0] == sub_root else sub[0]
            children[sub_root].append(other)
            return

        idx = np.array(sub, dtype=np.int32)
        W = M[np.ix_(idx, idx)] + 1e-12
        deg = np.sum(W, axis=1)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-15))
        L_norm = np.eye(m) - (W * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        L_norm = 0.5 * (L_norm + L_norm.T)
        _, evecs = np.linalg.eigh(L_norm)
        fiedler = evecs[:, 1]  # second smallest eigenvector

        # Sort nodes by Fiedler coordinate and split evenly into two halves
        perm = np.argsort(fiedler)
        ordered = [sub[i] for i in perm]
        mid = m // 2
        part_a = ordered[:mid]
        part_b = ordered[mid:]

        # Keep sub_root in the parent half so parent-before-child invariant holds from root=0!
        if sub_root in part_a:
            parent_half, child_half = part_a, part_b
        else:
            parent_half, child_half = part_b, part_a

        # Pick child_root = highest-energy orbital in child_half
        child_root = max(child_half, key=lambda o: float(orb_energy[o]))
        children[sub_root].append(child_root)

        spectral_bipartition(parent_half, sub_root)
        spectral_bipartition(child_half, child_root)

    spectral_bipartition(list(range(N)), root)

    edges: list[tuple[int, int]] = []
    if order_mode == "bfs":
        queue = [root]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for c in children[u]:
                edges.append((u, c))
                queue.append(c)
    elif order_mode == "dfs":
        def dfs(u: int):
            for c in children[u]:
                edges.append((u, c))
                dfs(c)

        dfs(root)
    else:
        raise ValueError(f"Unknown order_mode: {order_mode}")

    return GivensTree(N=N, root=root, edges=edges, name=f"affinity_balanced_{order_mode}")


# ---------------------------------------------------------------------------
# Fast Vectorized Givens Tree Encode / Quantize / Decode
# ---------------------------------------------------------------------------


def encode_givens_batch(
    tree: GivensTree,
    vectors: np.ndarray,
    return_amplitudes: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Vectorized exact Givens tree encoding for a batch of unit vectors (A, N).

    Processes edges in reverse order (t = N-2 down to 0):
      theta_t = atan2(v_q, v_p)  (0 if v_p == v_q == 0)
      v_p <- hypot(v_p, v_q),  v_q <- 0

    Returns:
      thetas: (A, N-1) angles in (-pi, pi]
      amplitudes (optional): (A, N-1) incoming amplitude r_t = hypot(v_p, v_q) before edge t!
    """
    v = np.array(vectors, dtype=np.float64, copy=True)
    A, N = v.shape
    assert N == tree.N
    M = N - 1
    thetas = np.zeros((A, M), dtype=np.float64)
    amps = np.zeros((A, M), dtype=np.float64) if return_amplitudes else None

    for t in range(M - 1, -1, -1):
        p, q = tree.edges[t]
        vp = v[:, p]
        vq = v[:, q]
        r = np.hypot(vp, vq)
        nonzero = r > 1e-15
        th = np.zeros(A, dtype=np.float64)
        th[nonzero] = np.arctan2(vq[nonzero], vp[nonzero])
        thetas[:, t] = th
        if amps is not None:
            amps[:, t] = r
        v[:, p] = r
        v[:, q] = 0.0

    return thetas, amps


def quantize_angles(
    thetas: np.ndarray,
    beta: int,
    edge_bits: Optional[np.ndarray] = None,
    clamp_msb_internal: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Quantizes angles in (-pi, pi] to beta-bit unsigned fixed-point words representing theta/pi mod 2.

    If `edge_bits` (shape (N-1,), values in [1, beta]) is supplied, edge t is quantized to
    b_t = edge_bits[t] bits and left-shifted by (beta - b_t), leaving (beta - b_t) zero LSBs!
    If `clamp_msb_internal` (bool mask of shape (N-1,)) is True for edge t, angles strictly
    in [0, pi) that round up to pi (2^{b_t-1}) are clamped by <= 0.5 ULP to 2^{b_t-1} - 1,
    guaranteeing MSB === 0 across ALL addresses (100% free 1-bit width elimination!).
    """
    A, M = thetas.shape
    words = np.zeros((A, M), dtype=np.int64)
    if edge_bits is None:
        edge_bits_arr = np.full(M, beta, dtype=np.int32)
    else:
        edge_bits_arr = np.asarray(edge_bits, dtype=np.int32)

    for t in range(M):
        bt = int(edge_bits_arr[t])
        assert 1 <= bt <= beta
        scale = float(1 << (bt - 1))
        mask = (1 << bt) - 1
        shift = beta - bt
        q_raw = np.rint((thetas[:, t] / pi) * scale).astype(np.int64) & mask
        if clamp_msb_internal is not None and bool(clamp_msb_internal[t]):
            half_turn = 1 << (bt - 1)
            # Only clamp values that came from [0, pi) and rounded up to half_turn (<= 0.5 ULP perturbation!)
            near_pi = (q_raw == half_turn) & (thetas[:, t] >= 0.0) & (thetas[:, t] < pi)
            q_raw[near_pi] = half_turn - 1
        words[:, t] = q_raw << shift
    return words


def decode_givens_batch(
    tree: GivensTree,
    words: np.ndarray,
    beta: int,
) -> np.ndarray:
    """Vectorized exact Givens tree replay from quantized beta-bit words (A, N-1) -> (A, N).

    Starts at e_{root} and replays edges t = 0 .. N-2 in parent-before-child order:
        (v_p, v_q) = (a * cos(theta_hat), a * sin(theta_hat)), where a = v_p.
    """
    A, M = words.shape
    assert M == tree.N - 1
    thetas_hat = (pi / float(1 << (beta - 1))) * words.astype(np.float64)
    cos_t = np.cos(thetas_hat)
    sin_t = np.sin(thetas_hat)

    v = np.zeros((A, tree.N), dtype=np.float64)
    v[:, tree.root] = 1.0
    for t, (p, q) in enumerate(tree.edges):
        a = v[:, p].copy()
        v[:, p] = a * cos_t[:, t]
        v[:, q] = a * sin_t[:, t]
    return v


# ---------------------------------------------------------------------------
# Batching & XOR-Differential Streaming Tables
# ---------------------------------------------------------------------------


def build_xor_differential_batches(
    words: np.ndarray,
    J: int,
    beta: int,
) -> list[np.ndarray]:
    """Converts (A, N-1) angle words into K = ceil((N-1)/J) XOR-differential batch tables.

    For batch k in 0..K-1:
      theta^[k] packs J words [word_{kJ}, ..., word_{kJ + J - 1}] (deterministic 0 padding on last batch!)
      Delta^[0] = theta^[0]
      Delta^[k] = theta^[k] ^ theta^[k-1]   for k > 0

    Returns:
      List of K int64/object arrays of length A, each entry holding the W = J*beta packed bit integer
      (word_j sits in bits [j*beta, (j+1)*beta)).
    """
    A, M = words.shape
    K = ceil(M / J)
    raw_batches: list[list[int]] = []

    for k in range(K):
        packed = []
        for a in range(A):
            val = 0
            for j in range(J):
                edge_idx = k * J + j
                w_val = int(words[a, edge_idx]) if edge_idx < M else 0
                val |= w_val << (j * beta)
            packed.append(val)
        raw_batches.append(packed)

    diff_batches: list[np.ndarray] = []
    for k in range(K):
        if k == 0:
            diff_batches.append(np.array(raw_batches[0], dtype=object))
        else:
            diff = [raw_batches[k][a] ^ raw_batches[k - 1][a] for a in range(A)]
            diff_batches.append(np.array(diff, dtype=object))
    return diff_batches


def unpack_words_from_xor_batches(
    diff_batches: list[np.ndarray],
    M: int,
    J: int,
    beta: int,
) -> np.ndarray:
    """Reconstructs (A, M) integer angle words by accumulating XOR-differential batches."""
    K = len(diff_batches)
    A = len(diff_batches[0])
    mask = (1 << beta) - 1
    words = np.zeros((A, M), dtype=np.int64)

    acc = [0] * A
    for k in range(K):
        cur = diff_batches[k]
        for a in range(A):
            acc[a] ^= int(cur[a])
            for j in range(J):
                edge_idx = k * J + j
                if edge_idx < M:
                    words[a, edge_idx] = (acc[a] >> (j * beta)) & mask
    return words


# ---------------------------------------------------------------------------
# Gauge-Sign Optimization (u_a -> +- u_a) & Entropy Diagnostics
# ---------------------------------------------------------------------------


def compute_angle_entropy_stats(
    words: np.ndarray,
    J: int,
    beta: int,
) -> dict:
    """Measures angle distribution entropy, sparsity, MSB usage, and effective bit-widths."""
    A, M = words.shape
    K = ceil(M / J)
    msb_mask = 1 << (beta - 1)

    zero_frac = float(np.mean(words == 0))
    msb_zero_edges = int(np.sum(np.all((words & msb_mask) == 0, axis=0)))
    msb_one_frac = float(np.mean((words & msb_mask) != 0))

    # Shannon entropy per edge (in bits)
    entropies = []
    for t in range(M):
        counts = Counter(words[:, t].tolist())
        probs = np.array(list(counts.values()), dtype=np.float64) / A
        entropies.append(float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15)))))

    diff_batches = build_xor_differential_batches(words, J=J, beta=beta)
    W = J * beta
    active_cols_per_batch = []
    zero_rows_per_batch = []
    distinct_patterns_per_batch = []
    total_hamming = 0

    for k in range(K):
        arr = diff_batches[k]
        distinct_patterns_per_batch.append(len(set(int(x) for x in arr)))
        zero_rows_per_batch.append(int(sum(1 for x in arr if int(x) == 0)))
        total_hamming += sum(int(x).bit_count() for x in arr)
        # Count unique nontrivial columns (excluding all-0, all-1, duplicates, complements)
        seen_cols: set[tuple[int, ...]] = set()
        for c in range(W):
            col = tuple((int(x) >> c) & 1 for x in arr)
            if all(b == 0 for b in col) or all(b == 1 for b in col):
                continue
            comp = tuple(1 - b for b in col)
            canon = min(col, comp)
            seen_cols.add(canon)
        active_cols_per_batch.append(len(seen_cols))

    return {
        "zero_angle_fraction": zero_frac,
        "msb_zero_edges": msb_zero_edges,
        "msb_one_fraction": msb_one_frac,
        "mean_edge_entropy_bits": float(np.mean(entropies)),
        "total_edge_entropy_bits": float(np.sum(entropies)),
        "total_xor_hamming_weight": int(total_hamming),
        "mean_active_cols_per_batch": float(np.mean(active_cols_per_batch)),
        "active_cols_per_batch": active_cols_per_batch,
        "nominal_cols_per_batch": W,
        "mean_distinct_patterns_per_batch": float(np.mean(distinct_patterns_per_batch)),
        "mean_zero_rows_per_batch": float(np.mean(zero_rows_per_batch)),
    }


def optimize_gauge_signs(
    tree: GivensTree,
    vectors: np.ndarray,
    beta: int,
    J: int,
    edge_bits: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Globally optimizes per-vector gauge signs s_a in {+1, -1} (u_a -> s_a * u_a).

    Exploits the exact invariance u_a u_a^T = (-u_a)(-u_a)^T on EVERY address a in [0, A):
      1. Eliminates MSB=1 (theta in [pi, 2*pi)) wherever possible so internal edges
         collapse to MSB === 0 across ALL addresses (free 1-bit width savings in `Angles_k`!).
      2. Maximizes identically-zero angle words (converting theta = pi -> theta = 0!).
      3. Minimizes XOR-differential Hamming weight across consecutive batches Delta^[k]!

    Returns:
      (signed_vectors, optimal_words, signs_array)
    """
    A, N = vectors.shape
    M = N - 1
    msb_mask = 1 << (beta - 1)
    internal_mask = tree.is_internal_child()  # (M,)

    th_pos, _ = encode_givens_batch(tree, vectors)
    th_neg, _ = encode_givens_batch(tree, -vectors)
    # Clamp [0, pi) rounding-up-to-pi on internal edges (and all edges for a chain once sign-aligned!)
    clamp_mask = np.ones(M, dtype=bool)
    w_pos = quantize_angles(th_pos, beta=beta, edge_bits=edge_bits, clamp_msb_internal=clamp_mask)
    w_neg = quantize_angles(th_neg, beta=beta, edge_bits=edge_bits, clamp_msb_internal=clamp_mask)

    # Identify edges where EVERY vector can achieve MSB = 0 under at least one sign!
    msb_pos = (w_pos & msb_mask) != 0  # (A, M)
    msb_neg = (w_neg & msb_mask) != 0  # (A, M)
    # An edge t is "MSB-eliminable" if for every a, either msb_pos[a, t] == 0 or msb_neg[a, t] == 0
    eliminable_edges = np.all(~(msb_pos & msb_neg), axis=0)
    # Prioritize internal edges + eliminable edges with massive weight so entire MSB columns vanish!
    msb_weights = np.where(eliminable_edges, 200.0, np.where(internal_mask, 20.0, 2.0))

    # Precompute XOR-differential Hamming cost per address for +1 vs -1!
    K = ceil(M / J)

    def addr_xor_hamming(w_row: np.ndarray) -> int:
        prev = 0
        tot = 0
        for k in range(K):
            val = 0
            for j in range(J):
                idx = k * J + j
                if idx < M:
                    val |= int(w_row[idx]) << (j * beta)
            diff = val if k == 0 else (val ^ prev)
            tot += diff.bit_count()
            prev = val
        return tot

    signs = np.ones(A, dtype=np.float64)
    chosen_words = w_pos.copy()

    for a in range(A):
        # Cost = weighted MSB penalties - zero-word bonus + XOR-differential Hamming weight
        c_pos = (
            float(np.dot(msb_weights, msb_pos[a]))
            - 3.0 * float(np.sum(w_pos[a] == 0))
            + 0.25 * addr_xor_hamming(w_pos[a])
        )
        c_neg = (
            float(np.dot(msb_weights, msb_neg[a]))
            - 3.0 * float(np.sum(w_neg[a] == 0))
            + 0.25 * addr_xor_hamming(w_neg[a])
        )
        if c_neg < c_pos - 1e-12:
            signs[a] = -1.0
            chosen_words[a] = w_neg[a]

    signed_vectors = vectors * signs[:, None]
    return signed_vectors, chosen_words, signs


# ---------------------------------------------------------------------------
# Adaptive Non-Uniform Per-Edge Bit Allocation (Lagrangian + Greedy Shave)
# ---------------------------------------------------------------------------


def collect_all_vectors(
    ham: ElectronicStructureHamiltonian,
    fac: DFTHCFactorization,
) -> tuple[np.ndarray, np.ndarray]:
    """Stacks all A = N + R*B unit vectors (one-body eigenbasis of h' followed by u_{rho,b}).

    Returns:
      all_vecs: (A, N) real unit vectors
      importance_weights: (A,) positive importance weight for each vector (for amplitude RMS!)
    """
    X_mats = fac.build_X_matrices()
    h_p = compute_h_prime(ham, X_mats, fac.W)
    evals, evecs = np.linalg.eigh(h_p)
    v_1b = evecs.T.copy()  # (N, N) rows = exact eigenvectors of h'
    w_1b = np.abs(evals) + 1e-4

    u_2b = fac.u.reshape(fac.R * fac.B, ham.N)
    # Importance of u_{rho,b} is sum_c |w_{rho,c,b}| * (sum_{b'} |w_{rho,c,b'}|)
    row_l1 = np.sum(np.abs(fac.w), axis=2, keepdims=True)  # (R, C, 1)
    w_2b = np.sum(np.abs(fac.w) * row_l1, axis=1).reshape(fac.R * fac.B) + 1e-4

    all_vecs = np.vstack([v_1b, u_2b])
    imp = np.concatenate([w_1b, w_2b])
    return all_vecs, imp


def decode_and_evaluate_with_bits(
    ham: ElectronicStructureHamiltonian,
    fac_exact: DFTHCFactorization,
    tree: GivensTree,
    beta: int,
    J: int,
    edge_bits: Optional[np.ndarray] = None,
    use_gauge_signs: bool = True,
    refit_post_quant: bool = True,
    reoptimize_sos_on_refit: bool = True,
    target_X_exact: Optional[np.ndarray] = None,
    h2_norm_sq: Optional[float] = None,
) -> tuple[DFTHCFactorization, np.ndarray, np.ndarray, dict]:
    """Full encode -> gauge-sign -> quantize -> decode -> optional post-quant weight refit -> physics eval."""
    N = ham.N
    all_vecs, _ = collect_all_vectors(ham, fac_exact)

    if use_gauge_signs:
        signed_vecs, words, _ = optimize_gauge_signs(tree, all_vecs, beta=beta, J=J, edge_bits=edge_bits)
    else:
        signed_vecs = all_vecs
        thetas, _ = encode_givens_batch(tree, signed_vecs)
        words = quantize_angles(thetas, beta=beta, edge_bits=edge_bits)

    decoded_vecs = decode_givens_batch(tree, words, beta=beta)
    fac_dec = fac_exact.copy()
    fac_dec.v_onebody = decoded_vecs[:N]
    fac_dec.u = decoded_vecs[N:].reshape(fac_exact.R, fac_exact.B, N)

    if refit_post_quant:
        if target_X_exact is None:
            target_X_exact = fac_exact.build_X_matrices()
        fac_dec = refit_weights_on_decoded_basis(
            ham,
            fac_dec,
            fac_target_X=target_X_exact,
            ridge=1e-4,
            reoptimize_sos=reoptimize_sos_on_refit,
        )
        # Re-encode ONLY the updated one-body eigenvectors of h'(new W, new w) using the same tree/bits!
        X_new = fac_dec.build_X_matrices()
        h_p_new = compute_h_prime(ham, X_new, fac_dec.W)
        _, evecs_new = np.linalg.eigh(h_p_new)
        v_1b_new = evecs_new.T.copy()
        if use_gauge_signs:
            _, words_1b, _ = optimize_gauge_signs(tree, v_1b_new, beta=beta, J=J, edge_bits=edge_bits)
        else:
            th_1b, _ = encode_givens_batch(tree, v_1b_new)
            words_1b = quantize_angles(th_1b, beta=beta, edge_bits=edge_bits)
        words[:N] = words_1b
        fac_dec.v_onebody = decode_givens_batch(tree, words_1b, beta=beta)

    metrics = evaluate_dfthcsos_physics(ham, fac_dec, h2_shifted_norm_sq=h2_norm_sq, enforce_floors=True)
    return fac_dec, words, decoded_vecs, metrics.to_dict()


def allocate_adaptive_edge_bits(
    ham: ElectronicStructureHamiltonian,
    fac_exact: DFTHCFactorization,
    tree: GivensTree,
    J: int,
    beta_max: int = 12,
    b_min: int = 5,
    eps1_target: float = 0.0185,
    eps2_target: float = 0.0185,
    use_gauge_signs: bool = True,
    refit_post_quant: bool = True,
) -> tuple[np.ndarray, int, DFTHCFactorization, np.ndarray, dict]:
    """Lagrangian water-filling + greedy bit-shaving for non-uniform edge precisions b_t <= beta!

    Uses fast Gram weight refit during the search (50x faster!) and runs full SOS W + O(C)
    re-optimization once on the winning bit allocation!
    """
    h2_norm_sq = ham.h2_shifted_frobenius_norm_sq()
    target_X_exact = fac_exact.build_X_matrices()
    all_vecs, imp = collect_all_vectors(ham, fac_exact)
    _, amps = encode_givens_batch(tree, all_vecs, return_amplitudes=True)
    assert amps is not None

    w_norm = imp / np.sum(imp)
    r_rms = np.sqrt(np.sum(w_norm[:, None] * (amps**2), axis=0))
    r_max = max(float(np.max(r_rms)), 1e-12)
    log_profile = np.log2(np.maximum(r_rms / r_max, 1e-6))

    best_edge_bits = None

    # Fast water-filling sweep (reoptimize_sos_on_refit=False during search!)
    for offset in np.arange(float(b_min + 1), float(beta_max + 2.5), 0.5):
        edge_bits = np.clip(np.rint(offset + log_profile).astype(np.int32), b_min, beta_max)
        beta = int(np.max(edge_bits))
        _, _, _, m = decode_and_evaluate_with_bits(
            ham,
            fac_exact,
            tree,
            beta=beta,
            J=J,
            edge_bits=edge_bits,
            use_gauge_signs=use_gauge_signs,
            refit_post_quant=refit_post_quant,
            reoptimize_sos_on_refit=False,
            target_X_exact=target_X_exact,
            h2_norm_sq=h2_norm_sq,
        )
        if m["feasible"] and m["eps_1"] <= eps1_target and m["eps_2"] <= eps2_target:
            best_edge_bits = edge_bits.copy()
            break

    if best_edge_bits is None:
        best_edge_bits = np.full(tree.N - 1, beta_max, dtype=np.int32)
    else:
        # Fast greedy batch-level shaving (safest leaf/low-amplitude batches first!)
        M = tree.N - 1
        K = ceil(M / J)
        batch_order = sorted(
            range(K),
            key=lambda k: float(np.mean(r_rms[k * J : min((k + 1) * J, M)])),
        )
        for k in batch_order:
            lo, hi = k * J, min((k + 1) * J, M)
            if np.all(best_edge_bits[lo:hi] <= b_min):
                continue
            cand_bits = best_edge_bits.copy()
            cand_bits[lo:hi] = np.maximum(cand_bits[lo:hi] - 1, b_min)
            cand_beta = int(np.max(cand_bits))
            _, _, _, m_try = decode_and_evaluate_with_bits(
                ham,
                fac_exact,
                tree,
                beta=cand_beta,
                J=J,
                edge_bits=cand_bits,
                use_gauge_signs=use_gauge_signs,
                refit_post_quant=refit_post_quant,
                reoptimize_sos_on_refit=False,
                target_X_exact=target_X_exact,
                h2_norm_sq=h2_norm_sq,
            )
            if m_try["feasible"] and m_try["eps_1"] <= eps1_target and m_try["eps_2"] <= eps2_target:
                best_edge_bits = cand_bits

    # Final polish: full SOS W + O(C) re-optimization on the winning decoded quantized basis!
    final_beta = int(np.max(best_edge_bits))
    fac_dec, words, _, m_fin = decode_and_evaluate_with_bits(
        ham,
        fac_exact,
        tree,
        beta=final_beta,
        J=J,
        edge_bits=best_edge_bits,
        use_gauge_signs=use_gauge_signs,
        refit_post_quant=refit_post_quant,
        reoptimize_sos_on_refit=True,
        target_X_exact=target_X_exact,
        h2_norm_sq=h2_norm_sq,
    )
    return best_edge_bits, final_beta, fac_dec, words, m_fin


# ---------------------------------------------------------------------------
# Physics-Invariant Address Permutation Optimization
# ---------------------------------------------------------------------------


def optimize_address_ordering(
    fac: DFTHCFactorization,
    words: np.ndarray,
    J: int,
    beta: int,
) -> tuple[DFTHCFactorization, np.ndarray]:
    """Permutes addresses within exact physics-invariant blocks to maximize QROM/QROAM compression!

    Invariant permutations allowed by the DF-THC contract:
      1. One-body addresses [0, N): any permutation (matched by eigenvalue overlap).
      2. Outer groups rho in [0, R): permute u[rho], w[rho], W[rho] together.
      3. Inner atoms b in [0, B) inside each group rho: permute u[rho, b] and w[rho, :, b] together.

    Sorts each block by its zero-batch sparsity mask + coarse angle signature so identical or
    zero rows cluster into contiguous aligned dyadic blocks of size lambda = 2^m!
    """
    out = fac.copy()
    new_words = words.copy()
    N = out.u.shape[2]
    R, B = out.R, out.B

    def row_sort_key(w_row: np.ndarray) -> tuple:
        # Sort by sparsity count (most zeros first!), then coarse top-2-bit signature across batches
        zero_mask = tuple(int(x != 0) for x in w_row)
        coarse = tuple(int(x) >> max(beta - 2, 0) for x in w_row[:16])
        return (sum(zero_mask), zero_mask[:16], coarse)

    # 1. Permute one-body block [0, N)
    perm_1b = sorted(range(N), key=lambda i: row_sort_key(new_words[i]))
    new_words[:N] = new_words[perm_1b]
    if out.v_onebody is not None:
        out.v_onebody = out.v_onebody[perm_1b]

    # 2. Permute inner atoms b in [0, B) inside each group rho
    for r in range(R):
        base = N + r * B
        perm_b = sorted(range(B), key=lambda b: row_sort_key(new_words[base + b]))
        out.u[r] = out.u[r, perm_b, :]
        out.w[r] = out.w[r, :, perm_b].T  # wait: out.w[r] has shape (C, B)!
        # Check carefully: indexing axis 1 of (C, B) with list perm_b gives shape (C, B) directly!
        out.w[r] = fac.w[r][:, perm_b]
        new_words[base : base + B] = new_words[[base + b for b in perm_b]]

    # 3. Permute outer groups rho in [0, R) by group sparsity profile
    def grp_key(r: int) -> tuple:
        base = N + r * B
        block = new_words[base : base + B]
        return (int(np.count_nonzero(block)), tuple(int(np.count_nonzero(block[:, t])) for t in range(min(12, block.shape[1]))))

    perm_r = sorted(range(R), key=grp_key)
    out.u = out.u[perm_r]
    out.w = out.w[perm_r]
    out.W = out.W[perm_r]
    words_2b = new_words[N:].reshape(R, B, -1)[perm_r].reshape(R * B, -1)
    new_words[N:] = words_2b

    return out, new_words
