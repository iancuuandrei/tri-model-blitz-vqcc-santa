# SPDX-License-Identifier: Apache-2.0
"""Test Depth-2/3 Heavy-Hub Trees vs log_tree on real FeMoCo h1_prime (with greedy 1-word polish!)."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as opt  # noqa: E402

N = 76


def make_heavy_hub_tree(orb_e: np.ndarray, n_hubs: int = 8) -> np.ndarray:
    """Depth-2/3 heavy-hub tree rooted at 0:
      - Top `n_hubs` highest-energy orbitals (forcing 0 as root) form a small log-depth tree
      - Remaining `N - n_hubs` orbitals attach as direct leaves to the hubs (round-robin
        or by affinity), ordered so each leaf edge compares 1 weak orbital against a strong hub!
    """
    others = sorted([o for o in range(1, N)], key=lambda o: -orb_e[o])
    hubs = [0] + others[: n_hubs - 1]
    leaves = others[n_hubs - 1 :]

    # Small log-depth tree on the n_hubs hubs
    hub_edges = []
    span = 1
    while span < n_hubs:
        for a in range(min(span, n_hubs - span)):
            hub_edges.append((hubs[a], hubs[a + span]))
        span *= 2

    # Attach leaves round-robin across hubs (weakest leaves attached FIRST in forward order ->
    # processed LAST in bottom-up order? WAIT: in bottom-up order, we want hub amplitude LARGE
    # when weak leaves are stripped! In bottom-up (reverse) order, edges at SMALL index k run LAST,
    # when hub has ALREADY accumulated all leaves at LARGER index k!
    # So putting leaves at SMALLER index k (or hubs last? No, parent-before-child requires hub_edges
    # BEFORE leaf_edges! Wait: within leaf_edges of the same hub h, the FIRST leaf edge (smaller k)
    # runs LAST in bottom-up, when hub h has ALREADY accumulated ALL later leaves of hub h!!
    # So order each hub's leaves from WEAKEST (smaller k) to STRONGEST (larger k)!)
    leaf_edges = []
    # Assign leaves to hubs round-robin (or strongest hub gets more)
    per_hub = [[] for _ in range(n_hubs)]
    for idx, lf in enumerate(leaves):
        per_hub[idx % n_hubs].append(lf)
    # Within each hub, sort leaves ASCENDING by energy (weakest at smallest k -> runs when hub norm is HUGE!)
    for h_i in range(n_hubs):
        per_hub[h_i].sort(key=lambda o: orb_e[o])
    # Interleave across hubs by ascending energy so weakest leaves are at front of leaf_edges
    max_len = max(len(x) for x in per_hub)
    for lvl in range(max_len):
        for h_i in range(n_hubs):
            if lvl < len(per_hub[h_i]):
                leaf_edges.append((hubs[h_i], per_hub[h_i][lvl]))

    edges = np.array(hub_edges + leaf_edges, dtype=np.int64)
    assert edges.shape == (N - 1, 2)
    visited = {0}
    for p, c in edges:
        assert int(p) in visited and int(c) not in visited
        visited.add(int(c))
    assert len(visited) == N
    return edges


def polish_1b_quick(H1p: np.ndarray, ev: np.ndarray, words_1b: np.ndarray, edges: np.ndarray, brot: int = 7) -> float:
    half = float(1 << (brot - 1))
    mod = 1 << brot
    q_max = 1 << (brot - 2)
    w_cur = words_1b.copy()
    u = opt.decode_np(w_cur * (math.pi / half), edges)
    R1 = np.einsum("j,jp,jq->pq", ev, u, u) - H1p
    e1_sq = float(np.sum(R1 * R1))
    order = np.argsort(-np.abs(ev))
    for _ in range(2):
        for j in order:
            ej = float(ev[j])
            if abs(ej) < 1e-4:
                continue
            R_m = R1 - ej * np.outer(u[j], u[j])
            for col in range(N - 1):
                ow = int(w_cur[j, col])
                so = ow - mod if ow >= half else ow
                best_w, best_sq, best_u = ow, e1_sq, u[j]
                for st in (-1, 1):
                    sn = so + st
                    if sn < -q_max or sn >= q_max:
                        continue
                    cw = sn % mod
                    tr = w_cur[j].copy()
                    tr[col] = cw
                    uc = opt.decode_np(tr * (math.pi / half), edges)
                    dsq = 2.0 * ej * (float(uc @ (R_m @ uc)) - float(u[j] @ (R_m @ u[j])))
                    if e1_sq + dsq < best_sq - 1e-13:
                        best_sq, best_w, best_u = e1_sq + dsq, cw, uc
                if best_w != ow:
                    w_cur[j, col] = best_w
                    u[j] = best_u
                    R1 = R_m + ej * np.outer(best_u, best_u)
                    e1_sq = best_sq
    return math.sqrt(max(0.0, e1_sq))


def main() -> None:
    ref = opt.load_ref()
    samp = np.load(HERE.parents[1] / "data/official/sample_submission/dfthcsos/submission.npz")
    U_s = samp["U"].astype(np.float64)
    U_s /= np.linalg.norm(U_s, axis=2, keepdims=True)
    w_s = samp["W"].astype(np.float64)
    W_s = samp["H2_I"].astype(np.float64) - w_s.sum(axis=1)
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    Phi_s = U_s[..., rows] * U_s[..., cols] * sc
    X_s = np.einsum("rbc,rbp->rcp", w_s, Phi_s)
    h1_p_vec = np.einsum("rc,rcp->p", W_s, X_s)
    h1_p_mat = np.zeros((N, N), dtype=np.float64)
    h1_p_mat[rows, cols] = h1_p_vec / sc
    h1_p_mat[cols, rows] = h1_p_vec / sc
    h1_prime = ref["h1_base"] - h1_p_mat
    ev1, vec1 = np.linalg.eigh(h1_prime)

    evals, evecs = ref["evals"], ref["evecs"]
    pair_aff = np.zeros((N, N), dtype=np.float64)
    for k in range(400):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = evecs[:, k] / sc
        mat[cols, rows] = evecs[:, k] / sc
        pair_aff += max(float(evals[k]), 0.0) * (mat * mat)
    orb_e = np.diag(pair_aff).copy()

    # Reorder orbitals in log_tree by descending energy so strongest orbitals are near root!
    ord_desc = np.array([0] + sorted(range(1, N), key=lambda o: -orb_e[o]), dtype=np.int64)
    trees = [
        ("log_orig", opt.make_log_tree()),
        ("log_desc", opt.make_log_tree(ord_desc)),
        ("hub_16", make_heavy_hub_tree(orb_e, 16)),
        ("hub_8", make_heavy_hub_tree(orb_e, 8)),
        ("hub_4", make_heavy_hub_tree(orb_e, 4)),
    ]
    for name, tree in trees:
        _, words = opt.encode_and_quantize_signed_gauge(vec1.T, tree, brot=7)
        u0 = opt.decode_np(words * (math.pi / 64.0), tree)
        e1_raw = 1e3 * float(np.linalg.norm(np.einsum("j,jp,jq->pq", ev1, u0, u0) - h1_prime))
        e1_pol = 1e3 * polish_1b_quick(h1_prime, ev1, words, tree, brot=7)
        s_w = np.where(words >= 64, words - 128, words)
        cols_5b = int(np.sum((s_w.min(axis=0) >= -16) & (s_w.max(axis=0) <= 15)))
        frac_in16 = float(np.mean((s_w >= -16) & (s_w <= 15)))
        frac_in8 = float(np.mean((s_w >= -8) & (s_w <= 7)))
        print(
            f"{name:10s}: raw e1={e1_raw:6.2f} -> pol e1={e1_pol:5.2f} mHa | "
            f"<=pi/4={100*frac_in16:5.1f}% <=pi/8={100*frac_in8:5.1f}% cols<=pi/4={cols_5b:2d}/75",
            flush=True,
        )


if __name__ == "__main__":
    main()
