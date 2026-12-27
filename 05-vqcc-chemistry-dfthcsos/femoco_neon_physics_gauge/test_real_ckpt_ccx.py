# SPDX-License-Identifier: Apache-2.0
"""Measure exact Shared-Kernel v3 CCX/pass on ACTUAL FeMoCo checkpoints with hub_8_tail + orbital alignment!"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full_xor_compiler as fxc
import shared_kernel_compiler as skc

ref = np.load(HERE / "ref_femoco.npz")
rows, cols, sc = ref["rows"].astype(np.int64), ref["cols"].astype(np.int64), ref["scale_pair"].astype(np.float64)
evals, evecs = ref["evals"], ref["evecs"]
N = 76

orb_e = np.zeros(N)
for k in range(min(400, evecs.shape[1])):
    lam = max(float(evals[k]), 0.0)
    if lam <= 0: continue
    mat = np.zeros((N, N))
    mat[rows, cols] = evecs[:, k] / sc
    mat[cols, rows] = mat[rows, cols]
    orb_e += lam * np.diag(mat * mat)

def encode_q7(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy(); v /= np.linalg.norm(v, axis=-1, keepdims=True)
    words = np.empty((*v.shape[:-1], N - 1), dtype=np.int64)
    for k in range(N - 2, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        x, y = v[..., p], v[..., c]
        t = np.arctan2(y, x)
        t = np.where(t >= 0.5 * math.pi, t - math.pi, np.where(t < -0.5 * math.pi, t + math.pi, t))
        r = x * np.cos(t) + y * np.sin(t)
        q = np.rint(t * (64.0 / math.pi)).astype(np.int64)
        wrap = q >= 32
        q = np.where(wrap, -32, q); r = np.where(wrap, -r, r)
        q = np.clip(q, -32, 31)
        v[..., p] = r
        words[..., k] = q % 128
    return words

def make_hub_tree(n_hubs: int = 8, reverse_leaves: bool = True) -> np.ndarray:
    others = sorted([o for o in range(1, N)], key=lambda o: -orb_e[o])
    hubs = [0] + others[: n_hubs - 1]
    leaves = others[n_hubs - 1 :]
    hub_edges = [(hubs[a], hubs[a + span]) for span in (1, 2, 4, 8) if span < n_hubs for a in range(min(span, n_hubs - span))]
    per_hub = [[] for _ in range(n_hubs)]
    for idx, lf in enumerate(leaves):
        per_hub[idx % n_hubs].append(lf)
    for h_i in range(n_hubs):
        per_hub[h_i].sort(key=lambda o: orb_e[o])
    leaf_edges = []
    for lvl in range(max(len(x) for x in per_hub)):
        for h_i in range(n_hubs):
            if lvl < len(per_hub[h_i]):
                leaf_edges.append((hubs[h_i], per_hub[h_i][lvl]))
    if reverse_leaves:
        leaf_edges = leaf_edges[::-1]
    return np.array(hub_edges + leaf_edges, dtype=np.int64)

def align_by_dominant_orbital(U_2b: np.ndarray, words_2b: np.ndarray) -> np.ndarray:
    """Legal (S_B)^R alignment: sort each group's B vectors by (argmax |u_p|, -|u_max|) so vectors
    localized on the same leaf orbital pack into the SAME 16-row high block!"""
    R, B, _ = U_2b.shape
    w3 = words_2b.reshape(R, B, N - 1).copy()
    for r in range(R):
        dom = np.argmax(np.abs(U_2b[r]), axis=1)
        mag = -np.max(np.abs(U_2b[r]), axis=1)
        order = np.lexsort((mag, dom))
        w3[r] = w3[r, order]
    return w3.reshape(R * B, N - 1)

for fname, J in [("fadam_R9_B127_C45.npz", 5), ("fadam_R8_B127_C54.npz", 6), ("fadam_R8_B127_C54.npz", 5)]:
    d = np.load(HERE / "nuc_runs" / fname)
    U = d["U"].astype(np.float64)
    R, B, _ = U.shape
    edges = make_hub_tree(8, reverse_leaves=True)
    w2 = encode_q7(U.reshape(-1, N), edges)
    w1 = encode_q7(np.eye(N), edges)  # dummy localized 1-body

    for mode in ("raw_order", "dom_orb_aligned"):
        w2_m = align_by_dominant_orbital(U, w2) if mode == "dom_orb_aligned" else w2
        wall = np.vstack([w1, w2_m])
        A = wall.shape[0]
        K = math.ceil((N - 1) / J)
        padded = np.pad(wall, ((0, 0), (0, K * J - (N - 1))), mode="constant")
        prev = np.zeros((A, J), dtype=np.int64)
        tot = 0
        per_k = []
        for k in range(K):
            cur = padded[:, k * J : (k + 1) * J]
            delta = cur ^ prev
            prev = cur
            _, st = skc.compile_shared_kernel_circuit(delta, brot=7, group_size=0, seed=k)
            tot += st["ccx"]
            per_k.append(st["ccx"])
        print(f"{fname} J={J} [{mode:15s}] (NO RM coding yet!): total={tot:4d} CCX/pass | per_k={per_k}")
