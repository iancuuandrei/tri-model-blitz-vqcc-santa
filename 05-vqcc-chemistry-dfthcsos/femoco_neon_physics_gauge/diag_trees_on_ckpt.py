# SPDX-License-Identifier: Apache-2.0
"""Fast CPU diagnostic on converged checkpoints:
  1. Compare log_orig, hub_8, hub_8_tail, and data-driven U-energy hub trees for 7-bit quantization error_2!
  2. Measure exact angle-range sparsity (|q|<=15 killing bit5, |q|<=7 killing bit4, q==0) per column!
  3. Run exact O(C) Jacobi reduction on w to measure true nuclear-norm basin Lambda_H2!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

HERE = Path(__file__).resolve().parent
ref = np.load(HERE / "ref_femoco.npz")
G = ref["G_target"].astype(np.float64)
rows = ref["rows"].astype(np.int64)
cols = ref["cols"].astype(np.int64)
sc = ref["scale_pair"].astype(np.float64)
h1_base = ref["h1_base"].astype(np.float64)
const_gap = float(ref["const_gap"])
N = 76
P = len(rows)


def decode_np(theta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    u = np.zeros((*theta.shape[:-1], N), dtype=np.float64)
    u[..., 0] = 1.0
    cs, sn = np.cos(theta), np.sin(theta)
    for k, (p, c) in enumerate(edges):
        vp = u[..., int(p)].copy()
        vc = u[..., int(c)].copy()
        u[..., int(p)] = cs[..., k] * vp - sn[..., k] * vc
        u[..., int(c)] = sn[..., k] * vp + cs[..., k] * vc
    return u


def encode_q7(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    words = np.empty((*v.shape[:-1], N - 1), dtype=np.int64)
    for k in range(N - 2, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        x, y = v[..., p], v[..., c]
        t = np.arctan2(y, x)
        t = np.where(t >= 0.5 * math.pi, t - math.pi, np.where(t < -0.5 * math.pi, t + math.pi, t))
        r = x * np.cos(t) + y * np.sin(t)
        q = np.rint(t * (64.0 / math.pi)).astype(np.int64)
        wrap = q >= 32
        q = np.where(wrap, -32, q)
        r = np.where(wrap, -r, r)
        q = np.clip(q, -32, 31)
        v[..., p] = r
        words[..., k] = q % 128
    return words


def make_log_tree() -> np.ndarray:
    edges = [(a, a + span) for span in (1, 2, 4, 8, 16, 32, 64) for a in range(min(span, N - span))]
    return np.array(edges, dtype=np.int64)


def make_hub_tree(orb_e: np.ndarray, n_hubs: int = 8, reverse_leaves: bool = False) -> np.ndarray:
    others = sorted([o for o in range(1, N)], key=lambda o: -orb_e[o])
    hubs = [0] + others[: n_hubs - 1]
    leaves = others[n_hubs - 1 :]
    hub_edges = []
    span = 1
    while span < n_hubs:
        for a in range(min(span, n_hubs - span)):
            hub_edges.append((hubs[a], hubs[a + span]))
        span *= 2
    per_hub = [[] for _ in range(n_hubs)]
    for idx, lf in enumerate(leaves):
        per_hub[idx % n_hubs].append(lf)
    for h_i in range(n_hubs):
        per_hub[h_i].sort(key=lambda o: orb_e[o])
    leaf_edges = []
    max_len = max(len(x) for x in per_hub)
    for lvl in range(max_len):
        for h_i in range(n_hubs):
            if lvl < len(per_hub[h_i]):
                leaf_edges.append((hubs[h_i], per_hub[h_i][lvl]))
    if reverse_leaves:
        leaf_edges = leaf_edges[::-1]
    return np.array(hub_edges + leaf_edges, dtype=np.int64)


def jacobi_oc(w: np.ndarray, sweeps: int = 6) -> np.ndarray:
    w = w.copy()
    R, B, C = w.shape
    grid = np.linspace(-0.25 * math.pi, 0.25 * math.pi, 33)
    cs, sn = np.cos(grid), np.sin(grid)
    for r in range(R):
        wr = w[r]
        for _ in range(sweeps):
            imp = 0.0
            for i in range(C):
                for j in range(i + 1, C):
                    ai, aj = wr[:, i], wr[:, j]
                    cur = float(np.abs(ai).sum()) ** 2 + float(np.abs(aj).sum()) ** 2
                    ui = cs[None, :] * ai[:, None] - sn[None, :] * aj[:, None]
                    uj = sn[None, :] * ai[:, None] + cs[None, :] * aj[:, None]
                    vals = np.abs(ui).sum(axis=0) ** 2 + np.abs(uj).sum(axis=0) ** 2
                    k = int(np.argmin(vals))
                    if vals[k] < cur - 1e-8:
                        imp += cur - float(vals[k])
                        wr[:, i] = ui[:, k]
                        wr[:, j] = uj[:, k]
            if imp < 1e-5:
                break
        w[r] = wr
    return w


# Orbital energy from G_target
evals, evecs = ref["evals"], ref["evecs"]
orb_e = np.zeros(N)
for k in range(min(400, evecs.shape[1])):
    lam = max(float(evals[k]), 0.0)
    if lam <= 0: continue
    mat = np.zeros((N, N))
    mat[rows, cols] = evecs[:, k] / sc
    mat[cols, rows] = mat[rows, cols]
    orb_e += lam * np.diag(mat * mat)

for name in ("fadam_R9_B127_C45.npz", "fadam_R8_B127_C54.npz"):
    p = HERE / "nuc_runs" / name
    if not p.exists():
        continue
    d = np.load(p)
    U, w = d["U"].astype(np.float64), d["w"].astype(np.float64)
    R, B, C = w.shape
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    Phi = U[..., rows] * U[..., cols] * sc
    X = np.einsum("rbc,rbp->rcp", w, Phi).reshape(-1, P)
    e2_c = float(np.linalg.norm(X.T @ X - G))
    l1_raw = 0.25 * float((np.abs(w).sum(axis=1) ** 2).sum())
    w_jac = jacobi_oc(w, sweeps=4)
    l1_jac = 0.25 * float((np.abs(w_jac).sum(axis=1) ** 2).sum())

    # Estimate lambda_eff with W = -sum_b w_jac (rough zero-wB) and W = 0!
    print(f"\n=== {name} ({R},{B},{C}) ===")
    print(f"  Continuous e2 = {1e3*e2_c:.3f} mHa | lam2_l1 raw = {l1_raw:.2f} -> after O(C) Jacobi = {l1_jac:.2f} Ha!!")
    for W_name, W_try in [("W=0", np.zeros((R, C))), ("W=-w.sum", -w_jac.sum(axis=1))]:
        hx = W_try.ravel() @ (np.einsum("rbc,rbp->rcp", w_jac, Phi).reshape(-1, P))
        H1p = h1_base.copy()
        H1p[rows, cols] -= hx / sc
        H1p[cols, rows] -= hx / sc
        ev = np.linalg.eigvalsh(H1p)
        lam1 = float(np.abs(ev).sum())
        wB = W_try + w_jac.sum(axis=1)
        lam2 = 0.25 * float(((np.abs(w_jac).sum(axis=1) + np.abs(wB)) ** 2).sum())
        Lam = lam1 + lam2
        Egap = const_gap + (lam1 - float(ev.sum())) + 0.5 * float((W_try * W_try).sum())
        leff = math.sqrt(Egap * (2 * Lam - Egap)) if (0 < Egap < 2 * Lam) else float("inf")
        print(f"  Quick {W_name:9s}: Lam={Lam:6.2f} (lam1={lam1:5.2f}, lam2={lam2:6.2f}) | Egap={Egap:6.3f} | lam_eff={leff:6.3f}")

    # Compare trees for raw 7-bit snapping!
    # Also data-driven hub tree using actual U mass per orbital!
    u_orb_e = (U ** 2 * np.abs(w).sum(axis=2, keepdims=True)).sum(axis=(0, 1))
    trees = {
        "log_orig": make_log_tree(),
        "hub_8": make_hub_tree(orb_e, 8, False),
        "hub_8_tail": make_hub_tree(orb_e, 8, True),
        "hub_8_u": make_hub_tree(u_orb_e, 8, False),
        "hub_8_utail": make_hub_tree(u_orb_e, 8, True),
    }
    for tname, edges in trees.items():
        words = encode_q7(U.reshape(-1, N), edges)
        Uq = decode_np(words * (math.pi / 64.0), edges).reshape(R, B, N)
        Phi_q = Uq[..., rows] * Uq[..., cols] * sc
        Xq = np.einsum("rbc,rbp->rcp", w, Phi_q).reshape(-1, P)
        e2_q = float(np.linalg.norm(Xq.T @ Xq - G))
        sw = np.where(words >= 64, words - 128, words)
        pct_15 = 100.0 * float((np.abs(sw) <= 15).mean())
        pct_7 = 100.0 * float((np.abs(sw) <= 7).mean())
        pct_0 = 100.0 * float((sw == 0).mean())
        # Count columns where >=99% rows have |sw|<=15 (easily clampable!)
        col_98_15 = int(((np.abs(sw) <= 15).mean(axis=0) >= 0.98).sum())
        col_95_7 = int(((np.abs(sw) <= 7).mean(axis=0) >= 0.95).sum())
        print(
            f"  Tree {tname:12s}: raw 7-bit e2={1e3*e2_q:6.2f} mHa (de2=+{1e3*(e2_q-e2_c):5.2f}) | "
            f"|q|<=15: {pct_15:4.1f}% (cols>=98%: {col_98_15:2d}) | |q|<=7: {pct_7:4.1f}% (cols>=95%: {col_95_7:2d}) | q==0: {pct_0:4.1f}%"
        )
