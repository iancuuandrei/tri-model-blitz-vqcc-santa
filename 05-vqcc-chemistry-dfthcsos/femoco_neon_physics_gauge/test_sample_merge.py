# SPDX-License-Identifier: Apache-2.0
"""Test clustering & compressing Official Apache-2.0 sample_submission (65,60,60)
into (9,127,45), (8,127,54), (8,127,50), (8,118,50), (7,127,58) at ZERO GPU steps!"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ref = np.load(HERE / "ref_femoco.npz")
G = ref["G_target"].astype(np.float64)
rows = ref["rows"].astype(np.int64)
cols = ref["cols"].astype(np.int64)
sc = ref["scale_pair"].astype(np.float64)
N = 76
P = len(rows)

# Load official Apache-2.0 sample_submission (65, 60, 60) AND reconstruct exact unit U from angle_words!
samp_p = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
s = np.load(samp_p)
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

edges_s = s["tree_edges"].astype(np.int64)
aw_s = s["angle_words"].astype(np.int64)
mx = int(aw_s.max())
brot_s = int(mx.bit_length())
half_s = float(1 << (brot_s - 1))
Us = decode_np(aw_s[N:] * (np.pi / half_s), edges_s).reshape(65, 60, N)
Ws = s["W"].astype(np.float64)  # (65, 60, 60)

# Verify exact sample e2
Phi_s = Us[..., rows] * Us[..., cols] * sc
X_s = np.einsum("rbc,rbp->rcp", Ws, Phi_s)  # (65, 60, P)
X_flat = X_s.reshape(-1, P)
e2_samp = np.linalg.norm(X_flat.T @ X_flat - G)
lam2_samp = 0.25 * float((np.abs(Ws).sum(axis=1) ** 2).sum())
print(f"Official sample (65,60,60) brot={brot_s}: exact e2={1e3*e2_samp:.3f} mHa | lam2_l1={lam2_samp:.2f} Ha")

# Compute per-group orbital signature & Frobenius energy
w_imp = np.abs(Ws).sum(axis=2)  # (65, 60) importance of each vector
orb_sig = np.einsum("rb,rbn->rn", w_imp, Us ** 2)
orb_sig /= np.maximum(np.linalg.norm(orb_sig, axis=1, keepdims=True), 1e-15)
# Pairwise subspace similarity between the 65 groups using their Phi_s projectors or orb_sig
Z_link = linkage(orb_sig, method="ward")

for (R, B, C) in [(9, 127, 45), (8, 127, 54), (8, 127, 50), (8, 118, 50), (7, 127, 58)]:
    labels = fcluster(Z_link, t=R, criterion="maxclust") - 1
    # Check cluster sizes
    counts = [int((labels == r).sum()) for r in range(R)]
    # Better: also try k-means balanced so no cluster has 15 groups and another has 1!
    # Actually let's measure Ward first, AND balanced-energy clustering!
    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)
    X_svd_all = []
    for r in range(R):
        g_idx = np.where(labels == r)[0]
        Xr = X_s[g_idx].reshape(-1, P)  # (n_g*60, P)
        # Exact SVD of Xr^T Xr via SVD of Xr!
        _, sv, Vt = np.linalg.svd(Xr, full_matrices=False)
        k_keep = min(C, len(sv))
        Target_r = np.zeros((C, P), dtype=np.float64)
        Target_r[:k_keep] = sv[:k_keep, None] * Vt[:k_keep]
        X_svd_all.append(Target_r)

        # Pool all vectors U from these groups, pick top B by deduplicated weight!
        Ur_pool = Us[g_idx].reshape(-1, N)  # (M, N)
        Wr_imp = w_imp[g_idx].reshape(-1)   # (M,)
        # Agglomeratively merge closest pairs |u_i . u_j| until len <= B (or greedy pick top weighted!)
        order = np.argsort(Wr_imp)[::-1]
        sel_u = []
        # Deduplicate near-identical vectors
        for thresh in (0.98, 0.995, 1.01):
            sel_u = []
            for idx_u in order:
                uv = Ur_pool[idx_u]
                if sel_u and thresh < 1.0:
                    if np.abs(np.asarray(sel_u) @ uv).max() > thresh:
                        continue
                sel_u.append(uv)
                if len(sel_u) == B:
                    break
            if len(sel_u) == B:
                break
        while len(sel_u) < B:
            # Pad with random orthogonalized perturbation
            v = np.random.default_rng(r * 1000 + len(sel_u)).standard_normal(N)
            sel_u.append(v / np.linalg.norm(v))
        Ur = np.asarray(sel_u, dtype=np.float64)
        Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
        U_out[r] = Ur
        Phi_r = Ur[:, rows] * Ur[:, cols] * sc[None, :]  # (B, P)
        Gr = Phi_r @ Phi_r.T + 1e-6 * np.eye(B)
        w_out[r] = np.linalg.solve(Gr, Phi_r @ Target_r.T)

    X_svd = np.vstack(X_svd_all)
    e2_svd = np.linalg.norm(X_svd.T @ X_svd - G)
    Phi_all = U_out[..., rows] * U_out[..., cols] * sc
    X_all = np.einsum("rbc,rbp->rcp", w_out, Phi_all).reshape(-1, P)
    e2_0 = np.linalg.norm(X_all.T @ X_all - G)
    lam2_0 = 0.25 * float((np.abs(w_out).sum(axis=1) ** 2).sum())
    print(f"Ward merge ({R},{B},{C}) groups={counts}: SVD-only e2={1e3*e2_svd:6.2f} mHa | ZERO-STEP init e2={1e3*e2_0:6.2f} mHa | lam2_l1={lam2_0:6.1f} Ha")
    np.savez(HERE / f"nuc_runs/samp_merge_R{R}_B{B}_C{C}.npz", U=U_out, w=w_out, error_2=e2_0, lam2_l1=lam2_0, R=R, B=B, C=C)
