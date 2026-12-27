# SPDX-License-Identifier: Apache-2.0
"""Test Pivoted-Cholesky orbital-clustered DF-THC representability & nuclear norm!

For K = R*C pivoted Cholesky vectors M_k of G_target:
  1. Compute exact nuclear norm floor (1/4) sum_k ||M_k||_*^2 vs Eigenvectors.
  2. Cluster the K localized Cholesky matrices into R balanced groups of exact size C
     using their orbital-support vectors (Ward / balanced k-means + pairwise swaps).
  3. Inspect the per-group effective orbital support AND test immediate B=127 rank-1
     projector initialization (truncated eigendecomposition of cluster matrices / ISDF
     + exact ridge solve for w_r) -> measure INITIAL error_2 BEFORE a single step of GPU training!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ref = np.load(HERE / "ref_femoco.npz")
G = ref["G_target"].astype(np.float64)
rows = ref["rows"].astype(np.int64)
cols = ref["cols"].astype(np.int64)
sc = ref["scale_pair"].astype(np.float64)
N = 76
P = len(rows)

# Check sample_submission U normalization
sample_p = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
if sample_p.exists():
    s = np.load(sample_p)
    Us = s["U"]
    nrms = np.linalg.norm(Us, axis=-1)
    print(f"Sample U shape={Us.shape}, norm min={nrms.min():.4f}, med={np.median(nrms):.4f}, max={nrms.max():.4f}")
    Un = Us / np.maximum(nrms[..., None], 1e-12)
    orb_m = (Un ** 2).mean(axis=1)
    eff_g = 1.0 / (orb_m ** 2).sum(axis=1)
    ipr = (Un ** 4).sum(axis=2)
    print(f"Sample normalized: per-group eff_orbs min={eff_g.min():.1f}, med={np.median(eff_g):.1f}, max={eff_g.max():.1f}")
    print(f"Sample normalized: per-vec 1/IPR min={(1/ipr).min():.1f}, med={np.median(1/ipr):.1f}, max={(1/ipr).max():.1f}")

# Build PSD G and pivoted Cholesky up to K=432
evals, evecs = np.linalg.eigh(G)
idx = np.argsort(evals)[::-1]
evals, evecs = evals[idx], evecs[:, idx]
G_psd = (evecs[:, :600] * np.maximum(evals[:600], 0.0)) @ evecs[:, :600].T

def pivoted_cholesky(G_mat: np.ndarray, K: int) -> np.ndarray:
    diag = np.diag(G_mat).copy()
    L = np.zeros((K, P), dtype=np.float64)
    for k in range(K):
        p_idx = int(np.argmax(diag))
        d_val = diag[p_idx]
        if d_val <= 1e-14:
            break
        v = G_mat[p_idx].copy()
        if k > 0:
            v -= L[:k, p_idx] @ L[:k]
        L[k] = v / np.sqrt(d_val)
        diag -= L[k] ** 2
        diag[p_idx] = 0.0
    return L

def nuc_floor(L: np.ndarray) -> float:
    tot = 0.0
    for k in range(len(L)):
        M = np.zeros((N, N))
        M[rows, cols] = L[k] / sc
        M[cols, rows] = M[rows, cols]
        tot += float(np.abs(np.linalg.eigvalsh(M)).sum()) ** 2
    return 0.25 * tot

L_chol_432 = pivoted_cholesky(G_psd, 432)
L_eig_432 = evecs[:, :432].T * np.sqrt(np.maximum(evals[:432], 0.0))[:, None]
print(f"\nNuclear norm floor (1/4 sum ||M_k||_*^2):")
print(f"  Eigenvectors K=432: {nuc_floor(L_eig_432):.2f} Ha")
print(f"  Pivoted Cholesky K=432: {nuc_floor(L_chol_432):.2f} Ha  (vs physical lower bound 130.46 Ha!)")
print(f"  Pivoted Cholesky K=405: e2={1e3*np.linalg.norm(L_chol_432[:405].T @ L_chol_432[:405] - G):.3f} mHa, nuc={nuc_floor(L_chol_432[:405]):.2f} Ha")
print(f"  Pivoted Cholesky K=400: e2={1e3*np.linalg.norm(L_chol_432[:400].T @ L_chol_432[:400] - G):.3f} mHa, nuc={nuc_floor(L_chol_432[:400]):.2f} Ha")

# Balanced clustering of K Cholesky matrices into R groups of size C by orbital profile!
def cluster_cholesky(L: np.ndarray, R: int, C: int, seed: int = 0) -> list[np.ndarray]:
    K = R * C
    Lk = L[:K]
    M = np.zeros((K, N, N))
    M[:, rows, cols] = Lk / sc[None, :]
    M[:, cols, rows] = M[:, rows, cols]
    # Orbital profile (weighted by Frobenius norm)
    prof = (M ** 2).sum(axis=2)  # (K, N)
    norms2 = prof.sum(axis=1)
    prof_n = prof / np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-15)

    rng = np.random.default_rng(seed)
    # k-means++ initialization on prof_n weighted by norms2
    centers = np.zeros((R, N))
    first = int(np.argmax(norms2))
    centers[0] = prof_n[first]
    for r in range(1, R):
        sims = prof_n @ centers[:r].T
        d2 = np.maximum(1.0 - sims.max(axis=1), 0.0) * (norms2 + 1e-6)
        probs = d2 / d2.sum()
        centers[r] = prof_n[rng.choice(K, p=probs)]

    # Balanced assignment via exact linear_sum_assignment (K x R*C)
    assign = np.zeros(K, dtype=np.int64)
    for it in range(25):
        cost = -(prof_n @ centers.T)  # (K, R)
        cost_rep = np.repeat(cost, C, axis=1)  # (K, K)
        _, col_ind = linear_sum_assignment(cost_rep)
        new_assign = col_ind // C
        if it > 0 and np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for r in range(R):
            sel = np.where(assign == r)[0]
            c_vec = (prof_n[sel] * np.sqrt(norms2[sel])[:, None]).sum(axis=0)
            centers[r] = c_vec / max(np.linalg.norm(c_vec), 1e-15)
    return [np.where(assign == r)[0] for r in range(R)]

# Test cluster representability with B rank-1 projectors via eigen-support + pivoted residual!
for (R, B, C) in [(8, 127, 54), (8, 127, 50), (9, 127, 45), (7, 127, 58), (8, 118, 50)]:
    K = R * C
    Lk = L_chol_432[:K]
    groups = cluster_cholesky(L_chol_432, R, C, seed=0)
    # For each group, collect top eigenvectors of each matrix M_k weighted by |lambda_ki|
    # and pick top B by pivoted QR / leverage in pair space!
    U_init = np.zeros((R, B, N), dtype=np.float64)
    w_init = np.zeros((R, B, C), dtype=np.float64)
    eff_orbs_list = []
    grp_errs = []
    for r, idxs in enumerate(groups):
        # Collect all candidate eigenvectors across the C matrices in group r
        cands = []
        weights = []
        M_grp = np.zeros((C, N, N))
        for ci, k in enumerate(idxs):
            Mk = np.zeros((N, N))
            Mk[rows, cols] = Lk[k] / sc
            Mk[cols, rows] = Mk[rows, cols]
            M_grp[ci] = Mk
            ev, Uv = np.linalg.eigh(Mk)
            # Keep significant eigencomponents
            order = np.argsort(np.abs(ev))[::-1]
            for j in order[:16]:
                if abs(ev[j]) > 1e-5:
                    cands.append(Uv[:, j])
                    weights.append(abs(ev[j]))
        cands = np.array(cands)  # (M_cand, N)
        weights = np.array(weights)
        # Project candidates to pair space (M_cand, P)
        Phi_c = cands[:, rows] * cands[:, cols] * sc[None, :]
        # Greedy weighted Orthogonal Matching Pursuit / pivoted selection of B candidates
        # maximizing captured energy of Lk[idxs] (C, P)!
        Target_r = Lk[idxs]  # (C, P)
        # Orthonormalize target basis Q_t (C, P)
        Q_t, _ = np.linalg.qr(Target_r.T)  # (P, C)
        Proj = Phi_c @ Q_t  # (M_cand, C)
        # Weighted by residual matrix Target_r
        # Simpler & faster: pivoted Cholesky on (Phi_c @ Target_r.T) (M_cand, C)!
        Score_mat = Phi_c @ Target_r.T  # (M_cand, C)
        # Gram-Schmidt in row space of Target_r? Even better: select B columns of Phi_c^T
        # by exact sequential residual reduction of Target_r!
        Res = Target_r.copy()  # (C, P)
        chosen = []
        Q_sel = np.zeros((B, P))
        for b in range(B):
            # Capture score for each candidate: ||Res @ phi_m||^2 / ||phi_m_perp||^2
            if b > 0:
                # orthogonalize Phi_c against Q_sel[b-1]
                q_prev = Q_sel[b - 1]
                Phi_c -= np.outer(Phi_c @ q_prev, q_prev)
            n2 = (Phi_c ** 2).sum(axis=1)
            valid = n2 > 1e-10
            dots = Res @ Phi_c.T  # (C, M_cand)
            cap = np.where(valid, (dots ** 2).sum(axis=0) / np.maximum(n2, 1e-10), -1.0)
            best_m = int(np.argmax(cap))
            chosen.append(best_m)
            q_new = Phi_c[best_m] / np.sqrt(n2[best_m])
            Q_sel[b] = q_new
            # Update Res
            Res -= np.outer(Res @ q_new, q_new)
        U_r = cands[chosen]
        U_r /= np.linalg.norm(U_r, axis=1, keepdims=True)
        U_init[r] = U_r
        # Exact ridge least-squares for w_r
        Phi_r = U_r[:, rows] * U_r[:, cols] * sc[None, :]  # (B, P)
        # Solve Phi_r.T @ w_r = Target_r.T => (Phi_r Phi_r.T + ridge I) w_r = Phi_r Target_r.T
        Gr = Phi_r @ Phi_r.T + 1e-8 * np.eye(B)
        w_r = np.linalg.solve(Gr, Phi_r @ Target_r.T)  # (B, C)
        w_init[r] = w_r
        X_r = w_r.T @ Phi_r  # (C, P)
        grp_errs.append(np.linalg.norm(X_r - Target_r))
        orb_m = (U_r ** 2).mean(axis=0)
        eff_orbs_list.append(1.0 / (orb_m ** 2).sum())

    Phi_all = U_init[..., rows] * U_init[..., cols] * sc
    X_all = np.einsum("rbc,rbp->rcp", w_init, Phi_all).reshape(-1, P)
    e2_0 = np.linalg.norm(X_all.T @ X_all - G)
    lam2_0 = 0.25 * float((np.abs(w_init).sum(axis=1) ** 2).sum())
    print(f"\n>>> ZERO-STEP PIVOTED-CHOLESKY CLUSTER INIT ({R},{B},{C}) [K={K}]:")
    print(f"    INITIAL error_2 = {1e3*e2_0:.3f} mHa!! | lam2_l1 = {lam2_0:.2f} Ha!!")
    print(f"    per-group eff_orbs: min={min(eff_orbs_list):.1f}, med={np.median(eff_orbs_list):.1f}, max={max(eff_orbs_list):.1f}")
    print(f"    per-group ||X_r - L_r||_F: {[round(1e3*e, 1) for e in grp_errs]} mHa")
    np.savez(HERE / f"nuc_runs/chol_init_R{R}_B{B}_C{C}.npz", U=U_init, w=w_init, error_2=e2_0, lam2_l1=lam2_0, R=R, B=B, C=C)
