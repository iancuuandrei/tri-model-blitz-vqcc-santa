# SPDX-License-Identifier: Apache-2.0
"""Quantum-chemistry structural analysis of FeMoCo G_target:
  1. Inspect official Apache-2.0 sample_submission (65,60,60) group structure.
  2. Compare Eigenvectors vs Pivoted Cholesky vs Block-Localized Cholesky factors of G_target.
  3. Test whether clustering localized Cholesky factors into R=8 or R=9 groups gives
     dramatically better B=127 rank-1 THC representability!
"""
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

# 1. Inspect official sample_submission (65, 60, 60)
sample_p = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
if sample_p.exists():
    s = np.load(sample_p)
    Us = s["U"]  # (65, 60, 76)
    Ws = s["W"]  # (65, 60, 60)
    print(f"=== Official sample_submission: U={Us.shape}, W={Ws.shape} ===")
    # Check per-group orbital support (how localized are U[r] across the 76 orbitals?)
    orb_mass = (Us ** 2).mean(axis=1)  # (65, 76), sums to 1
    eff_orbs = 1.0 / (orb_mass ** 2).sum(axis=1)
    print(f"  Sample per-group effective #orbitals (1/sum p^2): min={eff_orbs.min():.1f}, med={np.median(eff_orbs):.1f}, max={eff_orbs.max():.1f}")
    # Check single-vector IPR
    ipr = (Us ** 4).sum(axis=2)
    print(f"  Sample per-vector eff #orbitals (1/IPR): min={(1/ipr).min():.1f}, med={np.median(1/ipr):.1f}, max={(1/ipr).max():.1f}")
    # Check pairwise correlation of U[r] orbital profiles across groups
    # Check Gram matrix of group X_r subspaces
    Phi_s = Us[..., rows] * Us[..., cols] * sc
    X_s = np.einsum("rbc,rbp->rcp", Ws, Phi_s)  # (65, 60, P)
    grp_fro = np.sqrt((X_s ** 2).sum(axis=(1, 2)))
    print(f"  Sample group ||X_r||_F: min={grp_fro.min():.3f}, med={np.median(grp_fro):.3f}, max={grp_fro.max():.3f}, sum_sq={(grp_fro**2).sum():.3f}")
    # Check effective rank of each group X_r
    sv_ranks = []
    for r in range(65):
        sv = np.linalg.svd(X_s[r], compute_uv=False)
        sv_ranks.append((sv > 1e-3).sum())
    print(f"  Sample group numerical rank (>1e-3): min={min(sv_ranks)}, med={np.median(sv_ranks):.1f}, max={max(sv_ranks)}")

# 2. Pivoted Cholesky of G_target (G_target is PSD up to tiny neg evals; clip to PSD first)
evals, evecs = np.linalg.eigh(G)
idx_desc = np.argsort(evals)[::-1]
evals = evals[idx_desc]
evecs = evecs[:, idx_desc]
print(f"\n=== G_target spectrum ===")
print(f"  min_eig={evals[-1]:.6e}, max_eig={evals[0]:.6f}, neg_norm={np.sqrt((evals[evals<0]**2).sum()):.6e}")

# Reconstruct top-K symmetric factor L_eig (K, P) for K=432
for K in [405, 432]:
    L_eig = evecs[:, :K].T * np.sqrt(np.maximum(evals[:K], 0.0))[:, None]  # (K, P)
    tail = np.sqrt((evals[K:] ** 2).sum())
    # Measure orbital localization of each eigenmode M_k (76x76)
    M_eig = np.zeros((K, N, N))
    M_eig[:, rows, cols] = L_eig / sc[None, :]
    M_eig[:, cols, rows] = M_eig[:, rows, cols]
    orb_w = (M_eig ** 2).sum(axis=2)  # (K, 76)
    orb_w /= np.maximum(orb_w.sum(axis=1, keepdims=True), 1e-30)
    eff_k = 1.0 / (orb_w ** 2).sum(axis=1)
    # Also spectral rank of each M_k
    s_ranks = []
    for k in range(K):
        evk = np.abs(np.linalg.eigvalsh(M_eig[k]))
        p = evk / max(evk.sum(), 1e-30)
        s_ranks.append(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
    print(f"  Eigenvectors K={K} (tail={1e3*tail:.3f} mHa): eff_orbs med={np.median(eff_k):.1f}, eff_rank(exp H) med={np.median(s_ranks):.1f}")

# 3. Pivoted Cholesky of G_psd (top 432) -> naturally localized in pair space!
G_psd = (evecs[:, :600] * np.maximum(evals[:600], 0.0)) @ evecs[:, :600].T
diag = np.diag(G_psd).copy()
K_chol = 432
L_chol = np.zeros((K_chol, P), dtype=np.float64)
pivots = []
for k in range(K_chol):
    p_idx = int(np.argmax(diag))
    d_val = diag[p_idx]
    if d_val <= 1e-14:
        break
    pivots.append(p_idx)
    v = G_psd[p_idx].copy()
    if k > 0:
        v -= L_chol[:k, p_idx] @ L_chol[:k]
    L_chol[k] = v / np.sqrt(d_val)
    diag -= L_chol[k] ** 2
    diag[p_idx] = 0.0
E_chol = L_chol.T @ L_chol - G
print(f"\n=== Pivoted Cholesky K={K_chol}: exact error_2 = {1e3*np.linalg.norm(E_chol):.3f} mHa ===")
M_chol = np.zeros((K_chol, N, N))
M_chol[:, rows, cols] = L_chol / sc[None, :]
M_chol[:, cols, rows] = M_chol[:, rows, cols]
orb_c = (M_chol ** 2).sum(axis=2)
orb_c /= np.maximum(orb_c.sum(axis=1, keepdims=True), 1e-30)
eff_c = 1.0 / (orb_c ** 2).sum(axis=1)
s_ranks_c = []
for k in range(K_chol):
    evk = np.abs(np.linalg.eigvalsh(M_chol[k]))
    p = evk / max(evk.sum(), 1e-30)
    s_ranks_c.append(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
print(f"  Pivoted Cholesky: eff_orbs min={eff_c.min():.1f}, med={np.median(eff_c):.1f}, max={eff_c.max():.1f}")
print(f"  Pivoted Cholesky: eff_rank(exp H) min={min(s_ranks_c):.1f}, med={np.median(s_ranks_c):.1f}, max={max(s_ranks_c):.1f}")

# 4. Check orbital locality of nuclear-norm checkpoint nuc_R8_B127_C54_s7.npz!
ck_p = HERE / "nuc_runs/nuc_R8_B127_C54_s7.npz"
if ck_p.exists():
    ck = np.load(ck_p)
    Uc, wc = ck["U"], ck["w"]
    orb_u = (Uc ** 2).mean(axis=1)
    eff_u = 1.0 / (orb_u ** 2).sum(axis=1)
    ipr_u = (Uc ** 4).sum(axis=2)
    print(f"\n=== nuc_R8_B127_C54_s7 (e2={1e3*float(ck['error_2']):.3f} mHa, lam2_l1={float(ck['lam2_l1']):.1f}) ===")
    print(f"  per-group eff_orbs: min={eff_u.min():.1f}, med={np.median(eff_u):.1f}, max={eff_u.max():.1f}")
    print(f"  per-vec eff_orbs (1/IPR): min={(1/ipr_u).min():.1f}, med={np.median(1/ipr_u):.1f}, max={(1/ipr_u).max():.1f}")
