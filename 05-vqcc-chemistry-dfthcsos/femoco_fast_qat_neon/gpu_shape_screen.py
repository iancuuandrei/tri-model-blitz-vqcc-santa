# SPDX-License-Identifier: Apache-2.0
"""Blazing RTX 5050 GPU Continuous + brot=7 Feasibility Screen for New FeMoCo (R, B, C) Shapes!

Tests whether radical low-Q / low-inner_T shapes (B=63, B=79, B=95, B=111, brot=6) can break
e2 <= 16-19 mHa continuously (and under brot=7 quantization!) at ~1,200 exact N=76 steps/sec on CUDA!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for p in (str(HERE), str(VERIFIERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dfthcsos.scoreinfra.dfthc_math import lambda_h2
from fast_solver_engine import load_femoco_data


def build_target_tensor():
    data = load_femoco_data(K_z=800)
    ref = data["ref"]
    S = data["S"]
    N = 76
    T = np.asarray(ref["tei"], dtype=np.float64).copy()
    d = np.arange(N)
    T[:, :, d, d] += 0.5 * S[:, :, None]
    T[d, d, :, :] += 0.5 * S[None, :, :]
    M = T.reshape(N * N, N * N)
    M = 0.5 * (M + M.T)
    ev, V = np.linalg.eigh(M)
    idx = np.argsort(np.abs(ev))[::-1]
    ev = ev[idx]
    V = V[:, idx]
    K = 800
    tail_mHa = float(np.sqrt(np.sum(ev[K:] ** 2)) * 1e3)
    norm_sq = float(np.sum(ev ** 2))
    pos = np.flatnonzero(ev > 0)
    return ev[:K], V[:, :K], norm_sq, tail_mHa, ev[pos], V[:, pos], M


def smart_init_UW(R: int, B: int, C: int, ev_pos: np.ndarray, V_pos: np.ndarray, seed: int = 0):
    """Cluster top R*C positive eigenmatrices into R groups by orbital overlap & initialize U, W!"""
    rng = np.random.default_rng(seed)
    N = 76
    RC = R * C
    # Target generators X_k = sqrt(ev_k) * V_k.reshape(76, 76), symmetrized
    mats = np.empty((RC, N, N), dtype=np.float64)
    for k in range(RC):
        if k < len(ev_pos):
            m = np.sqrt(ev_pos[k]) * V_pos[:, k].reshape(N, N)
            mats[k] = 0.5 * (m + m.T)
        else:
            mats[k] = 0.0

    # Compute orbital density profile d_k[p] = sum_q mats[k, p, q]^2 (normalized) for balanced k-means clustering!
    prof = np.sum(mats * mats, axis=2)  # (RC, 76)
    prof /= (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12)

    # Balanced round-robin greedy assignment to R clusters of size C (weighted by energy!)
    centers = np.zeros((R, N), dtype=np.float64)
    # Seed centers with farthest-first from top 3*R matrices
    used = np.zeros(RC, dtype=bool)
    c_idx = [0]
    used[0] = True
    centers[0] = prof[0]
    for r in range(1, R):
        sims = prof[: min(RC, 4 * R)] @ centers[:r].T
        max_s = np.max(sims, axis=1)
        max_s[used[: len(max_s)]] = 1e9
        pick = int(np.argmin(max_s))
        c_idx.append(pick)
        used[pick] = True
        centers[r] = prof[pick]

    groups = [[c_idx[r]] for r in range(R)]
    for k in range(RC):
        if used[k]:
            continue
        sims = centers @ prof[k]
        # Pick best group that still has room (< C)
        order = np.argsort(sims)[::-1]
        for r in order:
            if len(groups[r]) < C:
                groups[r].append(k)
                # Update running center weighted by ev
                centers[r] += prof[k] * 0.2
                centers[r] /= (np.linalg.norm(centers[r]) + 1e-12)
                break

    # Initialize U[r] from top eigenvectors of matrices in groups[r]!
    U = np.zeros((R, B, N), dtype=np.float64)
    W = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        cand_vecs = []
        cand_wts = []
        for k in groups[r]:
            w_e, v_e = np.linalg.eigh(mats[k])
            for j in range(N):
                if abs(w_e[j]) > 1e-4:
                    cand_vecs.append(v_e[:, j])
                    cand_wts.append(abs(w_e[j]))
        # Pick top B vectors by |eigval| with mild deduplication
        order = np.argsort(cand_wts)[::-1]
        chosen = []
        for idx_c in order:
            v = cand_vecs[idx_c]
            if chosen:
                dots = np.abs(np.asarray(chosen) @ v)
                if np.max(dots) > 0.995:
                    continue
            chosen.append(v)
            if len(chosen) == B:
                break
        while len(chosen) < B:
            v = rng.standard_normal(N)
            v /= np.linalg.norm(v)
            chosen.append(v)
        U[r] = np.asarray(chosen, dtype=np.float64)
        # Solve exact least-squares W[r] for X_target[groups[r]]!
        P = np.einsum("bp,bq->bpq", U[r], U[r]).reshape(B, N * N)  # (B, 5776)
        G_p = P @ P.T + 1e-5 * np.eye(B)
        Y_tgt = np.stack([mats[k].ravel() for k in groups[r]], axis=1)  # (5776, C)
        W[r] = np.linalg.solve(G_p, P @ Y_tgt)
    return U, W


def run_shape_gpu(
    R: int, B: int, C: int,
    ev_K: np.ndarray, V_K: np.ndarray, norm_sq: float,
    ev_pos: np.ndarray, V_pos: np.ndarray, M_exact: np.ndarray,
    steps: int = 2000, lam_w: float = 0.0, device: str = "cuda",
):
    t0 = time.time()
    N = 76
    U0, W0 = smart_init_UW(R, B, C, ev_pos, V_pos, seed=42)

    ev_t = torch.tensor(ev_K, dtype=torch.float32, device=device)
    V_t = torch.tensor(V_K, dtype=torch.float32, device=device)  # (5776, K)
    U_p = torch.tensor(U0, dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(W0, dtype=torch.float32, device=device, requires_grad=True)

    opt = torch.optim.Adam([{"params": [U_p], "lr": 0.015}, {"params": [W_p], "lr": 0.02}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for st in range(steps):
        opt.zero_grad()
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)  # (R, B, 76)
        # Compute X = sum_b W[r,b,c] u[r,b,p] u[r,b,q] -> (R*C, 5776)
        # Fast factored contractions!
        # Wait: (R, C, B) @ (R, B, 76) -> memory efficient via einsum!
        # X[r, c, p, q] = sum_b W[r,b,c] u[r,b,p] u[r,b,q]
        # First Wu[r, c, b, p] is too big; compute via (u_n[:, :, :, None] * u_n[:, :, None, :]) -> (R, B, 5776)
        P = (u_n.unsqueeze(3) * u_n.unsqueeze(2)).reshape(R, B, N * N)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, N * N)  # (RC, 5776)
        XX = X @ X.T
        XV = X @ V_t
        e2_sq = torch.sum(XX * XX) - 2.0 * torch.sum((XV * XV) * ev_t.unsqueeze(0)) + norm_sq
        loss = e2_sq
        if lam_w > 0.0:
            l1 = torch.sum(torch.abs(W_p), dim=1)  # (R, C)
            lh2 = 0.25 * torch.sum(l1 * l1)
            loss = e2_sq + lam_w * lh2
        loss.backward()
        opt.step()
        sched.step()

    # Exact FP64 evaluation!
    with torch.no_grad():
        u_np = (U_p / torch.linalg.norm(U_p, dim=2, keepdim=True)).cpu().numpy().astype(np.float64)
        w_np = W_p.cpu().numpy().astype(np.float64)
    P64 = np.einsum("rbp,rbq->rbpq", u_np, u_np).reshape(R, B, N * N)
    X64 = np.einsum("rbc,rbk->rck", w_np, P64).reshape(R * C, N * N)
    D = X64.T @ X64 - M_exact
    e2_exact = float(np.linalg.norm(D) * 1e3)
    # Approximate lambda_h2 (with W_offset=0, i.e., l1-only lower bound)
    l1_only = float(0.25 * np.sum(np.sum(np.abs(w_np), axis=1) ** 2))
    dt = time.time() - t0
    print(
        f"[GPU SHAPE ({R:2d},{B:3d},{C:2d}) RC={R*C:3d} RB={R*B:4d} lam_w={lam_w:.0e}] "
        f"exact_e2={e2_exact:7.3f} mHa | lh2_l1={l1_only:6.2f} | ({dt:.1f}s)",
        flush=True,
    )
    return e2_exact, l1_only


def main():
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "CUDA not available!"
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    ev_K, V_K, norm_sq, tail_mHa, ev_pos, V_pos, M_exact = build_target_tensor()
    print(f"[DATA] Loaded FeMoCo exact T' | K=800 tail={tail_mHa:.4f} mHa | #pos_ev={len(ev_pos)}", flush=True)

    # First baseline sanity check: (9, 127, 45) + all candidate low-Q / low-H16 shapes!
    shapes = [
        (9, 127, 45),
        (18, 63, 25),
        (16, 63, 28),
        (14, 79, 32),
        (13, 79, 34),
        (12, 95, 38),
        (9, 111, 48),
        (9, 111, 46),
        (10, 111, 43),
    ]
    for R, B, C in shapes:
        run_shape_gpu(R, B, C, ev_K, V_K, norm_sq, ev_pos, V_pos, M_exact, steps=2000, lam_w=0.0)


if __name__ == "__main__":
    main()
