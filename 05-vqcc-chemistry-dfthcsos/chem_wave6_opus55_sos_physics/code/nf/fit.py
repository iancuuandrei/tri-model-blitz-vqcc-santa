# SPDX-License-Identifier: Apache-2.0
"""Continuous two-body fitting: exact block refits, pruning and joint L-BFGS.

All heavy algebra runs on the GPU in float64 (block refits) or float32 (joint
L-BFGS on angles and weights, TF32 disabled); every reported error_2 is the
float64 residual.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .core import Kernels, decode_np, encode_np

# ---------------------------------------------------------------------------
# Exact block refit:  min_{M_r PSD, rank<=C} || T_r - P_r M_r P_r^T ||_F
# ---------------------------------------------------------------------------


def _whiten(Pr):
    """Pr (P, B) -> Q (P, B) orthonormal, Rm (B, B) upper triangular, Pr = Q Rm."""
    Q, Rm = torch.linalg.qr(Pr)
    return Q, Rm


def best_psd_rank(A, C):
    """Best PSD rank-<=C approximation (symmetric A): (A_C, eigvals, eigvecs)."""
    lam, vec = torch.linalg.eigh(0.5 * (A + A.T))
    lam_c = lam.clamp(min=0.0)
    order = torch.argsort(lam_c, descending=True)[:C]
    return lam_c[order], vec[:, order]


def group_refit(K: Kernels, u, w, groups=None, C=None, sweeps=1, verbose=False):
    """Block-coordinate exact refit of the copy weights (float64, GPU).

    u (R,B,N) unit vectors (torch float64), w (R,B,C0). Returns new w (R,B,C).
    Each group's PSD Gram M_r = w_r w_r^T is the optimal rank-<=C PSD fit of
    the residual target T_r = G - sum_{s != r} P_s M_s P_s^T in the span of P_r.
    """
    R, B, _ = w.shape
    C = w.shape[2] if C is None else C
    G = K.g64()
    Pk = K.pack(u)  # R,B,P float64
    V = [Pk[r].T @ w[r] for r in range(R)]  # P x C_r
    S = sum(v @ v.T for v in V)
    wn = torch.zeros(R, B, C, device=w.device, dtype=w.dtype)
    wn[:, :, :min(C, w.shape[2])] = w[:, :, :min(C, w.shape[2])]
    for sw in range(sweeps):
        for r in (range(R) if groups is None else groups):
            S = S - V[r] @ V[r].T
            T = G - S
            Q, Rm = _whiten(Pk[r].T)
            A = Q.T @ T @ Q
            lam, vec = best_psd_rank(A, C)
            Z = vec * lam.sqrt()                     # whitened factor (B, C')
            Wr = torch.linalg.solve_triangular(Rm, Z, upper=True)  # w_r with P_r w_r = Q Z
            wr = torch.zeros(B, C, device=w.device, dtype=w.dtype)
            wr[:, :Wr.shape[1]] = Wr
            wn[r] = wr
            V[r] = Pk[r].T @ wr
            S = S + V[r] @ V[r].T
        if verbose:
            print(f"  refit sweep {sw}: error_2 = {torch.linalg.norm(S - G).item():.6f}", flush=True)
    return wn


def removal_costs(K: Kernels, u, w, r, C):
    """Captured-energy loss of dropping each vector of group r (others fixed).

    Returns (B,) tensor of loss increases (in error_2^2 units) for the optimal
    rank-<=C refit of group r without that vector.
    """
    G = K.g64()
    Pk = K.pack(u)
    R, B, _ = w.shape
    S = sum(Pk[s].T @ w[s] @ (Pk[s].T @ w[s]).T for s in range(R) if s != r)
    T = G - S
    Q, Rm = _whiten(Pk[r].T)
    A = Q.T @ T @ Q
    lam0, _ = best_psd_rank(A, C)
    base = (lam0 ** 2).sum()
    Rinv_T = torch.linalg.inv(Rm).T          # columns: dual directions n_j (unnormalized)
    out = torch.empty(B, device=u.device, dtype=u.dtype)
    I = torch.eye(B, device=u.device, dtype=u.dtype)
    for j in range(B):
        n = Rinv_T[:, j]
        n = n / torch.linalg.norm(n)
        Pi = I - torch.outer(n, n)
        lam, _ = best_psd_rank(Pi @ A @ Pi, C)
        out[j] = base - (lam ** 2).sum()
    return out


def prune_to(K: Kernels, u, w, B_new, C_new, verbose=True, refit_sweeps=1):
    """Greedy removal of the cheapest vector per group per round, then exact refit.

    u (R,B,N) float64 torch, w (R,B,C). Returns (u', w', kept_indices) with
    B_new vectors and C_new copies per group.
    """
    R, B, _ = w.shape
    keep = [list(range(B)) for _ in range(R)]
    u_cur, w_cur = u.clone(), group_refit(K, u, w, C=C_new, sweeps=refit_sweeps)
    while u_cur.shape[1] > B_new:
        Bc = u_cur.shape[1]
        u_next = torch.empty(R, Bc - 1, u.shape[2], device=u.device, dtype=u.dtype)
        w_next = torch.empty(R, Bc - 1, C_new, device=u.device, dtype=u.dtype)
        for r in range(R):
            costs = removal_costs(K, u_cur, w_cur, r, C_new)
            j = int(torch.argmin(costs))
            idx = [i for i in range(Bc) if i != j]
            keep[r].pop(j)
            u_next[r] = u_cur[r, idx]
            w_next[r] = w_cur[r, idx]
        u_cur = u_next
        w_cur = group_refit(K, u_cur, w_next, C=C_new, sweeps=refit_sweeps)
        if verbose:
            e = K.error2(u_cur, w_cur, exact=True).item()
            print(f"  pruned to B={u_cur.shape[1]}: error_2 = {e:.6f}", flush=True)
    return u_cur, w_cur, keep


# ---------------------------------------------------------------------------
# Joint L-BFGS on (theta, w)
# ---------------------------------------------------------------------------


def lbfgs_joint(K: Kernels, theta, w, edges, iters=200, lr=1.0, history=50,
                fix_theta=False, fix_w=False, log_every=50, tag="", time_limit=None):
    """Minimize error_2^2 over Givens angles and weights (float32, GPU).

    theta (R,B,N-1), w (R,B,C) numpy float64. Returns updated numpy arrays.
    """
    dev = K.device
    th = torch.tensor(theta, device=dev, dtype=torch.float32, requires_grad=not fix_theta)
    wt = torch.tensor(w, device=dev, dtype=torch.float32, requires_grad=not fix_w)
    params = ([th] if not fix_theta else []) + ([wt] if not fix_w else [])
    opt = torch.optim.LBFGS(params, lr=lr, max_iter=iters, history_size=history,
                            tolerance_grad=1e-12, tolerance_change=1e-16,
                            line_search_fn="strong_wolfe")
    edges_t = edges
    state = {"n": 0, "t0": time.time(), "best": math.inf}

    def closure():
        opt.zero_grad()
        u = K.decode(th, edges_t)
        F = K.residual(u, wt)
        loss = (F * F).sum()
        loss.backward()
        state["n"] += 1
        e = math.sqrt(loss.item())
        state["best"] = min(state["best"], e)
        if log_every and state["n"] % log_every == 0:
            print(f"  {tag} eval {state['n']}: error_2 ~ {e:.6f}  ({time.time() - state['t0']:.1f}s)", flush=True)
        return loss

    opt.step(closure)
    return th.detach().double().cpu().numpy(), wt.detach().double().cpu().numpy()


def exact_error2(K: Kernels, theta, w, edges) -> float:
    u = torch.tensor(decode_np(theta, edges), device=K.device, dtype=torch.float64)
    return K.error2(u, torch.tensor(w, device=K.device, dtype=torch.float64), exact=True).item()
