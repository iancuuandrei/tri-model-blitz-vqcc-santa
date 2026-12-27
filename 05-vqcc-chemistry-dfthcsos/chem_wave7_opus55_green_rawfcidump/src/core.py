# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""GPU core: closed-form Givens-tree decoding, packing, the e2 residual and exact metrics.

Closed form of the official decoder (``reconstruct_u_vectors``): with edges applied in
parent-before-child order and the child register still zero when its edge is applied,

    A_0 = 1,   A_c = A_p * prod_{e in children(p), e before (p,c)} cos(theta_e) * sin(theta_(p,c)),
    u_k = A_k * prod_{e in children(k)} cos(theta_e).

So every component is a signed product of cos/sin of a fixed index set, which we gather
in one vectorized op (exactly the same numbers as the sequential official loop).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from common import I_IDX, J_IDX, N, P, PAIR, SCALE

# ----------------------------------------------------------------------------- tree


def check_tree(edges) -> np.ndarray:
    edges = np.asarray(edges, dtype=np.int64)
    assert edges.shape == (N - 1, 2)
    seen = {0}
    for p, c in edges:
        assert p in seen and c not in seen, "tree must be rooted at 0, parent before child"
        seen.add(int(c))
    return edges


def factor_index(edges) -> np.ndarray:
    """(N, L) indices into cat([cos(theta), sin(theta), 1]) (width 2*(N-1)+1)."""
    edges = check_tree(edges)
    T = N - 1
    ONE = 2 * T
    children = {k: [] for k in range(N)}
    for t, (p, c) in enumerate(edges):
        children[int(p)].append((t, int(c)))
    A = {0: []}
    for t, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        before = [tt for tt, cc in children[p] if tt < t]
        A[c] = A[p] + list(before) + [T + t]  # cos indices = t, sin indices = T + t
    lists = []
    for k in range(N):
        lists.append(A[k] + [t for t, _ in children[k]])
    L = max(len(x) for x in lists)
    idx = np.full((N, L), ONE, dtype=np.int64)
    for k, x in enumerate(lists):
        idx[k, :len(x)] = x
    return idx


def encode(u: np.ndarray, edges) -> np.ndarray:
    """Exact inverse decoder: angles theta (radians, in (-pi, pi]) with decode(theta) = u/|u|.

    Reverse pass: undo edge (p, c) with theta = atan2(v[c], v[p]), which zeroes v[c].
    """
    edges = check_tree(edges)
    v = np.array(u, dtype=np.float64, copy=True)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    th = np.zeros(v.shape[:-1] + (N - 1,))
    for t in range(N - 2, -1, -1):
        p, c = edges[t]
        a, b = v[..., p].copy(), v[..., c].copy()
        th[..., t] = np.arctan2(b, a)
        v[..., p] = np.hypot(a, b)
        v[..., c] = 0.0
    return th


def decode_np(theta: np.ndarray, edges) -> np.ndarray:
    idx = factor_index(edges)
    cs = np.concatenate([np.cos(theta), np.sin(theta), np.ones(theta.shape[:-1] + (1,))], axis=-1)
    return np.prod(cs[..., idx], axis=-1)


def words_to_theta(words: np.ndarray, brot: int = 7) -> np.ndarray:
    return np.pi * np.asarray(words, dtype=np.float64) / (1 << (brot - 1))


def theta_to_words(theta: np.ndarray, brot: int = 7) -> np.ndarray:
    q = 1 << (brot - 1)
    return np.mod(np.rint(np.asarray(theta) / np.pi * q).astype(np.int64), 2 * q)


def amplitudes(theta: np.ndarray, edges) -> np.ndarray:
    """|v[p]| just before each edge (the quantization lever arm of each angle)."""
    edges = check_tree(edges)
    nv = theta.shape[0]
    v = np.zeros((nv, N))
    v[:, 0] = 1.0
    amp = np.zeros(theta.shape)
    for t, (p, c) in enumerate(edges):
        amp[:, t] = np.abs(v[:, p])
        co, si = np.cos(theta[:, t]), np.sin(theta[:, t])
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = co * pv - si * cv
        v[:, c] = si * pv + co * cv
    return amp


# ----------------------------------------------------------------------------- torch


class Core:
    """Holds the reference on the GPU and provides differentiable pieces."""

    def __init__(self, ref: dict, edges, device="cuda", R=9, B=127, C=45):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.dev = torch.device(device)
        self.R, self.B, self.C = R, B, C
        self.G64 = torch.tensor(ref["G"], device=self.dev, dtype=torch.float64)
        self.G32 = self.G64.float()
        self.h64 = torch.tensor(ref["h"], device=self.dev, dtype=torch.float64)
        self.const = float(ref["const"])
        self.ii = torch.tensor(I_IDX, device=self.dev)
        self.jj = torch.tensor(J_IDX, device=self.dev)
        self.sc64 = torch.tensor(SCALE, device=self.dev, dtype=torch.float64)
        self.sc32 = self.sc64.float()
        self.pair = torch.tensor(PAIR, device=self.dev)
        self.set_tree(edges)

    def set_tree(self, edges):
        self.edges = check_tree(edges)
        self.fidx = torch.tensor(factor_index(self.edges), device=self.dev)

    # decode: theta (..., 75) radians -> unit vectors (..., 76)
    def decode(self, theta):
        one = torch.ones(theta.shape[:-1] + (1,), device=theta.device, dtype=theta.dtype)
        cs = torch.cat([torch.cos(theta), torch.sin(theta), one], dim=-1)
        return cs[..., self.fidx].prod(dim=-1)

    def pack(self, u):
        sc = self.sc64 if u.dtype == torch.float64 else self.sc32
        return u[..., self.ii] * u[..., self.jj] * sc

    def xmat(self, Pk, w):
        """Pk (R,B,P), w (R,B,C) -> X (P, R*C) packed copies."""
        X = torch.matmul(w.transpose(1, 2), Pk)  # R,C,P
        return X.reshape(-1, Pk.shape[-1]).T

    def e2sq(self, X):
        G = self.G64 if X.dtype == torch.float64 else self.G32
        F = X @ X.T - G
        return (F * F).sum()

    def unpack(self, X):
        """X (P, K) -> (K, N, N)."""
        sc = self.sc64 if X.dtype == torch.float64 else self.sc32
        return (X / sc[:, None]).T[:, self.pair]


# ----------------------------------------------------------------------------- exact metrics


def metrics_exact(u_all: np.ndarray, w: np.ndarray, Wid: np.ndarray, ref: dict, detail=False) -> dict:
    """Float64 reimplementation of the official evaluate_dfthc_vectors (cross-checked)."""
    from scipy.optimize import linear_sum_assignment
    R_, B_, C_ = w.shape
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    ob = u_all[:N]
    u = u_all[N:].reshape(R_, B_, N)
    X = np.einsum("rbp,rbq,rbc->rcpq", u, u, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1p = ref["h"] - np.einsum("rc,rcpq->pq", Wid, X)
    lam, vecs = np.linalg.eigh(h1p)
    ov = np.abs(ob @ vecs)
    qi, ii = linear_sum_assignment(-ov)
    ml = np.empty_like(lam)
    ml[qi] = lam[ii]
    h1q = np.einsum("j,jp,jq->pq", ml, ob, ob)
    e1 = float(np.linalg.norm(h1q - h1p))
    Xp = (X.reshape(R_ * C_, N, N)[:, I_IDX, J_IDX] * SCALE).T
    Fm = Xp @ Xp.T - ref["G"]
    e2 = float(np.linalg.norm(Fm))
    lam1 = float(np.abs(lam).sum())
    wB = Wid + w.sum(axis=1)
    l1 = np.abs(w).sum(axis=1)
    lam2 = float(0.25 * np.sum((l1 + np.abs(wB)) ** 2))
    Lam = lam1 + lam2
    neg = float(np.abs(lam).sum() - lam.sum())
    Egap = float(ref["const"] + neg + 0.5 * np.sum(Wid ** 2))
    leff = float(math.sqrt(Egap * (2 * Lam - Egap))) if 0 < Egap < 2 * Lam else float("nan")
    out = dict(error_1=e1, error_2=e2, Lambda=Lam, Lambda_1=lam1, Lambda_2=lam2, E_gap=Egap,
               lambda_eff=leff, pos_sum=float(lam[lam > 0].sum()))
    if detail:
        out.update(lam=lam, vecs=vecs, X=X, h1p=h1p, assign=ii, qi=qi)
    return out
