# SPDX-License-Identifier: Apache-2.0
"""GPU core: packed two-body residual, Givens-tree charts and 7-bit grids.

Notation
--------
* ``u``  (R, B, N) unit two-body vectors, ``w`` (R, B, C) copy weights.
* packed projector ``p(u) = vec_lower(u u^T) * scale`` (isometry on Sym(N)).
* copy matrix ``V`` (P, R*C) with columns ``x_rc = sum_b w_rbc p(u_rb)``.
* ``error_2 = || V V^T - G ||_F`` exactly as the official verifier (G holds the
  float32-rounded integrals and the fixed S shift; see ``reference.py``).

Givens words: ``theta = pi * word / 2**(brot-1)``, word in [0, 2**brot).
Decoding follows the official ``reconstruct_u_vectors`` (parent-before-child tree
rooted at orbital 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .reference import I_IDX, J_IDX, N, P, SCALE, load

# ---------------------------------------------------------------------------
# Trees and Givens charts (numpy, float64)
# ---------------------------------------------------------------------------


def binomial_tree(perm=None) -> np.ndarray:
    """Log-depth (binomial) tree of the starter kit, optionally relabelled."""
    perm = np.arange(N) if perm is None else np.asarray(perm)
    assert perm[0] == 0
    return np.array([(perm[a], perm[a + s]) for s in (1, 2, 4, 8, 16, 32, 64)
                     for a in range(min(s, N - s))], dtype=np.int64)


def decode_np(theta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    u = np.zeros(theta.shape[:-1] + (N,))
    u[..., 0] = 1.0
    c, s = np.cos(theta), np.sin(theta)
    for k, (p, q) in enumerate(edges):
        up = u[..., p].copy()
        u[..., q] = up * s[..., k]
        u[..., p] = up * c[..., k]
    return u


def encode_np(u: np.ndarray, edges: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    """Angles (radians, in [0, 2 pi)) whose decode is +-u exactly.

    ``signs`` (..., N-1) in {+1,-1} picks the sign of every intermediate radius
    (the exact sign gauge); default all +1 (canonical).
    """
    u = np.array(u, dtype=np.float64, copy=True)
    t = np.empty(u.shape[:-1] + (N - 1,))
    for k in range(N - 2, -1, -1):
        p, q = edges[k]
        x, y = u[..., p], u[..., q]
        r = np.hypot(x, y)
        if signs is not None:
            r = r * signs[..., k]
        # (r cos t, r sin t) = (x, y)
        t[..., k] = np.arctan2(y * np.sign(r + (r == 0)), x * np.sign(r + (r == 0)))
        u[..., p] = r
        u[..., q] = 0.0
    return np.mod(t, 2 * np.pi)


def words_from_theta(theta: np.ndarray, brot: int) -> np.ndarray:
    step = np.pi / (1 << (brot - 1))
    return np.mod(np.rint(theta / step).astype(np.int64), 1 << brot)


def theta_from_words(words: np.ndarray, brot: int) -> np.ndarray:
    return np.pi * np.asarray(words, dtype=np.float64) / (1 << (brot - 1))


# ---------------------------------------------------------------------------
# Torch kernels
# ---------------------------------------------------------------------------


class Kernels:
    def __init__(self, device="cuda", dtype=torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        ref = load()
        self.ref = ref
        self.G = torch.tensor(ref["G"], device=self.device, dtype=dtype)
        self.G64 = None
        self.h = torch.tensor(ref["h"], device=self.device, dtype=torch.float64)
        self.const = float(ref["const"])
        self.ii = torch.tensor(I_IDX, device=self.device)
        self.jj = torch.tensor(J_IDX, device=self.device)
        self.sc = torch.tensor(SCALE, device=self.device, dtype=dtype)
        self.sc64 = torch.tensor(SCALE, device=self.device, dtype=torch.float64)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # packing -------------------------------------------------------------
    def pack(self, u):
        sc = self.sc if u.dtype == self.dtype else self.sc64
        return u[..., self.ii] * u[..., self.jj] * sc

    def copies(self, u, w):
        """V (P, R*C) for unit u (R,B,N) and w (R,B,C)."""
        Pk = self.pack(u)                       # R,B,P
        V = torch.einsum("rbp,rbc->prc", Pk, w)  # P,R,C
        return V.reshape(V.shape[0], -1)

    def residual(self, u, w):
        V = self.copies(u, w)
        G = self.G if V.dtype == self.dtype else self.g64()
        return V @ V.T - G

    def g64(self):
        if self.G64 is None:
            self.G64 = torch.tensor(self.ref["G"], device=self.device, dtype=torch.float64)
        return self.G64

    def error2(self, u, w, exact=False):
        if exact:
            u = u.double()
            w = w.double()
        F = self.residual(u, w)
        return torch.linalg.norm(F)

    # Givens decode (differentiable) -------------------------------------
    @staticmethod
    def decode(theta, edges):
        """theta (..., N-1) -> unit vectors (..., N); edges: (N-1, 2) array/list."""
        return _Decode.apply(theta, tuple(map(tuple, np.asarray(edges).tolist())))


def edge_batches(edges):
    """Split the ordered edge list into runs of vertex-disjoint consecutive edges.

    Processing a run at once equals processing it sequentially, because no two
    of its edges touch the same orbital.
    """
    out, cur, used = [], [], set()
    for k, (p, q) in enumerate(edges):
        if p in used or q in used:
            out.append(cur)
            cur, used = [], set()
        cur.append(k)
        used.update((p, q))
    out.append(cur)
    return out


_BATCH_CACHE = {}


def _batches(edges, device):
    key = (edges, str(device))
    if key not in _BATCH_CACHE:
        bl = []
        for ks in edge_batches(edges):
            ks_t = torch.tensor(ks, device=device)
            ps = torch.tensor([edges[k][0] for k in ks], device=device)
            qs = torch.tensor([edges[k][1] for k in ks], device=device)
            bl.append((ks_t, ps, qs))
        _BATCH_CACHE[key] = bl
    return _BATCH_CACHE[key]


class _Decode(torch.autograd.Function):
    """Givens-tree decode with a hand-written reverse sweep (fast backward)."""

    @staticmethod
    def forward(ctx, theta, edges):
        shp = theta.shape[:-1]
        t2 = theta.reshape(-1, theta.shape[-1])
        c, s = torch.cos(t2), torch.sin(t2)
        v = torch.zeros(t2.shape[0], N, device=theta.device, dtype=theta.dtype)
        v[:, 0] = 1.0
        amp = torch.empty_like(t2)
        bl = _batches(edges, theta.device)
        for ks, ps, qs in bl:
            a = v[:, ps]
            amp[:, ks] = a
            v[:, qs] = a * s[:, ks]
            v[:, ps] = a * c[:, ks]
        ctx.save_for_backward(c, s, amp)
        ctx.bl = bl
        ctx.shp = shp
        return v.reshape(*shp, N)

    @staticmethod
    def backward(ctx, gv):
        c, s, amp = ctx.saved_tensors
        g = gv.reshape(-1, N).clone()
        gt = torch.empty_like(c)
        for ks, ps, qs in reversed(ctx.bl):
            gp, gq = g[:, ps], g[:, qs]
            a = amp[:, ks]
            ck, sk = c[:, ks], s[:, ks]
            gt[:, ks] = a * (gq * ck - gp * sk)
            g[:, ps] = gp * ck + gq * sk
            g[:, qs] = 0.0
        return gt.reshape(*ctx.shp, -1), None


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------


@dataclass
class TwoBody:
    """A two-body factor in angle form: theta (R,B,N-1) radians and w (R,B,C)."""
    theta: np.ndarray
    w: np.ndarray
    edges: np.ndarray

    @property
    def shape(self):
        return self.w.shape

    def u(self):
        return decode_np(self.theta, self.edges)

    def save(self, path, **extra):
        np.savez(path, theta=self.theta, w=self.w, edges=self.edges, **extra)

    @staticmethod
    def load(path):
        with np.load(path) as f:
            return TwoBody(theta=f["theta"], w=f["w"], edges=f["edges"])


def error2_np(u: np.ndarray, w: np.ndarray, G: np.ndarray) -> float:
    """Float64 numpy reference of error_2 (u normalized per row)."""
    from .reference import pack
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    Pk = pack(u)
    V = np.einsum("rbp,rbc->prc", Pk, w).reshape(Pk.shape[-1], -1)
    return float(np.linalg.norm(V @ V.T - G))
