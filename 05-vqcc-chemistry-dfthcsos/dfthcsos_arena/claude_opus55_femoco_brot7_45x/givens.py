# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Givens-tree angle encoding / decoding (official convention) with gradients.

Decode (official ``reconstruct_u_vectors``):
    v = e_0;  for t, (p, c) in edges:  (v_p, v_c) <- (cos t v_p - sin t v_c, sin t v_p + cos t v_c)
with ``theta = pi * word / 2**(brot-1)``.
"""
from __future__ import annotations

import numpy as np


def encode(U: np.ndarray, edges: np.ndarray, tol: float = 1e-14):
    """Unit rows U (M, N) -> theta (M, N-1) in [0, 2pi) and don't-care mask.

    dc[m, t] is True when the parent amplitude entering edge t is exactly 0
    (the word is then irrelevant for the decoded vector)."""
    v = np.array(U, dtype=np.float64, copy=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    M, N = v.shape
    th = np.zeros((M, N - 1))
    dc = np.zeros((M, N - 1), dtype=bool)
    for t in range(N - 2, -1, -1):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        r = np.hypot(vp, vc)
        z = r <= tol
        dc[:, t] = z
        th[:, t] = np.where(z, 0.0, np.mod(np.arctan2(vc, vp), 2 * np.pi))
        v[:, p] = r
        v[:, c] = 0.0
    return th, dc


def decode(theta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    M, E = theta.shape
    v = np.zeros((M, E + 1))
    v[:, 0] = 1.0
    cs, sn = np.cos(theta), np.sin(theta)
    for t in range(E):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        v[:, p] = cs[:, t] * vp - sn[:, t] * vc
        v[:, c] = sn[:, t] * vp + cs[:, t] * vc
    return v


def decode_with_grad(theta: np.ndarray, edges: np.ndarray):
    """Return v (M, N) and a function mapping dL/dv -> dL/dtheta."""
    M, E = theta.shape
    v = np.zeros((M, E + 1))
    v[:, 0] = 1.0
    cs, sn = np.cos(theta), np.sin(theta)
    saved = np.zeros((E, 2, M))
    for t in range(E):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        saved[t, 0], saved[t, 1] = vp, vc
        v[:, p] = cs[:, t] * vp - sn[:, t] * vc
        v[:, c] = sn[:, t] * vp + cs[:, t] * vc
    vout = v.copy()

    def backward(gv: np.ndarray) -> np.ndarray:
        g = np.array(gv, dtype=np.float64, copy=True)
        gth = np.zeros((M, E))
        for t in range(E - 1, -1, -1):
            p, c = int(edges[t, 0]), int(edges[t, 1])
            vp, vc = saved[t, 0], saved[t, 1]
            gp, gc = g[:, p].copy(), g[:, c].copy()
            # outputs: op = c vp - s vc ; oc = s vp + c vc
            gth[:, t] = gp * (-sn[:, t] * vp - cs[:, t] * vc) + gc * (cs[:, t] * vp - sn[:, t] * vc)
            g[:, p] = cs[:, t] * gp + sn[:, t] * gc
            g[:, c] = -sn[:, t] * gp + cs[:, t] * gc
        return gth

    return vout, backward


def quantize(theta: np.ndarray, brot: int) -> np.ndarray:
    """Nearest brot-bit words for angles theta."""
    scale = 1 << (brot - 1)
    return np.mod(np.rint(theta / np.pi * scale).astype(np.int64), 1 << brot)


def words_to_theta(words: np.ndarray, brot: int) -> np.ndarray:
    return np.pi * np.asarray(words, dtype=np.float64) / (1 << (brot - 1))
