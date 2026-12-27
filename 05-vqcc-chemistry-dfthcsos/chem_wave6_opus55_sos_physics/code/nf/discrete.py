# SPDX-License-Identifier: Apache-2.0
"""Exact discrete Givens word moves (7-bit QAT polishing) on the GPU.

For one vector a with copy weights w_a (C,) in group r, replacing its packed
projector p_a by p_a + d changes the copy matrix by d w_a^T and the residual by

    E = d z^T + z d^T + s d d^T,      z = V_r w_a,  s = ||w_a||^2,

so the exact change of ||F||^2 is

    dL = 4 d.Fz + 2 s d.Fd + 2|d|^2|z|^2 + 2 (d.z)^2 + 4 s (d.z)|d|^2 + s^2 |d|^4 .

All single-word moves word_t -> word_t + delta (mod 2^brot) of all vectors are
scored exactly (with the weights fixed) by batched GPU products F @ D.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .core import Kernels


def _decode_batch(K: Kernels, theta, edges):
    return K.decode(theta, edges)


class DiscretePolisher:
    def __init__(self, K: Kernels, words, w, edges, brot=7):
        self.K = K
        self.brot = brot
        self.nlev = 1 << brot
        self.step = math.pi / (1 << (brot - 1))
        self.edges = tuple(map(tuple, np.asarray(edges).tolist()))
        dev = K.device
        self.words = torch.tensor(np.asarray(words), device=dev, dtype=torch.int64)   # R,B,T
        self.w = torch.tensor(w, device=dev, dtype=torch.float32)
        self.R, self.B, self.T = self.words.shape
        self.C = self.w.shape[2]
        self.refresh()

    def theta(self, words=None):
        words = self.words if words is None else words
        return words.to(torch.float32) * self.step

    def refresh(self):
        K = self.K
        self.u = K.decode(self.theta(), self.edges)              # R,B,N
        self.Pk = K.pack(self.u)                                  # R,B,P
        V = torch.einsum("rbp,rbc->prc", self.Pk, self.w)         # P,R,C
        self.V3 = V
        self.V = V.reshape(V.shape[0], -1)
        self.F = self.V @ self.V.T - K.G
        self.loss = float((self.F * self.F).sum())
        # z_a = V_r w_a  (P per vector)
        self.Z = torch.einsum("prc,rbc->rbp", V, self.w)          # R,B,P
        self.s = (self.w * self.w).sum(-1)                        # R,B

    def error2(self):
        return math.sqrt(self.loss)

    @torch.no_grad()
    def score_moves(self, deltas=(-1, 1), chunk=96, vec_mask=None):
        """Best single-word move per vector: returns (dL (R,B), t (R,B), delta (R,B))."""
        R, B, T = self.R, self.B, self.T
        dev = self.K.device
        nd = len(deltas)
        best_dL = torch.full((R * B,), float("inf"), device=dev)
        best_t = torch.zeros(R * B, dtype=torch.int64, device=dev)
        best_d = torch.zeros(R * B, dtype=torch.int64, device=dev)
        words = self.words.reshape(R * B, T)
        Pk = self.Pk.reshape(R * B, -1)
        Z = self.Z.reshape(R * B, -1)
        s = self.s.reshape(R * B)
        FZ = (self.F @ Z.T).T                                      # (RB, P)
        dlt = torch.tensor(deltas, device=dev, dtype=torch.int64)
        idx_all = torch.arange(R * B, device=dev)
        if vec_mask is not None:
            idx_all = idx_all[vec_mask.reshape(-1)]
        eyeT = torch.eye(T, dtype=torch.int64, device=dev)
        for c0 in range(0, len(idx_all), chunk):
            ids = idx_all[c0:c0 + chunk]
            m = len(ids)
            # candidates: (m, T, nd, T) words
            base = words[ids][:, None, None, :]                    # m,1,1,T
            cand = (base + eyeT[None, :, None, :] * dlt[None, None, :, None]) % self.nlev
            cand = cand.reshape(m * T * nd, T)
            u2 = self.K.decode(cand.to(torch.float32) * self.step, self.edges)
            p2 = self.K.pack(u2)                                   # (m*T*nd, P)
            p0 = Pk[ids].repeat_interleave(T * nd, dim=0)
            D = p2 - p0
            FD = D @ self.F                                        # F symmetric
            zr = Z[ids].repeat_interleave(T * nd, dim=0)
            fzr = FZ[ids].repeat_interleave(T * nd, dim=0)
            sr = s[ids].repeat_interleave(T * nd)
            dFz = (D * fzr).sum(-1)
            dFd = (D * FD).sum(-1)
            dd = (D * D).sum(-1)
            dz = (D * zr).sum(-1)
            zz = (zr * zr).sum(-1)
            dL = 4 * dFz + 2 * sr * dFd + 2 * dd * zz + 2 * dz * dz + 4 * sr * dz * dd + sr * sr * dd * dd
            dL = dL.reshape(m, T * nd)
            v, j = torch.min(dL, dim=1)
            best_dL[ids] = v
            best_t[ids] = j // nd
            best_d[ids] = dlt[j % nd]
        return best_dL.reshape(R, B), best_t.reshape(R, B), best_d.reshape(R, B)

    @torch.no_grad()
    def apply_moves(self, sel, t, d):
        """sel (R,B) bool: apply word_t += d for the selected vectors."""
        W = self.words.clone()
        r, b = torch.nonzero(sel, as_tuple=True)
        W[r, b, t[r, b]] = (W[r, b, t[r, b]] + d[r, b]) % self.nlev
        self.words = W
        self.refresh()

    def sweep(self, frac=0.25, deltas=(-1, 1), min_gain=0.0, verbose=False):
        """One batched descent sweep; returns realized loss change."""
        dL, t, d = self.score_moves(deltas)
        cand = dL < -min_gain
        n_imp = int(cand.sum())
        if n_imp == 0:
            return 0.0, 0
        flat = dL.reshape(-1)
        order = torch.argsort(flat)
        k = max(1, int(frac * n_imp))
        loss0 = self.loss
        words0 = self.words.clone()
        while True:
            sel = torch.zeros_like(flat, dtype=torch.bool)
            sel[order[:k]] = True
            sel = sel.reshape(dL.shape) & cand
            pred = float(flat[order[:k]].sum())
            self.apply_moves(sel, t, d)
            real = self.loss - loss0
            if real < 0.5 * pred or k == 1:
                if real >= 0:            # no gain: undo
                    self.words = words0
                    self.refresh()
                    return 0.0, 0
                if verbose:
                    print(f"    sweep: improving={n_imp} applied={k} pred={pred:.3e} real={real:.3e} "
                          f"error_2={self.error2():.6f}", flush=True)
                return real, k
            self.words = words0
            self.refresh()
            k = max(1, k // 2)

    def numpy(self):
        return self.words.cpu().numpy(), self.w.double().cpu().numpy()
