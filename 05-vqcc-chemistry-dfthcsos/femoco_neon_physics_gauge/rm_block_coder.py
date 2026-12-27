# SPDX-License-Identifier: Apache-2.0
"""Physics-Gauge Cross-Row Alignment + Weighted-Error RM(1,4)/RM(0,4) Block Coder + Discrete Polish.

Strictly preserves:
  - Signed gauge: bit[brot-1] == bit[brot-2] on every entry
  - Exact legal address-permutation gauge group S_76 x S_R x (S_B)^R
  - Exact RM(1,4) / RM(0,4) low-subspace linearity under delta[k] = batch[k] XOR batch[k-1]
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
from scipy.linalg import blas
from scipy.optimize import linear_sum_assignment
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as gpo  # noqa: E402
import full_xor_compiler as fxc  # noqa: E402

N = 76
P = N * (N + 1) // 2


# ---------------------------------------------------------------------------
# Precomputed Reed-Muller Codebooks on L = 16 low addresses (lowbits = 4)
# ---------------------------------------------------------------------------


def _build_rm_codebooks(lowbits: int = 4) -> dict[str, np.ndarray]:
    """Return binary codebooks of shape (num_codewords, 2^lowbits) in uint8."""
    L = 1 << lowbits
    xs = np.arange(L, dtype=np.int64)
    # RM(0, 4): 2 constant codewords (rank 0 -> 0 CCX!)
    rm0 = np.array([[0] * L, [1] * L], dtype=np.uint8)
    # RM_lin2: affine in x0, x1 only -> 8 codewords (rank <= 2 -> 1 CCX!)
    lin2 = []
    for c0 in (0, 1):
        for s0 in (0, 1):
            for s1 in (0, 1):
                cw = c0 ^ (s0 * (xs & 1)) ^ (s1 * ((xs >> 1) & 1))
                lin2.append(cw.astype(np.uint8))
    rm_lin2 = np.array(lin2, dtype=np.uint8)
    # RM(1, 4): all 32 affine codewords in x0, x1, x2, x3 (rank <= 4 -> 2 CCX!)
    lin4 = []
    for mask in range(1 << (lowbits + 1)):
        cw = np.full(L, mask & 1, dtype=np.int64)
        for b in range(lowbits):
            if (mask >> (b + 1)) & 1:
                cw ^= (xs >> b) & 1
        lin4.append(cw.astype(np.uint8))
    rm1 = np.array(lin4, dtype=np.uint8)
    # Zero codeword only (0 CCX!)
    zero = np.zeros((1, L), dtype=np.uint8)
    return {"zero": zero, "rm0": rm0, "rm_lin2": rm_lin2, "rm1": rm1}


CODEBOOKS = _build_rm_codebooks(4)


# ---------------------------------------------------------------------------
# Legal Permutation Gauge Alignment (S_76 x S_R x (S_B)^R)
# ---------------------------------------------------------------------------


def align_rows_within_groups(
    words_1b: np.ndarray,
    words_2b: np.ndarray,
    w: np.ndarray,
    W: np.ndarray,
    brot: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Permute one-body rows (0..75) and within-group two-body rows (0..B-1) to cluster
    similar angle vectors into the same 16-row high blocks (100% exact gauge invariance!).

    Uses greedy nearest-neighbor Hamming/L1 chain in upper-bit angle space so consecutive
    16-row blocks share coarse angle bits, slashing BOTH RM projection error and upper-bit rank.
    """
    R, B, C = w.shape
    half = 1 << (brot - 1)
    mod = 1 << brot

    def to_signed(arr: np.ndarray) -> np.ndarray:
        return np.where(arr >= half, arr - mod, arr).astype(np.float64)

    def greedy_chain_order(mat: np.ndarray) -> np.ndarray:
        m = len(mat)
        if m <= 2:
            return np.arange(m, dtype=np.int64)
        # Weight upper bits more heavily for cross-row alignment
        # Pairwise squared L2 distance in signed angle space
        sq = np.sum(mat * mat, axis=1)
        D = sq[:, None] + sq[None, :] - 2.0 * (mat @ mat.T)
        np.fill_diagonal(D, np.inf)
        # Start from row with highest norm (most localized/distinct)
        cur = int(np.argmax(sq))
        order = [cur]
        used = np.zeros(m, dtype=bool)
        used[cur] = True
        for _ in range(m - 1):
            dists = D[cur].copy()
            dists[used] = np.inf
            nxt = int(np.argmin(dists))
            order.append(nxt)
            used[nxt] = True
            cur = nxt
        return np.array(order, dtype=np.int64)

    # 1) Permute 76 one-body rows (exact gauge invariance via linear_sum_assignment)
    p1 = greedy_chain_order(to_signed(words_1b))
    words_1b_out = words_1b[p1].copy()

    # 2) Permute B rows inside each group r (updating words_2b[r] and w[r] together!)
    words_2b_3d = words_2b.reshape(R, B, N - 1).copy()
    w_out = w.copy()
    W_out = W.copy()
    for r in range(R):
        # Weight by vector importance ||w[r, b]||_2 so heavy vectors cluster tightly
        feat = to_signed(words_2b_3d[r])
        pr = greedy_chain_order(feat)
        words_2b_3d[r] = words_2b_3d[r, pr]
        w_out[r] = w_out[r, pr]

    # 3) Order groups r by centroid similarity
    centroids = np.array([to_signed(words_2b_3d[r]).mean(axis=0) for r in range(R)])
    pg = greedy_chain_order(centroids)
    words_2b_3d = words_2b_3d[pg]
    w_out = w_out[pg]
    W_out = W_out[pg]

    return words_1b_out, words_2b_3d.reshape(R * B, N - 1), w_out, W_out


# ---------------------------------------------------------------------------
# Fast Exact Error-Sensitivity Pricing & Weighted-Error RM Projection
# ---------------------------------------------------------------------------


class FastWordPricer:
    """Exact rank-2 update engine for two-body error_2^2 and one-body error_1^2 on (A, 75) tables."""

    def __init__(
        self,
        ref: dict[str, np.ndarray],
        words_all: np.ndarray,
        w: np.ndarray,
        W: np.ndarray,
        edges: np.ndarray,
        brot: int = 7,
    ):
        self.ref = ref
        self.edges = np.asarray(edges, dtype=np.int64)
        self.brot = int(brot)
        self.half = float(1 << (brot - 1))
        self.mod = 1 << brot
        self.q_max = 1 << (brot - 2)
        self.rows = ref["rows"]
        self.cols = ref["cols"]
        self.sc = ref["scale_pair"]
        self.G_target = ref["G_target"]
        self.h1_base = ref["h1_base"]

        self.words = np.asarray(words_all, dtype=np.int64).copy()
        self.w = np.asarray(w, dtype=np.float64).copy()
        self.W = np.asarray(W, dtype=np.float64).copy()
        self.R, self.B, self.C = self.w.shape
        self.A = N + self.R * self.B
        assert self.words.shape == (self.A, N - 1)
        self.rebuild()

    def decode_rows(self, word_rows: np.ndarray) -> np.ndarray:
        u = gpo.decode_np(word_rows * (math.pi / self.half), self.edges)
        return u / np.linalg.norm(u, axis=-1, keepdims=True)

    def pack_u(self, u: np.ndarray) -> np.ndarray:
        return u[..., self.rows] * u[..., self.cols] * self.sc

    def rebuild(self) -> None:
        self.u_all = self.decode_rows(self.words)
        self.u_1b = self.u_all[:N]
        self.u_2b = self.u_all[N:].reshape(self.R, self.B, N)
        self.Phi = self.pack_u(self.u_2b)  # (R, B, P)
        self.X = np.einsum("rbc,rbp->rcp", self.w, self.Phi).reshape(self.R * self.C, P)
        self.D = np.asfortranarray(self.X.T @ self.X - self.G_target)  # (P, P)
        self.F2 = float(np.sum(self.D * self.D))

        # One-body target h1_prime
        hx = self.W.ravel() @ self.X
        h1_sub = np.zeros((N, N), dtype=np.float64)
        h1_sub[self.rows, self.cols] = hx / self.sc
        h1_sub[self.cols, self.rows] = hx / self.sc
        self.H1p = self.h1_base - h1_sub
        self.ev1, self.V1 = np.linalg.eigh(self.H1p)
        ov = np.abs(self.u_1b @ self.V1)
        qi, ii = linear_sum_assignment(-ov)
        self.matched_ev = np.empty(N, dtype=np.float64)
        self.matched_ev[qi] = self.ev1[ii]
        self.R1 = np.einsum("j,jp,jq->pq", self.matched_ev, self.u_1b, self.u_1b) - self.H1p
        self.F1 = float(np.sum(self.R1 * self.R1))

    @property
    def error_2(self) -> float:
        return math.sqrt(max(0.0, self.F2))

    @property
    def error_1(self) -> float:
        return math.sqrt(max(0.0, self.F1))

    def bit_flip_costs(self, col: int, bit_pos: int, e1_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact independent d(error_2^2) + e1_weight*d(error_1^2) of flipping bit `bit_pos`
        of `words[:, col]` (preserving signed gauge!) for EVERY row a = 0..A-1.

        For bit_pos < brot - 2, flipping `words[:, col] ^= (1 << bit_pos)` ALWAYS preserves
        bit[brot-1] == bit[brot-2]!
        Returns (cost_array (A,), flipped_words (A,)).
        """
        assert 0 <= bit_pos < self.brot - 2
        flip_mask = 1 << bit_pos
        cand_col = self.words[:, col] ^ flip_mask
        w_cand = self.words.copy()
        w_cand[:, col] = cand_col
        u_cand = self.decode_rows(w_cand)
        costs = np.zeros(self.A, dtype=np.float64)

        # 1) One-body rows 0..75: exact d(error_1^2)
        u1_c = u_cand[:N]
        dot1 = np.einsum("jp,jp->j", self.u_1b, u1_c)
        ip_old = np.einsum("jp,pq,jq->j", self.u_1b, self.R1, self.u_1b)
        ip_new = np.einsum("jp,pq,jq->j", u1_c, self.R1, u1_c)
        dF1 = 2.0 * self.matched_ev * (ip_new - ip_old) + (self.matched_ev ** 2) * (2.0 - 2.0 * dot1 * dot1)
        costs[:N] = e1_weight * np.maximum(0.0, dF1)

        # 2) Two-body rows N..A-1: exact single-row d(error_2^2)
        Phi_c = self.pack_u(u_cand[N:]).reshape(self.R, self.B, P)
        delta = (Phi_c - self.Phi).reshape(self.R * self.B, P)  # (RB, P)
        # Precompute y[r, b] = w[r, b] @ X[r] and s[r, b] = ||w[r, b]||^2
        Xr = self.X.reshape(self.R, self.C, P)
        Y = np.einsum("rbc,rcp->rbp", self.w, Xr).reshape(self.R * self.B, P)
        S2 = np.sum(self.w * self.w, axis=2).ravel()  # (RB,)
        # G = delta @ D -> (RB, P)
        G = delta @ self.D
        dd = np.einsum("kp,kp->k", delta, delta)
        yy = np.einsum("kp,kp->k", Y, Y)
        yd = np.einsum("kp,kp->k", Y, delta)
        dF2 = (
            4.0 * np.einsum("kp,kp->k", G, Y)
            + 2.0 * S2 * np.einsum("kp,kp->k", G, delta)
            + 2.0 * yy * dd
            + 2.0 * yd * yd
            + (S2 * S2) * (dd * dd)
            + 4.0 * S2 * yd * dd
        )
        costs[N:] = dF2
        return costs, cand_col

    def project_column_to_codebook(
        self,
        col: int,
        bit_pos: int,
        codebook_name: str,
        e1_weight: float = 2.0,
        only_2body: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Project column `col`'s `bit_pos` plane onto RM codebook (`zero`, `rm0`, `rm_lin2`, `rm1`)
        on every 16-row high block minimizing exact weighted error cost!
        """
        cb = CODEBOOKS[codebook_name]  # (K_cb, 16)
        costs, _ = self.bit_flip_costs(col, bit_pos, e1_weight=e1_weight)
        cur_bits = ((self.words[:, col] >> bit_pos) & 1).astype(np.uint8)
        L = 16
        H = math.ceil(self.A / L)
        new_bits = cur_bits.copy()
        pred_delta_F = 0.0

        for h in range(H):
            lo0 = h * L
            hi0 = min(self.A, lo0 + L)
            n_real = hi0 - lo0
            b_blk = cur_bits[lo0:hi0]  # (n_real,)
            c_blk = costs[lo0:hi0]  # (n_real,)
            if only_2body and hi0 <= N:
                continue
            # Evaluate every codeword on the n_real rows
            flips = (cb[:, :n_real] != b_blk[None, :]).astype(np.float64)  # (K_cb, n_real)
            cb_costs = flips @ c_blk  # (K_cb,)
            best_k = int(np.argmin(cb_costs))
            new_bits[lo0:hi0] = cb[best_k, :n_real]
            pred_delta_F += float(cb_costs[best_k])

        # Apply bit update
        mask = 1 << bit_pos
        new_col = (self.words[:, col] & ~mask) | (new_bits.astype(np.int64) << bit_pos)
        return new_col, pred_delta_F

    def polish_2body_preserve_bits(
        self,
        step_size: np.ndarray,
        sweeps: int = 2,
        rep: int = 2,
        seed: int = 0,
    ) -> int:
        """Exact d6-style greedy single-word polish on two-body rows using step `step_size[col]`!

        If `step_size[col] = 2`, moves `word -> word +- 2` strictly preserve `bit 0` (so ANY
        RM(1,4)/RM(0,4)/zero code on `bit 0` is 100% PRESERVED!).
        If `step_size[col] = 4`, moves `word -> word +- 4` strictly preserve `bit 0` AND `bit 1`!
        """
        rng = np.random.default_rng(seed)
        Xr_view = self.X.reshape(self.R, self.C, P)
        total_acc = 0
        j_idx = np.arange(N - 1)
        steps = np.asarray(step_size, dtype=np.int64)

        for _sw in range(sweeps):
            for row in rng.permutation(self.R * self.B):
                r, b = divmod(int(row), self.B)
                Xr = Xr_view[r]  # (C, P)
                wv = self.w[r, b]  # (C,)
                s = float(wv @ wv)
                if s < 1e-14:
                    continue
                for _ in range(rep):
                    y = wv @ Xr  # (P,)
                    cur = self.words[N + row]
                    s_cur = np.where(cur >= self.half, cur - self.mod, cur)
                    # Build candidate rows (+step and -step) preserving signed gauge [-q_max, q_max-1]
                    s_plus = s_cur + steps
                    s_minus = s_cur - steps
                    ok_p = (s_plus >= -self.q_max) & (s_plus < self.q_max)
                    ok_m = (s_minus >= -self.q_max) & (s_minus < self.q_max)
                    cand = np.repeat(cur[None, :], 2 * (N - 1), axis=0)
                    cand[j_idx, j_idx] = np.where(ok_p, s_plus % self.mod, cur)
                    cand[N - 1 + j_idx, j_idx] = np.where(ok_m, s_minus % self.mod, cur)
                    delta = self.pack_u(self.decode_rows(cand)) - self.Phi[r, b]
                    G = delta @ self.D
                    dd = np.einsum("kp,kp->k", delta, delta)
                    yd = delta @ y
                    dF = (
                        4.0 * (G @ y)
                        + 2.0 * s * np.einsum("kp,kp->k", G, delta)
                        + 2.0 * float(y @ y) * dd
                        + 2.0 * yd * yd
                        + (s * s) * (dd * dd)
                        + 4.0 * s * yd * dd
                    )
                    # Mask out unchanged moves
                    unch = np.concatenate([~ok_p, ~ok_m])
                    dF[unch] = 0.0
                    k_best = int(np.argmin(dF))
                    if dF[k_best] >= -1e-11 * self.F2:
                        break
                    d_vec = np.ascontiguousarray(delta[k_best])
                    self.words[N + row] = cand[k_best]
                    self.Phi[r, b] += d_vec
                    Xr += np.outer(wv, d_vec)
                    self.D = blas.dger(1.0, y, d_vec, a=self.D, overwrite_a=1)
                    self.D = blas.dger(1.0, d_vec, y, a=self.D, overwrite_a=1)
                    self.D = blas.dger(s, d_vec, d_vec, a=self.D, overwrite_a=1)
                    self.F2 += float(dF[k_best])
                    total_acc += 1
        return total_acc
