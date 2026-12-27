"""RTX 5050 Coded-QAT Engine for (9, 127, 45) FeMoCo Full-XOR World-Record Smasher.

Produces exact pure-signed-gauge (bit6 == bit5, 0 off-signed) 7-bit angle_words
satisfying a prescribed nested GF(2) delta-chain parity schedule [m0, m1, m2]
across all 15 loaders, with joint RTX 5050 CUDA-graph QAT + exact legal discrete
rank-2 refinement + exact Jacobi gauge + exact coded one-body solver.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
REF_PATH = ASTRA / "reference.npz"

sys.path.insert(0, str(ASTRA))
import chem  # noqa: E402
from train import Objective, amplitude, chart, arr, it, cpu, D  # noqa: E402
from rotate import jacobi  # noqa: E402

# Fixed full-rank nested parity basis on 5 words per batch:
# Row p is a 5-bit vector v_p in F_2^5.
PARITY_BASIS = np.array([
    [1, 1, 1, 1, 1],  # p=0: weight 5 (any 1 of 5 words fixes parity!)
    [1, 0, 1, 1, 0],  # p=1: with p=0, splits nicely
    [0, 1, 1, 0, 1],  # p=2
    [1, 1, 0, 0, 0],  # p=3
    [0, 0, 0, 0, 1],  # p=4
], dtype=np.uint8)

# Precompute all 32 5-bit vectors Y in {0,1}^5 and their syndromes under PARITY_BASIS
Y32 = np.array([[(y >> j) & 1 for j in range(5)] for y in range(32)], dtype=np.uint8)  # (32, 5)
SYN32 = (Y32 @ PARITY_BASIS.T) & 1  # (32, 5)

# Signed 7-bit legal integer values: [-32, ..., 31] -> u7 = val & 127 has bit6 == bit5!
SIGNED_VALS = np.arange(-32, 32, dtype=np.int64)  # 64 values


def signed_to_u7(w_signed: np.ndarray) -> np.ndarray:
    return w_signed & 127


def u7_to_signed(w_u7: np.ndarray) -> np.ndarray:
    w = w_u7.astype(np.int64) & 127
    return np.where(w >= 64, w - 128, w)


def fit_lh_weighted(side: np.ndarray, weight: np.ndarray, n_rows: int = 1219,
                    n_restarts: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Find L[0..15] in {0,1} and H[0..76] in {0,1} minimizing sum_a weight[a] * ((L[a%16]^H[a//16]) != side[a]).
    Note: banks 0..4 contain one-body rows 0..75 (weight=0 during two-body fit)."""
    rng = np.random.default_rng(seed)
    H_banks = (n_rows + 15) // 16  # 77
    signed_w = np.zeros(H_banks * 16, dtype=np.float64)
    # s = +1 if side==0 else -1; we want l_sign * h_sign == s
    signed_w[:n_rows] = weight * np.where(side == 0, 1.0, -1.0)
    M = signed_w.reshape(H_banks, 16)  # (77, 16)
    l = rng.choice([-1.0, 1.0], size=(16, n_restarts))
    l[:, 0] = 1.0
    for _ in range(15):
        h = np.where((M @ l) >= 0.0, 1.0, -1.0)  # (77, R)
        l = np.where((M.T @ h) >= 0.0, 1.0, -1.0)  # (16, R)
    h = np.where((M @ l) >= 0.0, 1.0, -1.0)
    scores = np.sum((M @ l) * h, axis=0)
    best = int(np.argmax(scores))
    L = (l[:, best] < 0.0).astype(np.uint8)
    H = (h[:, best] < 0.0).astype(np.uint8)
    return L, H


def nearest_legal_val(t_cont: np.ndarray, rem: np.ndarray, mod: int) -> np.ndarray:
    """Nearest integer w in [-32, 31] with (w % mod) == rem, minimizing |w - t_cont/step|."""
    # Map t_cont/step to nearest integer congruent to rem mod `mod`
    x = t_cont / chem.step
    # w = rem + mod * round((x - rem) / mod)
    q = np.rint((x - rem) / mod).astype(np.int64)
    w = rem + mod * q
    # Clamp strictly into [-32, 31] preserving w % mod == rem
    while np.any(w < -32):
        w = np.where(w < -32, w + mod, w)
    while np.any(w > 31):
        w = np.where(w > 31, w - mod, w)
    return w


def project_bit_level(
    t_all: np.ndarray,     # (1219, 75) continuous angles (rows 76..1218 meaningful)
    diag_all: np.ndarray,  # (1219, 75) quadratic weights (0 on rows 0..75 during 2-body fit)
    rem_prev: np.ndarray,  # (1219, 75) fixed low bits mod (1<<b)
    b: int,                # bit level 0, 1, or 2
    m_sched: list[int],    # length 15, monotonic non-decreasing m_sched[k] in 0..5
    seed: int = 0,
    fixed_L: dict | None = None,
    fixed_H_two: dict | None = None,
    row_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict, dict]:
    """Assign bit b for all slots k=0..14 so delta[k] has >= m_sched[k] exact separable parity relations at bit b.

    Returns (new_rem mod (1<<(b+1)), L_dict[(k,p)], H_dict[(k,p)]).
    """
    A = len(t_all)
    mod_prev = 1 << b
    mod_next = 1 << (b + 1)
    idx_l = np.arange(A) % 16
    idx_h = np.arange(A) // 16

    # For each (a, c), compute nearest legal value & quadratic cost for bit b = 0 vs bit b = 1
    w0 = nearest_legal_val(t_all, rem_prev, mod_next)
    w1 = nearest_legal_val(t_all, rem_prev + mod_prev, mod_next)
    c0 = diag_all * ((w0 * chem.step - t_all) ** 2)
    c1 = diag_all * ((w1 * chem.step - t_all) ** 2)
    best_bit = (c1 < c0).astype(np.uint8)  # (A, 75) unconstrained optimal bit b
    flip_cost = np.abs(c1 - c0)  # (A, 75) cost to flip bit b from best_bit

    # For each parity p in 0..4, find first slot k_start where m_sched[k] > p
    k_start = [15] * 5
    for p in range(5):
        for k in range(15):
            if m_sched[k] > p:
                k_start[p] = k
                break

    # Assign bits slot by slot k = 0..14 (reference bit for parity p is computed at slot k_start[p]-1)
    assigned_bit = np.zeros((A, 75), dtype=np.uint8)
    L_out = {} if fixed_L is None else dict(fixed_L)
    H_out = {} if fixed_H_two is None else dict(fixed_H_two)
    ref_par = {}  # p -> (A,) uint8 reference parity at slot k_start[p]-1

    for k in range(15):
        m = m_sched[k]
        cols = slice(5 * k, 5 * k + 5)
        if m == 0:
            assigned_bit[:, cols] = best_bit[:, cols]
        else:
            # Compute target parity syndrome for p = 0..m-1 at slot k
            # For each active parity p, we want v_p . y_k = ref_par[p] ^ L[k,p](l) ^ H[k,p](h)
            # First fit L[k,p], H[k,p] sequentially (or simultaneously via majority vote on unconstrained best_bit)
            target_par = np.zeros((A, m), dtype=np.uint8)
            for p in range(m):
                v_p = PARITY_BASIS[p]
                # Unconstrained parity of best_bit at slot k
                cur_p = (best_bit[:, cols] @ v_p) & 1
                # Desired separable function: side = cur_p ^ ref_par[p]
                side = cur_p ^ ref_par[p]
                # Weight for this row's parity flip: min flip_cost among words in support of v_p!
                supp = np.flatnonzero(v_p)
                w_row = np.min(flip_cost[:, 5 * k + supp], axis=1)
                if row_mask is not None:
                    w_row = np.where(row_mask, w_row, 0.0)
                if fixed_L is not None and (k, p) in fixed_L:
                    L_kp = fixed_L[(k, p)]
                    # Keep L fixed, fit H only on active rows (e.g. one-body banks 0..3!)
                    H_kp = fixed_H_two[(k, p)].copy()
                    for h_idx in range((A + 15) // 16):
                        rm = (idx_h == h_idx) & (w_row > 0)
                        if not np.any(rm):
                            continue
                        s_match = np.where((L_kp[idx_l[rm]] ^ side[rm]) == 0, 1.0, -1.0)
                        H_kp[h_idx] = 0 if float(np.sum(w_row[rm] * s_match)) >= 0.0 else 1
                else:
                    L_kp, H_kp = fit_lh_weighted(side, w_row, A, n_restarts=64, seed=seed + 100 * b + 10 * k + p)
                L_out[(k, p)] = L_kp
                H_out[(k, p)] = H_kp
                target_par[:, p] = ref_par[p] ^ L_kp[idx_l] ^ H_kp[idx_h]

            # Exact minimum-cost legal 5-bit vector y in {0..31} per row a!
            # Cost of y for row a: sum_j (c0[a,j] if y_j==0 else c1[a,j])
            c0_k = c0[:, cols]  # (A, 5)
            c1_k = c1[:, cols]  # (A, 5)
            # (A, 32) costs for all 32 vectors
            costs32 = (1 - Y32[None, :, :]) * c0_k[:, None, :] + Y32[None, :, :] * c1_k[:, None, :]
            costs32 = costs32.sum(axis=2)  # (A, 32)
            # Mask legal y where SYN32[:, :m] == target_par[a, :m]
            legal = np.all(SYN32[None, :, :m] == target_par[:, None, :m], axis=2)  # (A, 32)
            costs32 = np.where(legal, costs32, np.inf)
            best_y = np.argmin(costs32, axis=1)  # (A,)
            assigned_bit[:, cols] = Y32[best_y]

        # Record reference parities for any p whose k_start[p] == k + 1
        for p in range(5):
            if k_start[p] == k + 1:
                ref_par[p] = (assigned_bit[:, cols] @ PARITY_BASIS[p]) & 1

    # Only lock bit b into new_rem on slots where m_sched[k] > 0 OR slot k is a reference for slot k+1!
    new_rem = rem_prev.copy()
    for k in range(15):
        if m_sched[k] > 0 or (k < 14 and m_sched[k + 1] > 0):
            cols = slice(5 * k, 5 * k + 5)
            new_rem[:, cols] = rem_prev[:, cols] + (assigned_bit[:, cols].astype(np.int64) << b)
    return new_rem, L_out, H_out


def verify_delta_ranks(aw_u7: np.ndarray) -> list[int]:
    """Verify exact GF(2) mixed rank on complete banks (rows 0..1215) for each slot 0..14."""
    ranks = []
    for k in range(15):
        blk = aw_u7[:, 5 * k : 5 * k + 5]
        dl = blk if k == 0 else (blk ^ aw_u7[:, 5 * (k - 1) : 5 * (k - 1) + 5])
        x = dl[:1216].reshape(76, 16, 5)
        m = x ^ x[:, :1, :] ^ x[:1, :, :] ^ x[:1, :1, :]
        M = np.stack([(m[1:, 1:, j] >> b) & 1 for j in range(5) for b in range(7)], axis=2).reshape(-1, 35).astype(np.uint8)
        # GF(2) rank
        r = 0
        for c in range(35):
            nz = np.flatnonzero(M[r:, c])
            if len(nz) == 0:
                continue
            p = r + int(nz[0])
            if p != r:
                M[[r, p]] = M[[p, r]]
            others = np.flatnonzero(M[:, c])
            others = others[others != r]
            if len(others):
                M[others] ^= M[r]
            r += 1
        ranks.append(r)
    return ranks


class CodedObjective:
    """CUDA-graph preconditioned L-BFGS with per-angle mod-2^s periodic QAT barrier!"""

    def __init__(self, G_gpu, t_init, w_init, edges, free_mask, rem_2b, mod_2b, penalty, reg, ridge=2e-5):
        self.edges = edges
        u = chem.decode(t_init, edges)
        p = chem.pack(u)
        x = w_init.transpose(0, 2, 1) @ p
        a, q = np.linalg.eigh(p @ p.transpose(0, 2, 1))
        b, v = np.linalg.eigh(x @ x.transpose(0, 2, 1))
        s = (np.maximum(a[..., None] * b[:, None, :], 0.0) + ridge) ** (-0.5)
        strength = np.sum((w_init @ x) ** 2, axis=-1, keepdims=True)
        diag = 2.0 * strength * amplitude(t_init, edges) ** 2
        gain = free_mask / np.sqrt(diag + np.maximum(1e-8, strength * 0.0003))
        self.diag = diag
        self.q, self.v, self.s = arr(q), arr(v), arr(s)
        self.t, self.w, self.gain = arr(t_init), arr(w_init), arr(gain)
        self.penalty, self.reg = float(penalty), float(reg)
        # Barrier: coeff * sin( (pi / mod) * (t/step - rem) )^2 = sin( (64 / mod) * (t - rem*step) )^2
        # Scaling coeff so second derivative at legal point matches diag * penalty!
        self.freq = arr(64.0 / mod_2b.astype(np.float64))
        self.offset = arr(rem_2b.astype(np.float64) * chem.step)
        self.coeff = arr(diag * free_mask * 0.5 * ((mod_2b * chem.step / np.pi) ** 2) * penalty)
        # Soft clamp outside [-32*step, 31*step] so angles stay inside signed gauge!
        self.t_min = float(-32.0 * chem.step)
        self.t_max = float(31.0 * chem.step)
        self.clamp_w = arr(diag * free_mask * 20.0)
        self.joint = bool(free_mask.any())
        self.h = G_gpu
        self.path = it(chart(edges))
        self.I, self.J, self.Sc = it(chem.i), it(chem.j), arr(chem.scale)
        self.p = arr(p)
        self.z = torch.zeros(w_init.size + int(self.joint) * t_init.size, device=D)

    def values(self, z):
        dw = z[: self.w.numel()].reshape(self.w.shape)
        w = self.w + self.q @ (dw * self.s) @ self.v.mT
        if self.joint:
            t = self.t + z[self.w.numel() :].reshape(self.t.shape) * self.gain
        else:
            t = self.t
        return t, w

    def __call__(self, z_in):
        z = z_in.detach().requires_grad_()
        t, w = self.values(z)
        if self.joint:
            ct = torch.cat([torch.cos(t), torch.sin(t), torch.ones_like(t[..., :1])], -1)
            leaves = ct[..., self.path].unbind(-1)
            u = leaves[0]
            for other in leaves[1:]:
                u = u * other
            p = (u[..., self.I] * u[..., self.J]) * self.Sc
        else:
            p = self.p
        x = (w.mT @ p).reshape(-1, chem.P)
        with torch.no_grad():
            res = x.T @ x - self.h
            base = 0.25 * torch.sum(res * res)
            g = x @ res
        pen = z[0] * 0.0
        if self.penalty and self.joint:
            pen = pen + (self.coeff * torch.sin(self.freq * (t - self.offset)).square()).sum()
        if self.joint:
            over = torch.relu(t - self.t_max) + torch.relu(self.t_min - t)
            pen = pen + (self.clamp_w * over.square()).sum()
        if self.reg:
            pen = pen + 0.25 * self.reg * torch.sum(torch.sqrt(w.square() + 1e-9).sum(1).square())
        (grad,) = torch.autograd.grad((x, pen), z, (g, torch.ones_like(pen)))
        return [float(base.item() + pen.detach().item()), float(base.item())], grad.detach()

    def fit(self, steps: int, m: int = 10):
        z = self.z.clone()
        (val, f), g = self(z)
        S = torch.zeros((m, len(z)), device=D)
        Y = torch.zeros_like(S)
        R = torch.zeros(m, device=D)
        k_done = 0
        for k in range(steps):
            k_done = k + 1
            v = -g
            al = []
            for h in range(m - 1, -1, -1):
                a = R[h] * torch.dot(S[h], v)
                v = v - a * Y[h]
                al.append(a)
            gamma = 1.0 / (R[-1] * torch.dot(Y[-1], Y[-1])).clamp(min=1e-7)
            v = v * torch.where(R[-1] > 0, gamma, 0.5)
            for h, alpha in enumerate(reversed(al)):
                v = v + S[h] * (alpha - R[h] * torch.dot(Y[h], v))
            desc = float(torch.dot(g, v))
            if desc >= 0:
                break
            rate = 1.0
            for _ in range(14):
                (nv, nf), ng = self(z + rate * v)
                if nv < val + 1e-4 * rate * desc:
                    break
                rate *= max(0.05, min(0.5, -0.5 * desc * rate / max(nv - val - desc * rate, 1e-32)))
            else:
                break
            s_vec = rate * v
            y_vec = ng - g
            sy = float(torch.dot(s_vec, y_vec))
            if sy > 1e-25:
                S = S.roll(-1, 0); S[-1] = s_vec
                Y = Y.roll(-1, 0); Y[-1] = y_vec
                R = R.roll(-1, 0); R[-1] = 1.0 / sy
            z = z + s_vec; g = ng; val = nv; f = nf
        t, w = self.values(z)
        return cpu(t), cpu(w), k_done, 2.0 * np.sqrt(max(0.0, f))


def discrete_coded_refine(w_signed_2b: np.ndarray, W: np.ndarray, mod_2b: np.ndarray,
                          edges: np.ndarray, G_gpu: torch.Tensor, sweeps: int = 30) -> np.ndarray:
    """Exact rank-2 GPU discrete coordinate descent using legal +/- mod_2b steps inside [-32, 31]!"""
    r, b, c = W.shape
    n = r * b
    words = torch.as_tensor(w_signed_2b.reshape(n, 75), device=D, dtype=torch.long)  # in [-32, 31]
    mods = torch.as_tensor(mod_2b.reshape(n, 75), device=D, dtype=torch.long)
    W_gpu = arr(W)
    gram = W_gpu @ W_gpu.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)
    ids = torch.arange(n, device=D)
    I_t, J_t, S_t, idx_t = it(chem.i), it(chem.j), arr(chem.scale), it(chem.index)
    paths = it(chart(edges))
    side = np.ones((75, 76), int) * 2
    for leaf, row in enumerate(chart(edges)):
        for k_i in row:
            if k_i < 150:
                side[k_i % 75, leaf] = k_i // 75
    side_t = it(side)
    lut = arr(np.array([np.cos(np.arange(128) * chem.step), np.sin(np.arange(128) * chem.step)]).T)

    def packed(u):
        return u[..., I_t] * u[..., J_t] * S_t

    def dot(a, b_):
        return (a * b_).sum(-1)

    for sweep in range(sweeps):
        w_u7 = words & 127
        cs = lut[w_u7]
        all_cs = torch.cat((cs.transpose(1, 2).reshape(n, -1), torch.ones((n, 1), device=D)), 1)
        p_vals = all_cs[:, paths]
        u = p_vals.prod(-1)
        zero = p_vals.abs() < 1e-10
        nonzero = torch.where(zero, 1.0, p_vals).prod(-1)
        counts = zero.sum(-1)
        old = torch.where(side_t == 0, cs[:, :, 0, None], cs[:, :, 1, None])
        ignore = side_t == 2
        # Legal candidate words: words - mods and words + mods, staying in [-32, 31]
        cand_minus = words - mods
        cand_plus = words + mods
        valid_m = cand_minus >= -32
        valid_p = cand_plus <= 31
        cands = torch.stack([torch.where(valid_m, cand_minus, words), torch.where(valid_p, cand_plus, words)], dim=2)
        newcs = lut[cands & 127]
        fresh = torch.where(side_t[None, :, None, :] == 0, newcs[:, :, :, 0, None], newcs[:, :, :, 1, None])
        omit = old.abs() < 1e-10
        num = nonzero[:, None, :] / torch.where(omit, 1.0, old)
        num = torch.where(counts[:, None, :] > omit.long(), 0.0, num)
        v = torch.where(ignore[None, :, None, :], u[:, None, None, :], num[:, :, None, :] * fresh).reshape(n, 150, 76)

        p = packed(u).reshape(r, b, -1)
        x = W_gpu.mT @ p
        y = x.reshape(-1, chem.P)
        z = (W_gpu @ x).reshape(n, chem.P)
        F = y.T @ y - G_gpu
        fz = z @ F
        dv = v - u[:, None, :]

        def quad(a):
            m_mat = (a / S_t)[:, idx_t]
            return dot(dv @ m_mat, v + u[:, None, :])

        dz = quad(z)
        dv2 = dot(dv, dv)
        d2 = (2.0 * dv2 - 0.5 * dv2.square()).clamp(min=0.0)
        change = 4.0 * quad(fz) + 2.0 * (d2 * dot(z, z)[:, None] + dz.square()) + 4.0 * a2 * dz * d2 + a2.square() * d2.square()
        change[d2 < 1e-13] = torch.inf
        valid_both = torch.stack([valid_m, valid_p], dim=2).reshape(n, 150)
        change[~valid_both] = torch.inf

        sel = change.topk(2, dim=1, largest=False).indices
        d_vec = packed(v[ids[:, None], sel]) - p.reshape(n, 1, chem.P)
        zd = z[:, None, :] + 0.5 * a2[:, :, None] * d_vec
        fd = d_vec.reshape(-1, chem.P) @ F
        dl = 4.0 * dot(zd, fd.reshape(n, -1, chem.P)) + 2.0 * (dot(d_vec, d_vec) * dot(zd, zd) + dot(d_vec, zd).square())
        dl[~change.gather(1, sel).isfinite()] = torch.inf
        best_dl, idx_b = dl.min(1)
        proposal = sel[ids, idx_b]
        d_best = d_vec[ids, idx_b]
        order = best_dl.argsort()
        count = int((best_dl < -1e-15).sum())
        if count == 0:
            break
        accepted = 0
        while count > 0:
            chosen = order[:count]
            dt = torch.zeros_like(z)
            dt[chosen] = d_best[chosen]
            mid = z + 0.5 * (gram @ dt.reshape(r, b, chem.P)).reshape(n, chem.P)
            part = dt[chosen].T @ mid[chosen]
            delta = part + part.T
            df = float((delta * (2.0 * F + delta)).sum())
            if df < -1e-15:
                q_sel = proposal[chosen]
                col = q_sel // 2
                sgn = 2 * (q_sel % 2) - 1
                words[chosen, col] = words[chosen, col] + sgn * mods[chosen, col]
                accepted = count
                break
            count //= 2
        if sweep % 5 == 0 or accepted == 0:
            print(f"    [grid {sweep:2d}] accepted={accepted:4d} e2={float(torch.linalg.vector_norm(F))*1e3:.4f} mHa", flush=True)
        if accepted == 0:
            break
    return words.cpu().numpy().reshape(w_signed_2b.shape)


def solve_coded_onebody(
    aw_u7: np.ndarray,
    W: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    ref: dict,
    m0: list[int], m1: list[int], m2: list[int],
    L0: dict, H0: dict, L1: dict, H1: dict, L2: dict, H2: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode exact eigenvectors of h1_prime into rows 0..75 satisfying ALL planted GF(2) codes
    (with H[0..3] free and H[4] fixed from two-body rows 76..79!), then run coded discrete descent!"""
    u2 = chem.decode(aw_u7[76:] * chem.step, edges).reshape(9, 127, 76)
    X = chem.factors(u2, W)
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    # Match rows 0..75 to exact eigenvectors Q^T (order by descending |ev| or preserve existing order)
    # Compute exact continuous signed-gauge angles of Q.T on `edges`!
    v_cur = Q.T.copy()  # (76, 76)
    t_one = np.empty((76, 75), dtype=np.float64)
    for k in reversed(range(75)):
        a, b = edges[k]
        x, y = v_cur[:, a].copy(), v_cur[:, b].copy()
        ang = np.arctan2(y, x)
        # Fold into [-pi/2, pi/2) by flipping v_cur[:, a] sign when |ang| > pi/2
        flip = (ang < -0.5 * np.pi) | (ang >= 0.5 * np.pi)
        ang = np.where(ang >= 0.5 * np.pi, ang - np.pi, np.where(ang < -0.5 * np.pi, ang + np.pi, ang))
        t_one[:, k] = ang
        v_cur[:, a] = np.hypot(x, y) * np.where(flip, -1.0, 1.0)
    # Verify continuous decode matches Q.T up to sign
    u_chk = chem.decode(t_one, edges)
    assert np.max(np.minimum(np.max(np.abs(u_chk - Q.T), axis=1), np.max(np.abs(u_chk + Q.T), axis=1))) < 1e-12

    # Compute sensitivity of each angle on rows 0..75: ev^2 * amplitude^2
    amp_one = amplitude(t_one, edges)
    diag_one = (ev[:, None] ** 2) * (amp_one ** 2)  # (76, 75)

    # Embed into (1219, 75) arrays where rows 76..1218 keep their locked values and bank 4 keeps H[4]!
    # Notice: bank 4 has rows 64..75 (one-body) AND rows 76..79 (two-body), so H[4] MUST stay FIXED from two-body!
    t_full = np.zeros((1219, 75), dtype=np.float64)
    t_full[:76] = t_one
    t_full[76:] = u7_to_signed(aw_u7[76:]) * chem.step
    diag_full = np.zeros((1219, 75), dtype=np.float64)
    diag_full[:76] = diag_one
    row_mask_b03 = np.arange(1219) < 64  # ONLY allow H[0..3] to change; keep H[4..76] FIXED!

    rem = np.zeros((1219, 75), dtype=np.int64)
    for b, m_sched, L_fix, H_fix in [(0, m0, L0, H0), (1, m1, L1, H1), (2, m2, L2, H2)]:
        rem, _, _ = project_bit_level(
            t_full, diag_full, rem, b, m_sched, seed=999 + b,
            fixed_L=L_fix, fixed_H_two=H_fix, row_mask=row_mask_b03,
        )
    # Wait: for rows 64..75 (in bank 4, where H[4] was fixed), project_bit_level ALREADY used L_fix & H_fix[4]
    # and picked the exact minimum-cost legal 5-bit vector for every row 64..75!
    # Now snap rows 0..75 to nearest legal signed integer matching rem mod (1<<s_k)
    mod_cols = np.ones(75, dtype=np.int64)
    for b_idx, ms in [(0, m0), (1, m1), (2, m2)]:
        for k in range(15):
            if ms[k] > 0 or (k < 14 and ms[k + 1] > 0):
                mod_cols[5 * k : 5 * k + 5] = np.maximum(mod_cols[5 * k : 5 * k + 5], 1 << (b_idx + 1))
    w_one_s = nearest_legal_val(t_one, rem[:76], mod_cols[None, :])

    # Coded discrete coordinate descent on rows 0..75 using legal +/- mod_cols steps!
    def reassess(ws):
        u = chem.decode(signed_to_u7(ws) * chem.step, edges)
        aa, bb = linear_sum_assignment(-np.abs(u @ Q))
        mu = np.empty_like(ev); mu[aa] = ev[bb]
        res = u.T @ (mu[:, None] * u) - h1p
        return float(np.linalg.norm(res)), res, mu, u

    best_e1, R_mat, mu, u = reassess(w_one_s)
    for _ in range(25):
        v = np.zeros((76, 150, 76), dtype=np.float64)
        v[..., 0] = 1.0
        for n_e, (a_e, b_e) in enumerate(edges):
            step_e = int(mod_cols[n_e])
            th_base = w_one_s[:, n_e]
            co = np.broadcast_to(np.cos(th_base[:, None] * chem.step), (76, 150)).copy()
            si = np.broadcast_to(np.sin(th_base[:, None] * chem.step), (76, 150)).copy()
            alts = np.stack([th_base - step_e, th_base + step_e], axis=1)
            alts_c = np.where((alts >= -32) & (alts <= 31), alts, th_base[:, None])
            co[:, 2 * n_e : 2 * n_e + 2] = np.cos(alts_c * chem.step)
            si[:, 2 * n_e : 2 * n_e + 2] = np.sin(alts_c * chem.step)
            v[..., b_e] = v[..., a_e] * si
            v[..., a_e] *= co
        dv = v - u[:, None, :]
        norm2 = np.sum(dv ** 2, axis=-1)
        gain = 2.0 * mu[:, None] * np.sum((dv @ R_mat) * (v + u[:, None, :]), axis=-1) + (mu[:, None] ** 2) * (2.0 * norm2 - 0.5 * norm2 ** 2)
        idx_g = gain.argmin(1)
        g_min = gain.min(1)
        rows_ord = np.argsort(g_min)
        cnt = int(np.sum(g_min < -1e-15))
        improved = False
        while cnt > 0:
            rr = rows_ord[:cnt]
            trial = w_one_s.copy()
            col_c = idx_g[rr] // 2
            sgn_c = 2 * (idx_g[rr] % 2) - 1
            cand = trial[rr, col_c] + sgn_c * mod_cols[col_c]
            ok = (cand >= -32) & (cand <= 31)
            trial[rr[ok], col_c[ok]] = cand[ok]
            e_new, Rn, mun, un = reassess(trial)
            if e_new < best_e1 - 1e-13:
                w_one_s = trial; best_e1 = e_new; R_mat = Rn; mu = mun; u = un
                improved = True
                break
            cnt //= 2
        if not improved:
            break

    aw_out = aw_u7.copy()
    aw_out[:76] = signed_to_u7(w_one_s)
    return aw_out, o, best_e1


def eval_all(aw_u7, W, o, edges, ref):
    u_all = chem.decode(aw_u7 * chem.step, edges)
    X = chem.factors(u_all[76:].reshape(9, 127, 76), W)
    e2 = float(np.linalg.norm(X.T @ X - ref["G"]))
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    aa, bb = linear_sum_assignment(-np.abs(u_all[:76] @ Q))
    matched = np.empty_like(ev); matched[aa] = ev[bb]
    e1 = float(np.linalg.norm(h1p - u_all[:76].T @ (matched[:, None] * u_all[:76])))
    gap = float(ref["const"]) + float(np.abs(ev).sum() - ev.sum()) + 0.5 * float(np.sum(o ** 2))
    lam = float(np.abs(ev).sum()) + 0.25 * float(np.sum((np.abs(o + W.sum(1)) + np.abs(W).sum(1)) ** 2))
    leff = float(np.sqrt(gap * (2.0 * lam - gap)))
    return dict(e1_mHa=e1 * 1e3, e2_mHa=e2 * 1e3, E_gap=gap, Lambda=lam, lambda_eff=leff)


def polish_o_and_jacobi(aw_u7, W, o, edges, ref):
    """Optimize offset o (for E_gap floor & Lambda) and apply exact Jacobi copy rotations on (W, H2_I)!"""
    u2 = chem.decode(aw_u7[76:] * chem.step, edges).reshape(9, 127, 76)
    X = chem.factors(u2, W)
    # 1. Optimize o to minimize Lambda while keeping E_gap >= 3.91495 Ha (and e2 is invariant to o!)
    wsum = W.sum(1).ravel()
    wabs = np.abs(W).sum(1).ravel()
    h0 = ref["h"]
    c0 = float(ref["const"])
    x_mat = X  # (405, 2926)

    def obj_o(ovec):
        om = ovec.reshape(9, 45)
        h1p = h0 - chem.square(ovec @ x_mat)
        ev, Q = np.linalg.eigh(h1p)
        sm = np.hypot(ev, 1e-8)
        lam_h1 = float(sm.sum())
        gap = c0 + lam_h1 - float(ev.sum()) + 0.5 * float(np.dot(ovec, ovec))
        wb = ovec + wsum
        wb_sm = np.hypot(wb, 1e-8)
        lam_h2 = 0.25 * float(np.sum((wb_sm + wabs) ** 2))
        lam = lam_h1 + lam_h2
        leff = np.sqrt(max(1e-8, gap * (2.0 * lam - gap)))
        # Gradient wrt h1p: d(lam_h1)/dh1p = Q diag(ev/sm) Q^T, d(gap)/dh1p = Q diag(ev/sm - 1) Q^T
        d_lam_h1 = (Q * (ev / sm)) @ Q.T
        d_gap_h1 = (Q * (ev / sm - 1.0)) @ Q.T
        g_lam_o = -x_mat @ (d_lam_h1[chem.i, chem.j] * chem.scale) + 0.5 * (wb_sm + wabs) * (wb / wb_sm)
        g_gap_o = -x_mat @ (d_gap_h1[chem.i, chem.j] * chem.scale) + ovec
        # d(leff)/d(gap) = (lam - gap)/leff, d(leff)/d(lam) = gap/leff
        g_leff = ((lam - gap) * g_gap_o + gap * g_lam_o) / leff
        # Smooth penalty if gap < 3.9150
        pen_gap = max(0.0, 3.9150 - gap)
        val = leff + 2000.0 * (pen_gap ** 2)
        grad = g_leff - 4000.0 * pen_gap * g_gap_o
        return float(val), grad

    res = minimize(obj_o, o.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-13})
    o_new = res.x.reshape(9, 45)
    # 2. Exact Jacobi orthogonal rotations on [W; H2_I] (leaves error_1, error_2, E_gap IDENTICAL!)
    H2_I = o_new + W.sum(1)
    x_cat = np.concatenate((W, H2_I[:, None, :]), axis=1)
    y_cat = jacobi(x_cat, nround=12)
    W_rot = y_cat[:, :-1]
    H2_I_rot = y_cat[:, -1]
    o_rot = H2_I_rot - W_rot.sum(1)
    return W_rot, o_rot


def run_schedule(name: str, m0: list[int], m1: list[int], m2: list[int], reg: float = 4e-7, seed: int = 42):
    t_start = time.time()
    d = np.load(WORK / "sorted_base.npz")
    aw0 = d["angle_words"].astype(np.int64)
    edges = d["tree_edges"].astype(np.int64)
    W = d["W"].astype(np.float64)
    H2_I = d["H2_I"].astype(np.float64)
    o = H2_I - W.sum(1)
    ref = dict(np.load(REF_PATH))
    G_gpu = arr(ref["G"])

    target_ranks = [30 - m0[k] - m1[k] - m2[k] for k in range(15)]
    print(f"\n================ CODED-QAT RUN: {name} ================", flush=True)
    print(f"Target ranks: {target_ranks} (sum={sum(target_ranks)}, rels={450 - sum(target_ranks)})", flush=True)
    print(f"  m0={m0} (sum={sum(m0)})", flush=True)
    print(f"  m1={m1} (sum={sum(m1)})", flush=True)
    print(f"  m2={m2} (sum={sum(m2)})", flush=True)

    # Step 1: Continuous warm-up on RTX 5050 from sorted_base.npz
    t2 = (u7_to_signed(aw0[76:]) * chem.step).reshape(9, 127, 75)
    rem_zero = np.zeros_like(t2, dtype=np.int64)
    mod_one = np.ones_like(t2, dtype=np.int64)
    obj = CodedObjective(G_gpu, t2, W, edges, np.ones_like(t2, bool), rem_zero, mod_one, penalty=0.0, reg=reg)
    t2, W, it_w, e2_c = obj.fit(120)
    print(f"[Stage 1 Warm-up] {it_w} iters, e2={e2_c*1e3:.4f} mHa, lam_h2_base={0.25*(np.abs(W).sum(1)**2).sum():.2f} ({time.time()-t_start:.1f}s)", flush=True)

    # Pre-snap slot 0 (5 heaviest cols) gently onto 7-bit integer lattice so bit0(slot 0) is clean!
    free_s0 = np.ones_like(t2, dtype=bool)
    pen_mask_s0 = np.zeros_like(t2, dtype=bool); pen_mask_s0[:, :, :5] = True
    for pen in (0.1, 1.0, 10.0):
        obj = CodedObjective(G_gpu, t2, W, edges, free_s0, rem_zero, mod_one, penalty=0.0, reg=reg)
        # Apply barrier only on slot 0
        obj.coeff = arr(obj.diag * pen_mask_s0 * 0.5 * ((chem.step / np.pi) ** 2) * pen)
        obj.penalty = pen
        t2, W, _, e2_c = obj.fit(35)
    w_s0 = np.clip(np.rint(t2[:, :, :5] / chem.step).astype(np.int64), -32, 31)
    t2[:, :, :5] = w_s0 * chem.step
    free_mask = np.ones_like(t2, dtype=bool)
    free_mask[:, :, :5] = False  # slot 0 locked to exact 7-bit integers!
    obj = CodedObjective(G_gpu, t2, W, edges, free_mask, rem_zero, mod_one, penalty=0.0, reg=reg)
    t2, W, _, e2_c = obj.fit(60)
    print(f"[Stage 1b Slot-0 snapped] e2={e2_c*1e3:.4f} mHa ({time.time()-t_start:.1f}s)", flush=True)

    # Step 2: Progressive coded bit-level pinning b = 0, 1, 2!
    t_full = np.zeros((1219, 75), dtype=np.float64)
    diag_full = np.zeros((1219, 75), dtype=np.float64)
    rem_full = np.zeros((1219, 75), dtype=np.int64)
    L_all = {}
    H_all = {}
    mod_cols = np.ones(75, dtype=np.int64)

    for b, m_sched in [(0, m0), (1, m1), (2, m2)]:
        if sum(m_sched) == 0:
            L_all[b], H_all[b] = {}, {}
            continue
        t_full[76:] = t2.reshape(-1, 75)
        diag_full[76:] = obj.diag.reshape(-1, 75)
        rem_full, L_b, H_b = project_bit_level(t_full, diag_full, rem_full, b, m_sched, seed=seed + 1000 * b)
        L_all[b], H_all[b] = L_b, H_b
        # Update per-column modulus: lock bit b on constrained slots AND their reference slot k-1!
        for k in range(15):
            if m_sched[k] > 0 or (k < 14 and m_sched[k + 1] > 0):
                mod_cols[5 * k : 5 * k + 5] = np.maximum(mod_cols[5 * k : 5 * k + 5], 1 << (b + 1))
        rem_2b = rem_full[76:].reshape(9, 127, 75)
        mod_2b = np.broadcast_to(mod_cols[None, None, :], (9, 127, 75)).copy()
        # QAT anneal towards exact legal lattice mod_2b on all constrained slots!
        for pen in (0.05, 0.4, 3.0, 25.0):
            obj = CodedObjective(G_gpu, t2, W, edges, free_mask, rem_2b, mod_2b, penalty=pen, reg=reg)
            t2, W, _, e2_c = obj.fit(45)
        # Re-optimize (L_b, H_b) once so the code adapts to the relaxed basin!
        t_full[76:] = t2.reshape(-1, 75)
        diag_full[76:] = obj.diag.reshape(-1, 75)
        rem_prev_b = rem_full & ((1 << b) - 1)
        rem_full, L_b, H_b = project_bit_level(t_full, diag_full, rem_prev_b, b, m_sched, seed=seed + 2000 * b)
        L_all[b], H_all[b] = L_b, H_b
        rem_2b = rem_full[76:].reshape(9, 127, 75)
        for pen in (5.0, 50.0):
            obj = CodedObjective(G_gpu, t2, W, edges, free_mask, rem_2b, mod_2b, penalty=pen, reg=reg)
            t2, W, _, e2_c = obj.fit(35)
        # Test snap error at this stage!
        w_snap = nearest_legal_val(t2.reshape(-1, 75), rem_full[76:], mod_cols[None, :]).reshape(9, 127, 75)
        e2_snap = chem.exact(chem.decode(signed_to_u7(w_snap) * chem.step, edges), W, ref["G"])
        print(f"[Stage 2 Bit-{b} pinned] cont e2={e2_c*1e3:.4f} mHa | snapped e2={e2_snap*1e3:.4f} mHa ({time.time()-t_start:.1f}s)", flush=True)

    # Step 3: Progressive QAT lock of all remaining angles to exact legal mod_cols lattice!
    rem_2b = rem_full[76:].reshape(9, 127, 75)
    mod_2b = np.broadcast_to(mod_cols[None, None, :], (9, 127, 75)).copy()
    rng = np.random.default_rng(seed)
    n_stages = 8
    for st in range(n_stages):
        ratio = (st + 1) / n_stages
        pen = 0.05 * (2000.0 ** ratio)
        obj = CodedObjective(G_gpu, t2, W, edges, free_mask, rem_2b, mod_2b, penalty=pen, reg=reg)
        t2, W, _, e2_c = obj.fit(40)
        w_near = nearest_legal_val(t2.reshape(-1, 75), rem_full[76:], mod_cols[None, :]).reshape(9, 127, 75)
        dist = np.abs(t2 / chem.step - w_near) / mod_2b
        keys = dist * ((obj.diag + 1e-15) ** 0.05) * (0.95 + 0.10 * rng.random(t2.shape))
        keys[~free_mask] = np.inf
        target_free = round(t2.size * ((1.0 - ratio) ** 1.35))
        n_lock = int(free_mask.sum()) - target_free
        if n_lock > 0:
            lock_idx = np.argpartition(keys.ravel(), n_lock - 1)[:n_lock]
            free_mask.ravel()[lock_idx] = False
            t2[~free_mask] = w_near[~free_mask] * chem.step
        if st % 2 == 1 or st == n_stages - 1:
            print(f"  [QAT {st+1}/{n_stages}] free={int(free_mask.sum()):6d} e2={e2_c*1e3:.4f} mHa ({time.time()-t_start:.1f}s)", flush=True)

    # Final exact snap to legal signed-gauge codewords
    w_s_2b = nearest_legal_val(t2.reshape(-1, 75), rem_full[76:], mod_cols[None, :]).reshape(9, 127, 75)
    # Also allow slot 0 to have mod=1 during discrete polish (Wait: slot 0 bit0 is referenced by slots 1..14!
    # So slot 0 MUST move by mod=2 during discrete polish so bit0(slot 0) NEVER changes!)
    mod_polish = mod_2b.copy()
    if any(m0[1:]):
        mod_polish[:, :, :5] = np.maximum(mod_polish[:, :, :5], 2)
    # Check any bit1/bit2 reference slot k_start - 1 too!
    for b, m_sched in [(1, m1), (2, m2)]:
        for p in range(5):
            for k in range(15):
                if m_sched[k] > p:
                    if k > 0:
                        mod_polish[:, :, 5 * (k - 1) : 5 * k] = np.maximum(mod_polish[:, :, 5 * (k - 1) : 5 * k], 1 << (b + 1))
                    break

    # Step 4: Alternate W refit + Exact Coded Discrete Rank-2 Coordinate Descent on GPU!
    for rnd in range(3):
        t_cur = w_s_2b * chem.step
        obj_w = CodedObjective(G_gpu, t_cur, W, edges, np.zeros_like(t_cur, bool), rem_2b, mod_2b, penalty=0.0, reg=reg * (0.5 ** rnd))
        _, W, _, e2_w = obj_w.fit(120)
        print(f"  [Discrete Round {rnd}] W-refit e2={e2_w*1e3:.4f} mHa, lam_h2={0.25*(np.abs(W).sum(1)**2).sum():.2f}", flush=True)
        w_s_2b = discrete_coded_refine(w_s_2b, W, mod_polish, edges, G_gpu, sweeps=25)
    # Final W refit (with slightly tighter reg sweep to find lowest Lambda still < 19.90 mHa!)
    t_cur = w_s_2b * chem.step
    best_W = W.copy()
    for r_try in (0.0, 1e-7, 3e-7, 6e-7, 1e-6, 2e-6, 4e-6):
        obj_w = CodedObjective(G_gpu, t_cur, best_W, edges, np.zeros_like(t_cur, bool), rem_2b, mod_2b, penalty=0.0, reg=r_try)
        _, W_try, _, _ = obj_w.fit(120)
        e2_try = chem.exact(chem.decode(signed_to_u7(w_s_2b) * chem.step, edges), W_try, ref["G"])
        lam2 = 0.25 * float(np.sum(np.abs(W_try).sum(1) ** 2))
        print(f"  [W sweep reg={r_try:.1e}] e2={e2_try*1e3:.4f} mHa, lam_h2_0={lam2:.2f}", flush=True)
        if e2_try <= 0.01995:
            best_W = W_try
    W = best_W

    # Assemble 2-body angle_words and solve o + Jacobi + coded one-body rows 0..75!
    aw_u7 = aw0.copy()
    aw_u7[76:] = signed_to_u7(w_s_2b.reshape(-1, 75))
    W, o = polish_o_and_jacobi(aw_u7, W, o, edges, ref)
    aw_u7, o, e1_final = solve_coded_onebody(aw_u7, W, o, edges, ref, m0, m1, m2, L_all[0], H_all[0], L_all[1], H_all[1], L_all[2], H_all[2])

    # Final exact verification!
    ranks = verify_delta_ranks(aw_u7)
    off_signed = int(np.count_nonzero((aw_u7 >> 6) ^ ((aw_u7 >> 5) & 1)))
    m_res = eval_all(aw_u7, W, o, edges, ref)
    pred_ccx = 15 * 79 + int(round(6.18 * sum(ranks)))
    pred_score = m_res["lambda_eff"] * (6422 + 2 * pred_ccx) * 405
    print(f"\n=== RESULT {name} ({time.time()-t_start:.1f}s) ===", flush=True)
    print(f"  off_signed = {off_signed} (MUST be 0)", flush=True)
    print(f"  verified delta ranks = {ranks} (sum={sum(ranks)}, target={sum(target_ranks)})", flush=True)
    print(f"  metrics = {m_res}", flush=True)
    print(f"  feasible? e1<=20: {m_res['e1_mHa']<=20.0} | e2<=20: {m_res['e2_mHa']<=20.0} | gap>3.914898: {m_res['E_gap']>3.914898}", flush=True)
    print(f"  projected Full-XOR CCX/pass ~ {pred_ccx} -> projected score ~ {pred_score/1e6:.3f}M", flush=True)

    assert off_signed == 0
    assert all(r <= tr for r, tr in zip(ranks, target_ranks)), (ranks, target_ranks)
    u_2b = chem.decode(aw_u7[76:] * chem.step, edges).reshape(9, 127, 76)
    out_npz = WORK / f"{name}.npz"
    np.savez(
        out_npz,
        H1_I=d["H1_I"],
        H2_I=o + W.sum(1),
        Hsym_lower=d["Hsym_lower"],
        U=u_2b,
        W=W,
        angle_words=aw_u7,
        tree_edges=edges,
    )
    meta = dict(name=name, ranks=ranks, sum_ranks=sum(ranks), target_ranks=target_ranks,
                metrics=m_res, pred_ccx=pred_ccx, pred_score=pred_score,
                m0=m0, m1=m1, m2=m2, npz=str(out_npz))
    (WORK / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="tier1", choices=["tier1", "tier2", "tier0"])
    p.add_argument("--reg", type=float, default=4e-7)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.preset == "tier0":
        # Conservative: sum(r_k)=340 (+45 rels -> ~3,290 CCX -> ~246M, easy pass!)
        m0 = [0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
        m1 = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5]
        m2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    elif args.preset == "tier1":
        # SOTA Smasher: sum(r_k)=320 (+65 rels -> ~3,163 CCX -> ~242M, beats 243.996M!)
        m0 = [0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
        m1 = [0, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5]
        m2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 3]
    else:
        # World-Record Obliterator: sum(r_k)=294 (+91 rels -> ~3,002 CCX -> ~236M!)
        m0 = [0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
        m1 = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]
        m2 = [0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 5]
    run_schedule(f"coded_{args.preset}", m0, m1, m2, reg=args.reg, seed=args.seed)
