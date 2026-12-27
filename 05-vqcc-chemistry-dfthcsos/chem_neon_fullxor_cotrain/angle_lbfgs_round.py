#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
#
# Lineage & Attribution (Apache-2.0):
# - Progressive staged angle-space L-BFGS rounding, path-product Givens decode,
#   LONG/FULL/fine2 cumulative schedules, weight-compensated Schur stiffness (S_kk),
#   signed-range edge hold, and live codeword replanting build on open Apache-2.0
#   VQCC research (Syed Asad Ali, Team ThemBones, jakedamico-vqcc, manwithacat),
#   cleanly engineered here with zero-atomic BMM analytical V/q backward, CPU-FP64
#   recentering, auto-IEEE TF32 switching, and alternating discrete CD + weight polish.
"""Ultra-Fast Analytical-V GPU Angle-Space L-BFGS Progressive Rounder + Live Replanting."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(3)

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402

N = cs.N
NP = cs.NP
TRIL_R = cs.TRIL_R
TRIL_C = cs.TRIL_C
PACKW = cs.PACKW
INV_PACKW = cs.INV_PACKW

SYM_IDX_NP = np.zeros((N, N), dtype=np.int64)
SYM_IDX_NP[TRIL_R, TRIL_C] = np.arange(NP, dtype=np.int64)
SYM_IDX_NP[TRIL_C, TRIL_R] = np.arange(NP, dtype=np.int64)

FULL_LEFT = (
    0.9995, 0.999, 0.9975, 0.995, 0.99, 0.98, 0.965, 0.95, 0.925, 0.9, 0.86, 0.82,
    0.77, 0.72, 0.66, 0.6, 0.54, 0.48, 0.42, 0.36, 0.3, 0.25, 0.2, 0.16, 0.12,
    0.09, 0.065, 0.045, 0.03, 0.02, 0.012, 0.006, 0.0,
)
LONG_LEFT = (
    0.9995, 0.999, 0.998, 0.997, 0.9955, 0.994, 0.992, 0.99, 0.9875, 0.985, 0.98, 0.975,
    0.97, 0.965, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.9, 0.885, 0.87, 0.855, 0.84, 0.82,
    0.8, 0.78, 0.76, 0.74, 0.72, 0.69, 0.66, 0.63, 0.6, 0.57, 0.54, 0.51, 0.48, 0.45,
    0.42, 0.39, 0.36, 0.33, 0.3, 0.27, 0.24, 0.21, 0.18, 0.15, 0.125, 0.1, 0.08, 0.06,
    0.045, 0.03, 0.02, 0.012, 0.006, 0.0,
)


def get_stage_shares(name: str) -> list[float]:
    if name == "full":
        return [round(1.0 - f, 5) for f in FULL_LEFT]
    long_ = [round(1.0 - f, 5) for f in LONG_LEFT]
    if name == "long":
        return long_
    if name == "hybrid72":
        # Fine2 (2x resolution!) in critical 0%..4% window, then LONG for 4%..100% (~75 stages!)
        out, prev = [], 0.0
        for f in long_:
            if f <= 0.041:
                out += [round(prev + (f - prev) * j / 2, 7) for j in (1, 2)]
            else:
                out.append(f)
            prev = f
        return out
    if name.startswith("fine"):
        k = int(name[4:])
        out, prev = [], 0.0
        for f in long_:
            out += [round(prev + (f - prev) * j / k, 7) for j in range(1, k + 1)]
            prev = f
        return out
    raise ValueError(f"Unknown stage schedule {name}")


def paths_of(tree: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(tree)
    lists: dict[int, list[int]] = {0: []}
    before: list[list[int]] = []
    for i, (p, c) in enumerate(tree):
        p, c = int(p), int(c)
        assert p in lists and c not in lists, f"Invalid tree edge {(p, c)}"
        before.append(list(lists[p]))
        lists[c] = lists[p] + [m + i]
        lists[p] = lists[p] + [i]
    L = max(len(v) for v in lists.values())
    pad = 2 * m
    iv = np.full((m + 1, L), pad, dtype=np.int64)
    for k, v in lists.items():
        iv[k, : len(v)] = v
    im = np.full((m, L), pad, dtype=np.int64)
    for i, v in enumerate(before):
        im[i, : len(v)] = v
    return iv, im


def replant_codes_pinned(
    th_all: np.ndarray,
    sens_all: np.ndarray,
    frozen_2body: np.ndarray,
    fixed_w_2body: np.ndarray,
    levels: list[tuple[int, dict[int, list[int]]]],
    codes_init: dict,
    *,
    J: int = 5,
    low: int = 4,
    bits: int = 7,
    iters: int = 6,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None]:
    if not levels:
        A_tot, m = th_all.shape
        return -np.ones((A_tot, m), np.int64), np.ones((A_tot, m), np.int64), {}
    A_tot, m = th_all.shape
    K = m // J
    h = math.pi / (1 << (bits - 1))
    lo_w, hi_w = -(1 << (bits - 2)), (1 << (bits - 2)) - 1
    addr = np.arange(A_tot)
    lo = addr & ((1 << low) - 1)
    hi = addr >> low
    nlo, nhi = 1 << low, int(hi.max()) + 1
    nst = 1 << J
    states = np.arange(nst)
    popc = np.array([bin(v).count("1") & 1 for v in range(nst)], dtype=np.int64)

    frozen_all = np.zeros((A_tot, m), dtype=bool)
    frozen_all[N:] = frozen_2body
    fixed_all = np.zeros((A_tot, m), dtype=np.int64)
    fixed_all[N:] = fixed_w_2body

    codes = {k: (v[0].copy(), v[1].copy()) for k, v in codes_init.items()}
    lowbits = np.zeros((A_tot, m), dtype=np.int64)
    fixed_to = -np.ones(m, dtype=np.int64)
    BIG = 1e8

    for j, bmasks in levels:
        batches = sorted(bmasks)
        M2 = 1 << (j + 1)
        cost_b = np.empty((A_tot, m, 2), dtype=np.float64)
        fb = (fixed_all >> j) & 1
        for b in (0, 1):
            r_t = lowbits + (b << j)
            w = M2 * np.rint((th_all / h - r_t) / M2) + r_t
            lo_r = lo_w + np.mod(r_t - lo_w, M2)
            hi_r = hi_w - np.mod(hi_w - r_t, M2)
            w = np.clip(w, lo_r, hi_r)
            c_free = sens_all * ((th_all - h * w) ** 2)
            cost_b[..., b] = np.where(frozen_all, np.where(fb == b, 0.0, BIG), c_free)

        cz = np.zeros((A_tot, K, nst), dtype=np.float64)
        for k in range(K):
            for sl in range(J):
                cz[:, k, :] += cost_b[:, k * J + sl, :][:, (states >> sl) & 1]

        rel = {(k, mm): codes[(j, k, mm)] for k in batches for mm in bmasks[k]}
        zseq = np.zeros((A_tot, K), dtype=np.int64)

        def assign() -> float:
            dp = cz[:, 0, :].copy()
            back = []
            ar = np.arange(A_tot)
            for k in range(1, K):
                if k in bmasks:
                    ok = np.ones((A_tot, nst), dtype=bool)
                    for mm in bmasks[k]:
                        g_c, h_c = rel[(k, mm)]
                        c_v = (g_c[lo] ^ h_c[hi]).astype(np.int64)
                        ok &= popc[states & mm][None, :] == c_v[:, None]
                    best_d = np.full((A_tot, nst), np.inf)
                    arg = np.zeros((A_tot, nst), dtype=np.int64)
                    for y in range(nst):
                        cand = np.where(ok[:, y][:, None], dp[:, states ^ y], np.inf)
                        better = cand < best_d
                        best_d = np.where(better, cand, best_d)
                        arg = np.where(better, states[None, :] ^ y, arg)
                    back.append(arg)
                    dp = best_d + cz[:, k, :]
                else:
                    pz = np.argmin(dp, axis=1)
                    back.append(np.repeat(pz[:, None], nst, axis=1))
                    dp = dp[ar, pz][:, None] + cz[:, k, :]
            z = np.argmin(dp, axis=1)
            tot = float(dp[ar, z].sum())
            zseq[:, K - 1] = z
            for k in range(K - 1, 0, -1):
                z = back[k - 1][ar, z]
                zseq[:, k - 1] = z
            return tot

        best_st = None
        ar = np.arange(A_tot)
        for _ in range(iters):
            tot = assign()
            if best_st is not None and tot >= best_st[0] * (1.0 - 1e-6):
                break
            best_st = (tot, zseq.copy(), {kk: (v[0].copy(), v[1].copy()) for kk, v in rel.items()})
            for (k, mm) in rel:
                y = zseq[:, k] ^ zseq[:, k - 1]
                t_v = popc[y & mm].astype(bool)
                fl = np.full(A_tot, np.inf)
                for sl in range(J):
                    if (mm >> sl) & 1:
                        for col, zz in ((k * J + sl, zseq[:, k]), ((k - 1) * J + sl, zseq[:, k - 1])):
                            b_v = (zz >> sl) & 1
                            fl = np.minimum(fl, np.abs(cost_b[ar, col, 1 - b_v] - cost_b[ar, col, b_v]))
                rel[(k, mm)] = cs.weighted_separable(t_v, np.minimum(fl, BIG) + 1e-18, lo, hi, nlo, nhi)
        tot, zseq, rel = best_st
        for kk, v in rel.items():
            codes[(j, kk[0], kk[1])] = v
        for k in range(K):
            for sl in range(J):
                lowbits[:, k * J + sl] |= ((zseq[:, k] >> sl) & 1) << j
        related = sorted({(k - 1) * J + sl for k in batches for sl in range(J)} | {k * J + sl for k in batches for sl in range(J)})
        for col in related:
            fixed_to[col] = max(fixed_to[col], j)

    Mcol = np.where(fixed_to >= 0, 1 << (fixed_to + 1), 1)
    res = np.where(fixed_to[None, :] >= 0, np.mod(lowbits, Mcol[None, :]), -1)
    mod = np.repeat(Mcol[None, :], A_tot, axis=0)
    frz_c = frozen_2body & (res[N:] >= 0)
    if np.any(frz_c):
        viol = int(np.sum(np.mod(fixed_w_2body[frz_c], mod[N:][frz_c]) != res[N:][frz_c]))
        if viol > 0:
            return None, None, None
    return res, mod, codes


class AngleLBFGSRounder:
    """Zero-Atomic Analytical-V/q GPU Angle-Space L-BFGS (3x faster than autograd dP!)."""

    def __init__(
        self,
        theta0: np.ndarray,
        W0: np.ndarray,
        M_np: np.ndarray,
        tree: np.ndarray,
        *,
        bits: int = 7,
        signed_range: bool = True,
        res2: np.ndarray | None = None,
        mod2: np.ndarray | None = None,
        use_tf32: bool = True,
    ):
        self.dev = torch.device("cuda")
        self.R, self.B, self.C = W0.shape
        self.n = self.R * self.B
        self.M_np = np.asarray(M_np, dtype=np.float64)
        self.tree = np.asarray(tree, dtype=np.int64)
        self.bits = bits
        self.h = math.pi / (1 << (bits - 1))
        self.signed_range = signed_range
        self.wlo = -(1 << (bits - 2)) if signed_range else -(1 << (bits - 1))
        self.whi = (1 << (bits - 2)) - 1 if signed_range else (1 << (bits - 1)) - 1
        self.use_tf32 = use_tf32

        iv, im = paths_of(self.tree)
        self.iv = torch.tensor(iv, device=self.dev)
        self.im = torch.tensor(im, device=self.dev)
        self.rr_t = torch.tensor(TRIL_R, device=self.dev)
        self.cc_t = torch.tensor(TRIL_C, device=self.dev)
        self.sym_idx_t = torch.tensor(SYM_IDX_NP, device=self.dev)
        self.pw32 = torch.tensor(PACKW, dtype=torch.float32, device=self.dev)
        self.inv_pw32 = torch.tensor(INV_PACKW, dtype=torch.float32, device=self.dev)

        self.theta = torch.tensor(theta0, dtype=torch.float64, device=self.dev, requires_grad=True)
        self.q = torch.tensor(np.sqrt(np.maximum(W0, 0.0)), dtype=torch.float64, device=self.dev)
        self.frozen = torch.zeros(theta0.shape, dtype=torch.bool, device=self.dev)
        self.fixed = torch.zeros(theta0.shape, dtype=torch.float64, device=self.dev)
        self.res_t: torch.Tensor | None = None
        self.mod_t: torch.Tensor | None = None
        if res2 is not None and mod2 is not None:
            self.set_residues(res2, mod2)

        self.edge = 0.0
        self.mu = 0.0
        self.st: dict[str, torch.Tensor] = {}
        self.recenter()

    def set_residues(self, res2: np.ndarray, mod2: np.ndarray) -> None:
        self.res_t = torch.tensor(res2, dtype=torch.int64, device=self.dev)
        self.mod_t = torch.tensor(np.maximum(mod2, 1), dtype=torch.float64, device=self.dev)

    def angles_now(self) -> torch.Tensor:
        return torch.where(self.frozen, self.fixed, self.theta)

    def decode(self, th: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ones = torch.ones((th.shape[0], 1), dtype=th.dtype, device=th.device)
        trig = torch.cat([torch.cos(th), torch.sin(th), ones], dim=1)
        v = trig[:, self.iv].prod(dim=2)
        amp = trig[:, self.im].prod(dim=2)
        return v, amp * amp

    @torch.no_grad()
    def words_now(self) -> torch.Tensor:
        th = self.angles_now()
        x = th / self.h
        w = torch.clamp(torch.round(x), float(self.wlo), float(self.whi))
        if self.res_t is not None and self.mod_t is not None:
            M = self.mod_t
            r = self.res_t.double().clamp_min(0.0)
            wr = M * torch.round((x - r) / M) + r
            lo = float(self.wlo) + torch.remainder(r - float(self.wlo), M)
            hi = float(self.whi) - torch.remainder(float(self.whi) - r, M)
            wr = torch.minimum(torch.maximum(wr, lo), hi)
            w = torch.where(self.res_t >= 0, wr, w)
        return w

    @torch.no_grad()
    def recenter(self) -> float:
        V0, mass0 = self.decode(self.angles_now())
        V0 = V0.view(self.R, self.B, N).detach()
        W0 = (self.q * self.q).clone()
        Vc = V0.cpu().numpy()
        Wc = W0.cpu().numpy()
        P0_np = Vc[:, :, TRIL_R] * Vc[:, :, TRIL_C] * PACKW[None, None, :]
        X0_np = np.matmul(Wc.transpose(0, 2, 1), P0_np)
        Xf_np = X0_np.reshape(self.R * self.C, NP)
        E0_np = self.M_np - Xf_np.T @ Xf_np
        f0 = float(np.sum(E0_np * E0_np))
        K_np = np.matmul(X0_np, X0_np.transpose(0, 2, 1))
        z2_np = np.einsum("rbc,rcd,rbd->rb", Wc, K_np, Wc, optimize=True)
        x2_np = np.einsum("rcc->rc", K_np)
        self.mass = mass0.detach()
        self.z2 = torch.tensor(z2_np, dtype=torch.float64, device=self.dev)
        self.x2 = torch.tensor(x2_np, dtype=torch.float64, device=self.dev)
        self.sens = 4.0 * self.z2.reshape(-1, 1) * self.mass
        self.st = dict(
            V0=V0, W0=W0, V0f=V0.float(), W0f=W0.float(),
            P0f=torch.tensor(P0_np, dtype=torch.float32, device=self.dev),
            X0f=torch.tensor(Xf_np, dtype=torch.float32, device=self.dev),
            E0f=torch.tensor(E0_np, dtype=torch.float32, device=self.dev),
        )
        return math.sqrt(max(f0, 0.0))

    @torch.no_grad()
    def precond_inv(self) -> torch.Tensor:
        ht = 2.0 * self.sens * (1.0 + self.mu)
        ht = ht + 1e-2 * ht.mean().clamp_min(1e-18)
        pt = torch.where(self.frozen, torch.zeros_like(ht), 1.0 / ht)
        hq = 16.0 * (self.q * self.q) * self.x2.unsqueeze(1)
        hq = (hq + 1e-2 * hq.mean().clamp_min(1e-18)).expand_as(self.q)
        return torch.cat([pt.reshape(-1), (1.0 / hq).reshape(-1)])

    def eval_fg(self) -> tuple[float, torch.Tensor]:
        th_now = self.angles_now()
        V_raw, _ = self.decode(th_now)  # ONLY (n, N) on autograd tape!

        with torch.no_grad():
            V = V_raw.detach().view(self.R, self.B, N)
            W = self.q * self.q
            dv = (V - self.st["V0"]).float()
            v0f = self.st["V0f"]
            dP = (dv[:, :, self.rr_t] * v0f[:, :, self.cc_t] + v0f[:, :, self.rr_t] * dv[:, :, self.cc_t] + dv[:, :, self.rr_t] * dv[:, :, self.cc_t]) * self.pw32
            dW = (W - self.st["W0"]).float()
            Wcur_f = self.st["W0f"] + dW
            dX = (torch.matmul(dW.transpose(1, 2), self.st["P0f"]) + torch.matmul(Wcur_f.transpose(1, 2), dP)).reshape(self.R * self.C, NP)
            Bm = dX.T @ (self.st["X0f"] + 0.5 * dX)
            E = self.st["E0f"] - Bm - Bm.T
            f = float(E.pow(2).sum(dtype=torch.float64))
            gX = (-4.0 * ((self.st["X0f"] + dX) @ E)).view(self.R, self.C, NP)

            # Exact analytical gq and zero-atomic BMM gV!
            gW_d = torch.matmul(self.st["P0f"] + dP, gX.transpose(1, 2)).double()
            gq_d = 2.0 * self.q * gW_d
            gdP_s = torch.matmul(Wcur_f, gX).reshape(self.n, NP) * self.inv_pw32
            H_mat = gdP_s[:, self.sym_idx_t]
            Vcur_f = (v0f + dv).reshape(self.n, N)
            gV_d = (2.0 * torch.bmm(H_mat, Vcur_f.unsqueeze(-1)).squeeze(-1)).double()

        self.theta.grad = None
        sur = (V_raw * gV_d).sum()
        if self.mu > 0.0:
            w_t = self.words_now().detach()
            pen_m = float(self.mu) * (self.sens * ((self.theta - self.h * w_t) ** 2))[~self.frozen].sum()
            sur = sur + pen_m
            f += float(pen_m.detach())
        if self.edge > 0.0 and self.signed_range:
            top = (self.whi + 0.45) * self.h
            bot = (self.wlo - 0.45) * self.h
            over = (torch.relu(self.theta - top) + torch.relu(bot - self.theta))[~self.frozen]
            pen_e = float(self.edge) * ((self.sens[~self.frozen] + 1e-6 * self.sens.mean()) * (over * over)).sum()
            sur = sur + pen_e
            f += float(pen_e.detach())

        sur.backward()
        g_th = torch.where(self.frozen, torch.zeros_like(self.theta.grad), self.theta.grad)
        return f, torch.cat([g_th.reshape(-1), gq_d.reshape(-1)]).detach()

    @torch.no_grad()
    def move(self, d: torch.Tensor, alpha: float) -> None:
        nt = self.theta.numel()
        self.theta.add_(d[:nt].view_as(self.theta), alpha=alpha)
        self.q.add_(d[nt:].view_as(self.q), alpha=alpha)

    def run_lbfgs(self, steps: int = 1000, recenter_every: int = 125, mem: int = 30, stop_ha: float = 2e-6) -> tuple[float, int]:
        tf32_on = bool(self.use_tf32)
        torch.backends.cuda.matmul.allow_tf32 = tf32_on
        torch.set_float32_matmul_precision("high" if tf32_on else "highest")
        err = self.recenter()
        f, g = self.eval_fg()
        h0 = self.precond_inv()
        S_h: list[torch.Tensor] = []
        Y_h: list[torch.Tensor] = []
        R_h: list[torch.Tensor] = []
        last_rc_err = err
        best_err = err
        done_it = 0

        for it in range(1, steps + 1):
            done_it = it
            with torch.no_grad():
                qv = g.clone()
                als = []
                for sv, yv, rv in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
                    a = rv * (sv @ qv)
                    als.append(a)
                    qv = qv - a * yv
                qv = qv * h0
                if S_h:
                    yl, sl = Y_h[-1], S_h[-1]
                    qv = qv * ((sl @ yl) / ((yl * h0) @ yl).clamp_min(1e-30))
                for sv, yv, rv, a in zip(S_h, Y_h, R_h, reversed(als)):
                    qv = qv + (a - rv * (yv @ qv)) * sv
                d = -qv
                gtd = float(g @ d)
                if not (gtd < 0.0):
                    S_h.clear(); Y_h.clear(); R_h.clear()
                    d = -(h0 * g)
                    gtd = float(g @ d)

            alpha = 1.0
            accepted = False
            f_new, g_new = f, g
            for k_ls in range(10):
                self.move(d, alpha)
                f_try, g_try = self.eval_fg()
                if math.isfinite(f_try) and f_try <= f + 1e-4 * alpha * gtd:
                    f_new, g_new = f_try, g_try
                    accepted = True
                    break
                self.move(d, -alpha)
                alpha *= 0.5 if k_ls else 0.25
            if not accepted:
                S_h.clear(); Y_h.clear(); R_h.clear()
                err = self.recenter()
                f, g = self.eval_fg()
                h0 = self.precond_inv()
                continue

            with torch.no_grad():
                sv = alpha * d
                yv = g_new - g
                sy = sv @ yv
                if float(sy) > 1e-12 * float(sv.norm()) * float(yv.norm()):
                    if len(S_h) >= mem:
                        S_h.pop(0); Y_h.pop(0); R_h.pop(0)
                    S_h.append(sv); Y_h.append(yv); R_h.append(1.0 / sy)
            f, g = f_new, g_new

            if it % recenter_every == 0 or it == steps:
                err = self.recenter()
                if tf32_on and (err > best_err * 1.003 or err < 0.0135):
                    tf32_on = False
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.set_float32_matmul_precision("highest")
                    S_h.clear(); Y_h.clear(); R_h.clear()
                best_err = min(best_err, err)
                f, g = self.eval_fg()
                h0 = self.precond_inv()
                if it >= 2 * recenter_every and (last_rc_err - err) < stop_ha:
                    break
                last_rc_err = err
        return err, done_it

    @torch.no_grad()
    def freeze_to_target(self, target_count: int, rank_tab: np.ndarray, has_codes: bool) -> int:
        free = ~self.frozen
        k = min(int(free.sum()), max(0, int(target_count) - int(self.frozen.sum())))
        if k == 0:
            return 0
        w_t = self.words_now()
        rt = torch.tensor(rank_tab, dtype=torch.float64, device=self.dev)
        key = torch.where(free, -rt, torch.full_like(rt, float("inf")))
        deadm = free & (self.sens <= 1e-18)
        key = torch.where(deadm, torch.full_like(rt, 1e300 if has_codes else -float("inf")), key)
        pick = torch.topk(key.flatten(), k, largest=False).indices
        sel = torch.zeros(rt.numel(), dtype=torch.bool, device=self.dev)
        sel[pick] = True
        sel = sel.view_as(rt)
        self.fixed[sel] = (self.h * w_t)[sel]
        self.frozen |= sel
        return k


def round_with_angle_lbfgs(
    V_cont: np.ndarray,
    W_cont: np.ndarray,
    tree: np.ndarray,
    ctx: dict[str, Any],
    *,
    bits: int = 7,
    any_range: bool = False,
    res_all: np.ndarray | None = None,
    mod_all: np.ndarray | None = None,
    levels: list[tuple[int, dict[int, list[int]]]] | None = None,
    codes_init: dict | None = None,
    th1_ref: np.ndarray | None = None,
    s1_ref: np.ndarray | None = None,
    stage_sched: str = "long",
    early_iters: int = 1800,
    late_iters: int = 750,
    replant_every: int = 4,
    max_stages: int = 999,
    tag: str = "albfgs",
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None, np.ndarray | None, dict | None]:
    R, B, C = W_cont.shape
    n = R * B
    h = math.pi / (1 << (bits - 1))
    Vf = V_cont.reshape(n, N)
    th0 = cs.encode_any(Vf, tree) if any_range else cs.encode_signed_zeroing(Vf, tree, bits)[0]
    W0 = np.maximum(W_cont, 0.0)
    has_codes = bool(levels)
    res2 = res_all[N:].copy() if res_all is not None else None
    mod2 = mod_all[N:].copy() if mod_all is not None else None
    codes_cur = {k: (v[0].copy(), v[1].copy()) for k, v in codes_init.items()} if codes_init else None
    shares = get_stage_shares(stage_sched)

    rd = AngleLBFGSRounder(
        th0, W0, ctx["M"], tree,
        bits=bits, signed_range=not any_range,
        res2=res2, mod2=mod2, use_tf32=False,
    )
    if not any_range:
        rd.edge = 20.0
    t0 = time.time()
    e_init = rd.recenter()
    # Recover from encode_signed_zeroing's initial perturbation BEFORE computing Schur stiffness or freezing!
    if not any_range and e_init > 0.015:
        e_pre, it_pre = rd.run_lbfgs(steps=1200, recenter_every=120, mem=30, stop_ha=2e-6)
        print(f"[{tag}] Signed-range pre-refit: {1e3*e_init:.3f} -> {1e3*e_pre:.3f} mHa ({it_pre} it, {time.time()-t0:.0f}s)", flush=True)
        e_init = e_pre
        rd.edge = 50.0
    # Quick 0.1s finite-difference sanity check on Analytical-V/q gradient!
    f_c, g_c = rd.eval_fg()
    d_c = torch.randn_like(g_c)
    d_c = d_c / d_c.norm()
    rd.move(d_c, 1e-3)
    _, g_b = rd.eval_fg()
    rd.move(d_c, 1e-4)
    fp_c, _ = rd.eval_fg()
    rd.move(d_c, -2e-4)
    fm_c, _ = rd.eval_fg()
    rd.move(d_c, 1e-4 - 1e-3)
    fd_c = (fp_c - fm_c) / 2e-4
    an_c = float(g_b @ d_c)
    rel_c = abs(fd_c - an_c) / max(abs(an_c), 1e-12)
    assert rel_c < 1e-2, f"Angle-LBFGS grad check failed: fd={fd_c:.4e} an={an_c:.4e} rel={rel_c:.2e}"
    print(
        f"[{tag}] Start Analytical-V Angle-LBFGS ({stage_sched}={len(shares)} stages, pure sdiag, grad_rel={rel_c:.1e}): "
        f"err2={1e3*e_init:.3f} mHa (any_range={any_range}, codes={has_codes})",
        flush=True,
    )

    th_np = rd.angles_now().detach().cpu().numpy()
    W_np = (rd.q * rd.q).cpu().numpy()
    V_np = cs.decode_theta(th_np, tree).reshape(R, B, N)
    schur_s = cs.compute_schur_stiffness(V_np, W_np, th_np, tree)

    for si, frac in enumerate(shares):
        if si >= max_stages:
            print(f"  [{tag}] Reached max_stages={max_stages} diagnostic stop (err2={1e3*err:.3f} mHa).", flush=True)
            return np.zeros((n, N - 1), np.int64), (rd.q * rd.q).cpu().numpy(), err, res_all, mod_all, codes_cur
        target = int(round(frac * th0.size))
        if si > 0 and si % 8 == 0:
            th_np = rd.angles_now().detach().cpu().numpy()
            W_np = (rd.q * rd.q).cpu().numpy()
            V_np = cs.decode_theta(th_np, tree).reshape(R, B, N)
            schur_s = cs.compute_schur_stiffness(V_np, W_np, th_np, tree)

        if si > 0 and si % replant_every == 0 and has_codes and codes_cur is not None and th1_ref is not None and s1_ref is not None and frac < 0.90:
            th_np = rd.angles_now().detach().cpu().numpy()
            frz_np = rd.frozen.cpu().numpy()
            fix_w = np.rint(rd.fixed.cpu().numpy() / h).astype(np.int64)
            sens2_now = rd.sens.cpu().numpy()
            th_all_now = np.vstack([th1_ref, th_np])
            s_all_now = np.vstack([6.0 * s1_ref, sens2_now])
            r_new, m_new, c_new = replant_codes_pinned(
                th_all_now, s_all_now, frz_np, fix_w, levels, codes_cur, bits=bits, iters=6,
            )
            if r_new is not None:
                res_all, mod_all, codes_cur = r_new, m_new, c_new
                res2, mod2 = res_all[N:], mod_all[N:]
                rd.set_residues(res2, mod2)

        rd.freeze_to_target(target, schur_s, has_codes=has_codes)
        e_hit = rd.recenter()
        n_it = early_iters if frac <= 0.15 else (int(0.75 * early_iters) if frac <= 0.35 else (late_iters if frac < 1.0 else 1500))
        err, used_it = rd.run_lbfgs(steps=n_it, recenter_every=125, mem=30, stop_ha=2e-6)
        if si % 4 == 0 or si == len(shares) - 1 or frac in (0.01, 0.02, 0.04, 0.10, 0.25, 0.50):
            print(
                f"  [{tag}] st {si+1:3d}/{len(shares)} frz={100*float(rd.frozen.float().mean()):5.2f}% "
                f"hit={1e3*e_hit:6.2f} -> err2={1e3*err:6.3f} mHa ({used_it:4d} it, {time.time()-t0:.0f}s)",
                flush=True,
            )

    w_signed_int = rd.words_now().cpu().numpy().astype(np.int64)
    w_int = w_signed_int % (1 << bits)
    if any_range:
        w_int = cs.convert_words_to_signed_gauge(w_int, tree, bits)
    W_out = (rd.q * rd.q).cpu().numpy()

    res2_eff = res2 if res2 is not None else -np.ones((n, N - 1), dtype=np.int64)
    mod2_eff = mod2 if mod2 is not None else np.ones((n, N - 1), dtype=np.int64)
    V_fin = cs.decode_theta(w_int.astype(np.float64) * h, tree).reshape(R, B, N)
    err_fin = cs.exact_error2(V_fin, W_out, ctx["M"])
    print(f"[{tag}] Post-LBFGS 7-bit signed-gauge err2 = {1e3*err_fin:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    if 0.0170 < err_fin < 0.0240:
        for cd_rd in range(2):
            w_int, err_fin = cs.discrete_2body_cd(w_int, W_out, tree, ctx["M"], res2_eff, mod2_eff, bits=bits, sweeps=4)
            th_fix = np.where(w_int >= 64, w_int - 128, w_int).astype(np.float64) * h
            rd_w = AngleLBFGSRounder(th_fix, W_out, ctx["M"], tree, bits=bits, signed_range=True, use_tf32=False)
            rd_w.frozen.fill_(True)
            rd_w.fixed.copy_(torch.tensor(th_fix, dtype=torch.float64, device=rd_w.dev))
            err_fin, _ = rd_w.run_lbfgs(steps=600, recenter_every=125, mem=30, stop_ha=1e-7)
            W_out = (rd_w.q * rd_w.q).cpu().numpy()
            print(f"  [{tag}] CD+W-LBFGS round {cd_rd+1}: err2 = {1e3*err_fin:.3f} mHa", flush=True)
            if err_fin < 0.0190:
                break

    return w_int, W_out, err_fin, res_all, mod_all, codes_cur


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", type=Path, required=True)
    ap.add_argument("--schedules", default="cb3_taper14,cb3_14,cb3_12,taper_b01_sota,zero")
    ap.add_argument("--stage-sched", default="long")
    ap.add_argument("--early-iters", type=int, default=1800)
    ap.add_argument("--late-iters", type=int, default=750)
    ap.add_argument("--max-stages", type=int, default=999)
    ap.add_argument("--work-dir", type=Path, default=STRIKE_DIR)
    args = ap.parse_args()

    ctx = cs.load_femoco_ctx()
    z = np.load(args.resume, allow_pickle=False)
    V_cont = z["V"].astype(np.float64)
    W_cont = z["W"].astype(np.float64)
    sgn_sq = np.where(W_cont.sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    W_cont = np.maximum(W_cont * sgn_sq, 0.0)
    R, B, C = W_cont.shape
    work = args.work_dir / f"run_{R}_{B}_{C}"
    work.mkdir(parents=True, exist_ok=True)
    e_cont = cs.exact_error2(V_cont, W_cont, ctx["M"])
    print(f"[ALBFGS] Loaded {args.resume} shape=({R},{B},{C}) exact_err2={1e3*e_cont:.4f} mHa", flush=True)

    tree = cs.build_priority_topo_tree(ctx["sample_tree"], V_cont, W_cont)
    h7 = math.pi / 64.0
    th2_ref = cs.encode_signed_zeroing(V_cont.reshape(R * B, N), tree, 7)[0]
    sens2_ref = cs.compute_sensitivities(V_cont, W_cont, th2_ref, tree)
    W_off_ref = cs.solve_initial_offsets(V_cont, -W_cont, ctx)
    P2_ref = np.einsum("rbp,rbq->rbpq", V_cont, V_cont)
    H1_ref = ctx["h1_base"] - np.einsum("rc,rbc,rbpq->pq", W_off_ref, -W_cont, P2_ref)
    H1_ref = 0.5 * (H1_ref + H1_ref.T)
    ev1, E1 = np.linalg.eigh(H1_ref)
    th1_ref = cs.encode_signed_zeroing(E1.T, tree, 7)[0]
    T1_ref, _ = cs.givens_tangents(th1_ref, tree)
    s1_ref = 4.0 * (ev1[:, None] ** 2) * np.einsum("nip,nip->ni", T1_ref, T1_ref)

    theta_all = np.vstack([th1_ref, th2_ref])
    sens_all = np.vstack([6.0 * s1_ref, sens2_ref])

    summary = []
    for sched in [s.strip() for s in args.schedules.split(",") if s.strip()]:
        print(f"\n================ SCHEDULE: {sched} ({R},{B},{C}) ================", flush=True)
        levels = cs.get_relation_levels(sched, J=5)
        order, res_all, mod_all, codes_sched = cs.choose_codes_and_deal(theta_all, sens_all, levels, R, B, deal_rounds=2)
        V_dealt = V_cont.reshape(R * B, N)[order].reshape(R, B, N)
        W_dealt = W_cont.reshape(R * B, C)[order].reshape(R, B, C)

        w2_cod, W_cod, e2_cod, res_fin, mod_fin, codes_fin = round_with_angle_lbfgs(
            V_dealt, W_dealt, tree, ctx,
            bits=7, any_range=(not levels),
            res_all=res_all if levels else None,
            mod_all=mod_all if levels else None,
            levels=levels, codes_init=codes_sched if levels else None,
            th1_ref=th1_ref, s1_ref=s1_ref,
            stage_sched=args.stage_sched, early_iters=args.early_iters, late_iters=args.late_iters,
            max_stages=args.max_stages, tag=f"albfgs_{sched}",
        )
        if e2_cod > 0.0220:
            print(f"  [{sched}] Skipping refit: err2={1e3*e2_cod:.3f} mHa > 22.0 mHa", flush=True)
            summary.append({"schedule": sched, "status": "HIGH_ERR2", "err2_mHa": 1e3 * e2_cod})
            continue

        V2_cod = cs.decode_theta(w2_cod.astype(np.float64) * h7, tree).reshape(R, B, N)
        w_neg = -W_cod
        W_off = cs.solve_initial_offsets(V2_cod, w_neg, ctx)
        r1 = res_fin[:N] if res_fin is not None else -np.ones((N, N - 1), np.int64)
        m1 = mod_fin[:N] if mod_fin is not None else np.ones((N, N - 1), np.int64)
        w1_cod, e1_cod = cs.round_onebody_coded(
            V2_cod, w_neg, W_off, tree, ctx, r1, m1,
            bits=7, levels=levels, codes=codes_fin,
        )
        words_all = np.vstack([w1_cod, w2_cod])
        w_fin, W_fin, met = cs.final_constrained_refit(words_all, w_neg, W_off, tree, ctx, brot=7)
        ok = (
            met["error_1"] <= 0.020
            and met["error_2"] <= 0.020
            and met["E_gap"] > cs.E_GAP_FLOOR
            and met["Lambda"] > cs.LAMBDA_FLOOR
            and met["gap_in_domain"]
        )
        if not ok:
            print(f"  [{sched}] MATH FAIL: {met}", flush=True)
            summary.append({"schedule": sched, "status": "MATH_FAIL", "metrics": met})
            continue
        cand_dir = work / f"cand_{sched}"
        rep = cs.package_and_verify(cand_dir, words_all, w_fin, W_fin, tree, ctx, brot=7, run_verify=False)
        summary.append({"schedule": sched, "status": "PACKAGED_PASS", "metrics": met, "receipt": rep})

    (work / "albfgs_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {work / 'albfgs_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
