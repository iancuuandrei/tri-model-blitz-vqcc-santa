# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-batched exact local search over the two-body angle words ("GLS").

For row b and angle t the decoded row is the circle u(x) = a + b cos x + c sin x.  A word
change t -> m gives du = dc*b + ds*c (dc = cos x' - cos x, ds = sin x' - sin x) and the
projector change is exactly
    dp = dc S1 + ds S2 + dc^2 S3 + dc ds S4 + ds^2 S5,
    S1 = pack(ub^T+bu^T), S2 = pack(uc^T+cu^T), S3 = pack(bb^T), S4 = pack(bc^T+cb^T), S5 = pack(cc^T).
With y = sum_c w_bc x_c and alpha = sum_c w_bc^2 the exact change of e2^2 (other rows fixed) is
    2(2 dp.Dy + alpha dp^T D dp) + 2|dp|^2|y|^2 + 2(dp.y)^2 + 4 alpha (dp.y)|dp|^2 + alpha^2|dp|^4,
so one batched GEMM with D (fp64-formed, fp32-stored residual) gives the 5x5 Gram blocks of every
live (row, angle) and all 2^brot candidate words are scored in closed form.  The best move of each
row is collected, the top-K are applied together and the exact e2 is recomputed (K adapts).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from common import N, P
from fit import E2Loss, refit_weights


def circle_coeffs(core, theta):
    """theta (n, T) -> u (n,N), Bc (n,T,N), Cc (n,T,N): u = a_t + Bc_t cos(theta_t) + Cc_t sin(theta_t)."""
    dev, dt = theta.device, theta.dtype
    n, T = theta.shape
    fidx = core.fidx
    L = fidx.shape[1]
    one = torch.ones(n, 1, device=dev, dtype=dt)
    cs = torch.cat([torch.cos(theta), torch.sin(theta), one], 1)
    f = cs[:, fidx]  # n,N,L
    u = f.prod(-1)
    pre = torch.cumprod(torch.cat([torch.ones_like(f[..., :1]), f[..., :-1]], -1), -1)
    suf = torch.flip(torch.cumprod(torch.flip(torch.cat([f[..., 1:], torch.ones_like(f[..., :1])], -1), [-1]), -1), [-1])
    loo = pre * suf
    Bc = torch.zeros(n, T + 1, N, device=dev, dtype=dt)
    Cc = torch.zeros(n, T + 1, N, device=dev, dtype=dt)
    kk = torch.arange(N, device=dev).view(N, 1).expand(N, L)
    is_cos = fidx < T
    is_sin = (fidx >= T) & (fidx < 2 * T)
    ac = torch.where(is_cos, fidx, torch.full_like(fidx, T))
    asn = torch.where(is_sin, fidx - T, torch.full_like(fidx, T))
    rows = torch.arange(n, device=dev).view(n, 1, 1).expand(n, N, L)
    Bc.index_put_((rows, ac.expand(n, N, L), kk.expand(n, N, L)), loo * is_cos, accumulate=True)
    Cc.index_put_((rows, asn.expand(n, N, L), kk.expand(n, N, L)), loo * is_sin, accumulate=True)
    return u, Bc[:, :T], Cc[:, :T]


class GLS:
    def __init__(self, core, words, w, brot=7, chunk=3072, log=print):
        self.core = core
        self.brot = brot
        self.Q = 1 << (brot - 1)
        self.h = math.pi / self.Q
        self.log = log
        self.chunk = chunk
        dev = core.dev
        self.words = torch.as_tensor(np.asarray(words), device=dev, dtype=torch.long).clone()
        self.R, self.B, self.T = self.words.shape
        self.w = torch.as_tensor(np.asarray(w), device=dev, dtype=torch.float64).clone()
        self.C = self.w.shape[2]
        ang = self.h * torch.arange(2 * self.Q, device=dev, dtype=torch.float64)
        self.cand_c, self.cand_s = torch.cos(ang), torch.sin(ang)
        self.recompute()

    def theta(self):
        return self.words.double() * self.h

    def recompute(self):
        with torch.no_grad():
            th = self.theta()
            self.u = self.core.decode(th)  # R,B,N
            Pk = self.core.pack(self.u)
            self.X = torch.matmul(self.w.transpose(1, 2), Pk)  # R,C,P
            Xf = self.X.reshape(-1, P)
            D = Xf.T @ Xf - self.core.G64
            self.e2 = float(torch.linalg.norm(D))
            self.D32 = D.float()
            self.D64 = D
        return self.e2

    def refit(self, iters=200, nonneg=True):
        Pk = self.core.pack(self.u.float())
        w, e = refit_weights(self.core, Pk, self.w.float(), iters=iters, nonneg=nonneg)
        self.w = w.double()
        return self.recompute()

    @torch.no_grad()
    def best_moves(self, amp_thr=1e-6, window=None, per_row=1):
        """Score every word change of every live (row, angle); return the best `per_row` angles of
        every row as flat (delta, row, t, m) lists."""
        core = self.core
        R, B, T, C = self.R, self.B, self.T, self.C
        nrow = R * B
        th = self.theta().reshape(nrow, T)
        w = self.w.reshape(nrow, C)
        alpha = (w * w).sum(1)  # nrow
        Y = torch.matmul(self.w, self.X).reshape(nrow, P)  # y_b = sum_c w_bc x_rc
        D32 = self.D32
        DY = (Y.float() @ D32).double()  # nrow,P   (D symmetric)
        yy = (Y * Y).sum(1)
        best_d = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.float64)
        best_t = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.long)
        best_m = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.long)
        rows_per = max(1, self.chunk // T)
        ii, jj = core.ii, core.jj
        sc = core.sc64
        cur_w = self.words.reshape(nrow, T)
        f32 = torch.float32
        Y32, DY32 = Y.float(), DY.float()
        sc32 = core.sc32
        cand_c32, cand_s32 = self.cand_c.float(), self.cand_s.float()
        for r0 in range(0, nrow, rows_per):
            r1 = min(nrow, r0 + rows_per)
            nb = r1 - r0
            u, Bc, Cc = circle_coeffs(core, th[r0:r1])  # fp64 closed form (exact factors)
            u, Bc, Cc = u.float(), Bc.float(), Cc.float()
            uu = u[:, None, :].expand(nb, T, N)
            S = torch.empty(nb, T, 5, P, device=core.dev, dtype=f32)
            S[:, :, 0] = (uu[..., ii] * Bc[..., jj] + Bc[..., ii] * uu[..., jj]) * sc32
            S[:, :, 1] = (uu[..., ii] * Cc[..., jj] + Cc[..., ii] * uu[..., jj]) * sc32
            S[:, :, 2] = Bc[..., ii] * Bc[..., jj] * sc32
            S[:, :, 3] = (Bc[..., ii] * Cc[..., jj] + Cc[..., ii] * Bc[..., jj]) * sc32
            S[:, :, 4] = Cc[..., ii] * Cc[..., jj] * sc32
            del uu
            DS = (S.reshape(-1, P) @ D32).reshape(nb, T, 5, P)
            GD = torch.matmul(S, DS.transpose(-1, -2))  # S^T D S (nb,T,5,5)
            GG = torch.matmul(S, S.transpose(-1, -2))
            Sy = torch.matmul(S, Y32[r0:r1, None, :, None]).squeeze(-1)  # nb,T,5
            SDy = torch.matmul(S, DY32[r0:r1, None, :, None]).squeeze(-1)
            del S, DS
            ct = torch.cos(th[r0:r1]).float()[:, :, None]
            st = torch.sin(th[r0:r1]).float()[:, :, None]
            dc = cand_c32[None, None, :] - ct  # nb,T,M
            ds = cand_s32[None, None, :] - st
            coef = torch.stack([dc, ds, dc * dc, dc * ds, ds * ds], -1)  # nb,T,M,5
            dpDdp = (torch.matmul(coef, GD) * coef).sum(-1)
            dpdp = (torch.matmul(coef, GG) * coef).sum(-1)
            dpy = torch.matmul(coef, Sy[..., None]).squeeze(-1)
            dpDy = torch.matmul(coef, SDy[..., None]).squeeze(-1)
            a = alpha[r0:r1, None, None].float()
            yb = yy[r0:r1, None, None].float()
            delta = (2.0 * (2.0 * dpDy + a * dpDdp) + 2.0 * dpdp * yb
                     + 2.0 * dpy * dpy + 4.0 * a * dpy * dpdp + a * a * dpdp * dpdp)
            delta = torch.where(dpdp > 1e-14, delta, torch.zeros_like(delta)).double()
            if window is not None:
                cw = cur_w[r0:r1][:, :, None]
                mm = torch.arange(2 * self.Q, device=core.dev)[None, None, :]
                dist = torch.remainder(mm - cw + self.Q, 2 * self.Q) - self.Q
                delta = torch.where(dist.abs() <= window, delta, torch.zeros_like(delta))
            vm, im = delta.min(2)  # nb,T  best word per angle
            v, it_ = torch.topk(-vm, per_row, dim=1)
            best_d[r0:r1] = -v
            best_t[r0:r1] = it_
            best_m[r0:r1] = torch.gather(im, 1, it_)
        rows = torch.arange(nrow, device=core.dev)[:, None].expand(nrow, per_row)
        return best_d.reshape(-1), rows.reshape(-1), best_t.reshape(-1), best_m.reshape(-1)

    @torch.no_grad()
    def apply_sequential(self, rows, ts, ms, tol=1e-16):
        """Re-score each screened candidate exactly on the current state and apply it if it still
        improves e2^2.  Everything stays on the GPU (no host synchronisation per candidate):
        the accept flag multiplies the exact rank-2 update of D, of the group's copies and the word."""
        core = self.core
        T, C, B = self.T, self.C, self.B
        D = self.D64
        wflat = self.w.reshape(-1, C)
        thf = self.words.reshape(-1, T)
        Xf = self.X.reshape(-1, P)
        gain = torch.zeros((), device=core.dev, dtype=torch.float64)
        nacc = torch.zeros((), device=core.dev, dtype=torch.long)
        rows_l, ts_l, ms_l = rows.tolist(), ts.tolist(), ms.tolist()
        for b, t, m in zip(rows_l, ts_l, ms_l):
            r = b // B
            th = thf[b].double() * self.h
            u, Bc, Cc = circle_coeffs(core, th[None])
            u = u[0]
            dc = self.cand_c[m] - torch.cos(th[t])
            ds = self.cand_s[m] - torch.sin(th[t])
            un = u + dc * Bc[0, t] + ds * Cc[0, t]
            dp = core.pack(un) - core.pack(u)
            wb = wflat[b]
            alpha = (wb * wb).sum()
            Xr = Xf[r * C:(r + 1) * C]
            y = wb @ Xr
            Ddp = D @ dp
            dpDy = Ddp @ y
            dpDdp = Ddp @ dp
            dpdp = dp @ dp
            dpy = dp @ y
            yy = y @ y
            delta = 2.0 * (2.0 * dpDy + alpha * dpDdp) + 2.0 * dpdp * yy + 2.0 * dpy * dpy \
                + 4.0 * alpha * dpy * dpdp + alpha * alpha * dpdp * dpdp
            acc = (delta < -tol).to(torch.float64)
            dpa = dp * acc
            D.add_(torch.outer(dpa, y) + torch.outer(y, dpa) + alpha * torch.outer(dpa, dp))
            Xr.add_(wb[:, None] * dpa[None, :])
            thf[b, t] = torch.where(acc > 0, torch.full_like(thf[b, t], m), thf[b, t])
            gain += delta * acc
            nacc += acc.long()
        return int(nacc), float(gain)

    def step(self, K, window=None, per_row=3):
        bd, br, bt, bm = self.best_moves(window=window, per_row=per_row)
        order = torch.argsort(bd)
        neg = int((bd < -1e-16).sum())
        K = min(K, neg)
        if K == 0:
            return 0, 0.0, self.e2
        sel = order[:K]
        pred = float(bd[sel].sum())
        acc, gain = self.apply_sequential(br[sel], bt[sel], bm[sel])
        new = self.recompute()
        return acc, gain, new

    def run(self, iters=100, K0=256, refit_every=10, refit_iters=150, window=None, nonneg=True, tag=""):
        K = K0
        t0 = time.time()
        for it in range(iters):
            n, pred, e = self.step(K, window)
            if n == 0:
                self.log(f"[gls{tag}] it {it}: no improving move; e2 {1e3*e:.4f} mHa")
                break
            if (it + 1) % refit_every == 0:
                e = self.refit(refit_iters, nonneg)
            if it % 5 == 0 or it == iters - 1:
                self.log(f"[gls{tag}] it {it}: moves {n} pred {pred:.3e} e2 {1e3*e:.4f} mHa K {K} ({time.time()-t0:.0f}s)")
        return self.e2
