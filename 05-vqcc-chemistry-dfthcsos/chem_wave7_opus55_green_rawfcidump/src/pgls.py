# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Progressive quantization with exact discrete local search (PGLS).

Angles are moved onto the brot-bit grid in stages (cheapest first).  After each stage the
still-continuous angles and all weights are refit (L-BFGS), and the exact GPU local search
(gls.GLS scoring formulas) optimizes the already-quantized words in the context of the
continuous remainder, so both sides compensate each other.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from common import N, P
from fit import E2Loss, refit_weights
from gls import circle_coeffs


class PGLS:
    def __init__(self, core, theta, w, brot=7, chunk=3072, log=print, nonneg=True):
        self.core = core
        self.brot = brot
        self.Q = 1 << (brot - 1)
        self.h = math.pi / self.Q
        self.log = log
        self.chunk = chunk
        self.nonneg = nonneg
        dev = core.dev
        self.th = torch.as_tensor(np.asarray(theta), device=dev, dtype=torch.float64).clone()
        self.R, self.B, self.T = self.th.shape
        self.w = torch.as_tensor(np.asarray(w), device=dev, dtype=torch.float64).clone()
        self.C = self.w.shape[2]
        self.qmask = torch.zeros(self.th.shape, dtype=torch.bool, device=dev)
        ang = self.h * torch.arange(2 * self.Q, device=dev, dtype=torch.float64)
        self.cand_c, self.cand_s = torch.cos(ang), torch.sin(ang)
        self.recompute()

    # ------------------------------------------------------------------ state
    def recompute(self):
        with torch.no_grad():
            self.u = self.core.decode(self.th)
            Pk = self.core.pack(self.u)
            self.X = torch.matmul(self.w.transpose(1, 2), Pk)
            Xf = self.X.reshape(-1, P)
            D = Xf.T @ Xf - self.core.G64
            self.e2 = float(torch.linalg.norm(D))
            self.D32 = D.float()
            self.D64 = D
        return self.e2

    def words(self):
        return torch.remainder(torch.round(self.th / self.h).long(), 2 * self.Q)

    def quantize_more(self, frac_total):
        """Round the cheapest still-continuous angles until frac_total of all angles are on the grid."""
        with torch.no_grad():
            n_tot = self.th.numel()
            target = int(round(frac_total * n_tot))
            have = int(self.qmask.sum())
            k = target - have
            if k <= 0:
                return 0
            _, Bc, Cc = circle_coeffs(self.core, self.th.reshape(-1, self.T))
            amp2 = (Bc * Bc + Cc * Cc).sum(-1).reshape(self.th.shape)  # |du/dtheta|^2
            dist = self.th - torch.round(self.th / self.h) * self.h
            w2 = (self.w * self.w).sum(2, keepdim=True)  # importance of the row
            score = amp2 * w2 * dist * dist
            if getattr(self, "sensitive_first", False):
                score = torch.where(self.qmask, torch.full_like(score, -float("inf")), score)
                idx = torch.topk(score.reshape(-1), k).indices
            else:
                score = torch.where(self.qmask, torch.full_like(score, float("inf")), score)
                idx = torch.topk(-score.reshape(-1), k).indices
            if getattr(self, "exact_round", False):
                self.recompute()
                self.round_exact(idx)
            else:
                flat_th = self.th.reshape(-1)
                flat_th[idx] = torch.round(flat_th[idx] / self.h) * self.h
            self.qmask.reshape(-1)[idx] = True
        return k

    @torch.no_grad()
    def round_exact(self, idx):
        """Move each selected continuous angle to floor or ceil grid point, whichever gives the
        smaller exact change of e2^2 on the current state (sequential, exact rank-2 updates)."""
        core = self.core
        T, C, B = self.T, self.C, self.B
        D = self.D64
        wflat = self.w.reshape(-1, C)
        thf = self.th.reshape(-1, T)
        Xf = self.X.reshape(-1, P)
        rows = (idx // T).tolist()
        ts = (idx % T).tolist()
        for b, t in zip(rows, ts):
            r = b // B
            th = thf[b]
            u, Bc, Cc = circle_coeffs(core, th[None])
            u = u[0]
            lo = torch.floor(th[t] / self.h) * self.h
            best = None
            wb = wflat[b]
            alpha = (wb * wb).sum()
            Xr = Xf[r * C:(r + 1) * C]
            y = wb @ Xr
            outs = []
            for cand in (lo, lo + self.h):
                dc = torch.cos(cand) - torch.cos(th[t])
                ds = torch.sin(cand) - torch.sin(th[t])
                un = u + dc * Bc[0, t] + ds * Cc[0, t]
                dp = core.pack(un) - core.pack(u)
                Ddp = D @ dp
                delta = (2.0 * (2.0 * (Ddp @ y) + alpha * (Ddp @ dp)) + 2.0 * (dp @ dp) * (y @ y)
                         + 2.0 * (dp @ y) ** 2 + 4.0 * alpha * (dp @ y) * (dp @ dp) + alpha * alpha * (dp @ dp) ** 2)
                outs.append((delta, dp, cand))
            pick = (outs[1][0] < outs[0][0]).to(torch.float64)
            dp = outs[0][1] * (1 - pick) + outs[1][1] * pick
            cand = outs[0][2] * (1 - pick) + outs[1][2] * pick
            D.add_(torch.outer(dp, y) + torch.outer(y, dp) + alpha * torch.outer(dp, dp))
            Xr.add_(wb[:, None] * dp[None, :])
            thf[b, t] = cand
        self.recompute()

    def refit_continuous(self, iters=150):
        """L-BFGS on the continuous angles and all weights (quantized angles fixed)."""
        fz = self.qmask.float()
        th_fixed = self.th.float()
        th = th_fixed.clone().requires_grad_(True)
        q = (torch.sqrt(torch.clamp(self.w.float(), min=0)) if self.nonneg else self.w.float()).clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th, q], lr=1.0, max_iter=iters, history_size=30, tolerance_grad=1e-15,
                                tolerance_change=1e-20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            te = th * (1 - fz) + th_fixed * fz
            ww = q * q if self.nonneg else q
            X = self.core.xmat(self.core.pack(self.core.decode(te)), ww)
            loss = E2Loss.apply(X, self.core.G32)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            te = th.double() * (1 - fz.double()) + self.th * fz.double()
            self.th = torch.where(self.qmask, self.th, te)
            self.w = (q * q if self.nonneg else q).double()
        return self.recompute()

    # ------------------------------------------------------------------ discrete search
    @torch.no_grad()
    def best_moves(self, per_row=3):
        core = self.core
        R, B, T, C = self.R, self.B, self.T, self.C
        nrow = R * B
        th = self.th.reshape(nrow, T)
        qm = self.qmask.reshape(nrow, T)
        w = self.w.reshape(nrow, C)
        alpha = (w * w).sum(1).float()
        Y = torch.matmul(self.w, self.X).reshape(nrow, P)
        D32 = self.D32
        Y32 = Y.float()
        DY32 = Y32 @ D32
        yy = (Y * Y).sum(1).float()
        best_d = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.float64)
        best_t = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.long)
        best_m = torch.zeros(nrow, per_row, device=core.dev, dtype=torch.long)
        rows_per = max(1, self.chunk // T)
        ii, jj, sc32 = core.ii, core.jj, core.sc32
        cc32, ss32 = self.cand_c.float(), self.cand_s.float()
        for r0 in range(0, nrow, rows_per):
            r1 = min(nrow, r0 + rows_per)
            nb = r1 - r0
            u, Bc, Cc = circle_coeffs(core, th[r0:r1])
            u, Bc, Cc = u.float(), Bc.float(), Cc.float()
            uu = u[:, None, :].expand(nb, T, N)
            S = torch.empty(nb, T, 5, P, device=core.dev, dtype=torch.float32)
            S[:, :, 0] = (uu[..., ii] * Bc[..., jj] + Bc[..., ii] * uu[..., jj]) * sc32
            S[:, :, 1] = (uu[..., ii] * Cc[..., jj] + Cc[..., ii] * uu[..., jj]) * sc32
            S[:, :, 2] = Bc[..., ii] * Bc[..., jj] * sc32
            S[:, :, 3] = (Bc[..., ii] * Cc[..., jj] + Cc[..., ii] * Bc[..., jj]) * sc32
            S[:, :, 4] = Cc[..., ii] * Cc[..., jj] * sc32
            del uu
            DS = (S.reshape(-1, P) @ D32).reshape(nb, T, 5, P)
            GD = torch.matmul(S, DS.transpose(-1, -2))
            GG = torch.matmul(S, S.transpose(-1, -2))
            Sy = torch.matmul(S, Y32[r0:r1, None, :, None]).squeeze(-1)
            SDy = torch.matmul(S, DY32[r0:r1, None, :, None]).squeeze(-1)
            del S, DS
            ct = torch.cos(th[r0:r1]).float()[:, :, None]
            st = torch.sin(th[r0:r1]).float()[:, :, None]
            dc = cc32[None, None, :] - ct
            ds = ss32[None, None, :] - st
            coef = torch.stack([dc, ds, dc * dc, dc * ds, ds * ds], -1)
            dpDdp = (torch.matmul(coef, GD) * coef).sum(-1)
            dpdp = (torch.matmul(coef, GG) * coef).sum(-1)
            dpy = torch.matmul(coef, Sy[..., None]).squeeze(-1)
            dpDy = torch.matmul(coef, SDy[..., None]).squeeze(-1)
            a = alpha[r0:r1, None, None]
            yb = yy[r0:r1, None, None]
            delta = (2.0 * (2.0 * dpDy + a * dpDdp) + 2.0 * dpdp * yb
                     + 2.0 * dpy * dpy + 4.0 * a * dpy * dpdp + a * a * dpdp * dpdp)
            ok = (dpdp > 1e-14) & qm[r0:r1, :, None]
            delta = torch.where(ok, delta, torch.zeros_like(delta)).double()
            vm, im = delta.min(2)
            v, it_ = torch.topk(-vm, per_row, dim=1)
            best_d[r0:r1] = -v
            best_t[r0:r1] = it_
            best_m[r0:r1] = torch.gather(im, 1, it_)
        rows = torch.arange(nrow, device=core.dev)[:, None].expand(nrow, per_row)
        return best_d.reshape(-1), rows.reshape(-1), best_t.reshape(-1), best_m.reshape(-1)

    @torch.no_grad()
    def apply_sequential(self, rows, ts, ms, tol=1e-16, temp=0.0):
        core = self.core
        T, C, B = self.T, self.C, self.B
        D = self.D64
        wflat = self.w.reshape(-1, C)
        thf = self.th.reshape(-1, T)
        Xf = self.X.reshape(-1, P)
        gain = torch.zeros((), device=core.dev, dtype=torch.float64)
        nacc = torch.zeros((), device=core.dev, dtype=torch.long)
        for b, t, m in zip(rows.tolist(), ts.tolist(), ms.tolist()):
            r = b // B
            th = thf[b]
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
            delta = (2.0 * (2.0 * (Ddp @ y) + alpha * (Ddp @ dp)) + 2.0 * (dp @ dp) * (y @ y)
                     + 2.0 * (dp @ y) ** 2 + 4.0 * alpha * (dp @ y) * (dp @ dp) + alpha * alpha * (dp @ dp) ** 2)
            if temp > 0:
                acc = ((delta < -tol) | (torch.rand((), device=core.dev, dtype=torch.float64)
                                         < torch.exp(-delta / temp))).to(torch.float64)
            else:
                acc = (delta < -tol).to(torch.float64)
            dpa = dp * acc
            D.add_(torch.outer(dpa, y) + torch.outer(y, dpa) + alpha * torch.outer(dpa, dp))
            Xr.add_(wb[:, None] * dpa[None, :])
            thf[b, t] = torch.where(acc > 0, self.h * m, thf[b, t])
            gain += delta * acc
            nacc += acc.long()
        return int(nacc), float(gain)

    def gls_iter(self, K=4096, per_row=3, temp=0.0):
        bd, br, bt, bm = self.best_moves(per_row)
        order = torch.argsort(bd)
        if temp > 0:
            # candidates up to a few temperatures uphill, in random order
            ok = bd < 5.0 * temp
            cand = torch.nonzero(ok).reshape(-1)
            cand = cand[torch.randperm(cand.numel(), device=cand.device)][:K]
            sel = cand
        else:
            neg = int((bd < -1e-16).sum())
            K = min(K, neg)
            if K == 0:
                return 0
            sel = order[:K]
        if sel.numel() == 0:
            return 0
        n, gain = self.apply_sequential(br[sel], bt[sel], bm[sel], temp=temp)
        self.recompute()
        return n

    def run_sa(self, iters=100, T0=1e-7, T1=1e-10, K=4096, refit_every=5, save=None):
        """Metropolis variant of the exact local search on a fully quantized table; keeps the best."""
        best = (self.e2, self.th.clone(), self.w.clone())
        t0 = time.time()
        for it in range(iters):
            temp = T0 * (T1 / T0) ** (it / max(1, iters - 1))
            n = self.gls_iter(K, temp=temp)
            if (it + 1) % refit_every == 0:
                self.refit_weights_only(150)
            if self.e2 < best[0]:
                best = (self.e2, self.th.clone(), self.w.clone())
                if save:
                    save(self)
            if it % 5 == 0:
                self.log(f"[pgls-sa] it {it} T {temp:.2e} moves {n} e2 {1e3*self.e2:.4f} best {1e3*best[0]:.4f} ({time.time()-t0:.0f}s)")
        self.th, self.w = best[1], best[2]
        self.recompute()
        return self.e2

    def refit_weights_only(self, iters=150):
        Pk = self.core.pack(self.u.float())
        w, e = refit_weights(self.core, Pk, self.w.float(), iters=iters, nonneg=self.nonneg)
        self.w = w.double()
        return self.recompute()

    # ------------------------------------------------------------------ schedule
    def run(self, fracs=(0.3, 0.5, 0.65, 0.75, 0.83, 0.9, 0.95, 0.98, 1.0), inner=4, cont_iters=150,
            final_iters=40, K=4096, save=None):
        t0 = time.time()
        for f in fracs:
            k = self.quantize_more(f)
            e_round = self.recompute()
            for it in range(inner):
                if f < 1.0:
                    self.refit_continuous(cont_iters)
                else:
                    self.refit_weights_only(cont_iters)
                n = self.gls_iter(K)
            self.log(f"[pgls] frac {f:.2f} (+{k}) round {1e3*e_round:.3f} -> {1e3*self.e2:.4f} mHa "
                     f"(last GLS moves {n}, {time.time()-t0:.0f}s)")
            if save:
                save(self)
        for it in range(final_iters):
            n = self.gls_iter(K)
            if (it + 1) % 4 == 0:
                self.refit_weights_only(cont_iters)
            if it % 4 == 0:
                self.log(f"[pgls] final it {it}: moves {n} e2 {1e3*self.e2:.4f} mHa ({time.time()-t0:.0f}s)")
            if save:
                save(self)
            if n == 0:
                break
        return self.e2
