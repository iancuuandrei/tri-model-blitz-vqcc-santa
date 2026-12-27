# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Optimal-brain-quantization (GPTQ-style) rounding of the two-body angles, one group at a time.

For group r, the exact Gauss-Newton model of e2^2 in the live angles theta_r and the
group's weights w_r (all other parameters fixed) is assembled analytically:

  e2^2(d) ~ e0 + g^T d + d^T H d,   H = H1 + H2 + H3,
  d(XX^T) = sum_c (dx_c x_c^T + x_c dx_c^T),  dx_c = sum_i w_{b_i c} q_i dtheta_i + sum_b p_b dw_bc,
  q_i = pack(u j^T + j u^T)  (j = du/dtheta of live angle i),  p_b = pack(u_b u_b^T),
  H1: 2 sum_cc' K_cc' dx_c.dx_c'      (K = X_r X_r^T)
  H2: 2 sum_cc' (dx_c.x_c')(x_c.dx_c')
  H3: 2 sum_c dx_c^T D dx_c           (residual curvature, D = XX^T - G)

The weights are eliminated exactly (Schur complement), the continuous Newton step is
taken, and the angles are rounded sequentially in act-order with optimal compensation of
the not-yet-rounded angles (Cholesky of H_eff^{-1}, as in GPTQ).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from common import N, P
from core import factor_index


def circle_jacobian(core, theta_r):
    """For rows theta_r (B, T): u (B,N) and du/dtheta (B, T, N) (exact, via the closed form)."""
    dev = theta_r.device
    B, T = theta_r.shape
    fidx = core.fidx  # (N, L)
    L = fidx.shape[1]
    one = torch.ones(B, 1, device=dev, dtype=theta_r.dtype)
    cs = torch.cat([torch.cos(theta_r), torch.sin(theta_r), one], dim=1)  # B, 2T+1
    dcs = torch.cat([-torch.sin(theta_r), torch.cos(theta_r), torch.zeros_like(one)], dim=1)
    f = cs[:, fidx]  # B, N, L
    u = f.prod(-1)
    # leave-one-out products along L
    pre = torch.cumprod(torch.cat([torch.ones_like(f[..., :1]), f[..., :-1]], -1), -1)
    suf = torch.flip(torch.cumprod(torch.flip(torch.cat([f[..., 1:], torch.ones_like(f[..., :1])], -1), [-1]), -1), [-1])
    loo = pre * suf  # B, N, L
    df = dcs[:, fidx]  # derivative of each factor wrt its own angle
    contrib = loo * df  # B, N, L : d u_k / d theta_{angle(fidx[k,l])}
    ang = fidx.clone()
    ang = torch.where(ang >= T, ang - T, ang)  # angle index of each slot (2T -> T = dummy)
    J = torch.zeros(B, T + 1, N, device=dev, dtype=theta_r.dtype)
    kk = torch.arange(N, device=dev).view(N, 1).expand(N, L)
    J.index_put_((torch.arange(B, device=dev).view(B, 1, 1).expand(B, N, L), ang.expand(B, N, L), kk.expand(B, N, L)),
                 contrib, accumulate=True)
    return u, J[:, :T, :]


def pack_sym(core, u, j):
    """pack(u j^T + j u^T) for broadcastable u (...,N), j (...,N)."""
    ii, jj = core.ii, core.jj
    sc = core.sc64 if u.dtype == torch.float64 else core.sc32
    return (u[..., ii] * j[..., jj] + j[..., ii] * u[..., jj]) * sc


def _chol(Hm, damp):
    d = Hm.diagonal().clamp(min=0).mean()
    eye = torch.eye(Hm.shape[0], device=Hm.device, dtype=Hm.dtype)
    while True:
        L, info = torch.linalg.cholesky_ex(Hm + damp * d * eye)
        if int(info) == 0:
            return L, damp
        damp *= 10.0


def group_round(core, theta, w, r, frozen_mask, brot=7, amp_thr=1e-2, damp=1e-6, log=print, dtype=torch.float64, use_h3=False):
    """Round all angles of group r. theta (R,B,T) float64 tensor (modified copy returned), w (R,B,C).
    frozen_mask (R,B,T) bool for already-rounded angles (other groups).  Returns new theta, w."""
    t0 = time.time()
    h = math.pi / (1 << (brot - 1))
    R, B, T = theta.shape
    C = w.shape[2]
    dev = theta.device
    theta = theta.clone()
    w = w.clone()
    with torch.no_grad():
        u_all = core.decode(theta.to(dtype))
        Pk = core.pack(u_all)  # R,B,P
        X = torch.matmul(w.to(dtype).transpose(1, 2), Pk)  # R,C,P
        Xf = X.reshape(R * C, -1)
        D = Xf.T @ Xf - core.G64.to(dtype)
        e0 = float(torch.linalg.norm(D))
        # live angles of group r
        th_r = theta[r].to(dtype)
        u_r, J_r = circle_jacobian(core, th_r)  # B,N ; B,T,N
        amp = J_r.norm(dim=-1)  # |du/dtheta| = incoming amplitude
        live = amp > amp_thr
        # tiny-amplitude angles: round to nearest immediately
        thq_r = torch.round(theta[r] / h) * h
        theta[r] = torch.where(live, theta[r], thq_r)
        bI, tI = torch.nonzero(live, as_tuple=True)
        n = int(bI.numel())
        Z = pack_sym(core, u_r[bI], J_r[bI, tI])  # n,P
        Pm = Pk[r]  # B,P
        Xr = X[r]  # C,P
        wr = w[r].to(dtype)  # B,C
        K = Xr @ Xr.T  # C,C
        Wth = wr[bI]  # n,C
        A = Z @ Xr.T  # n,C
        Bp = Pm @ Xr.T  # B,C
        DZ = D @ Z.T  # P,n
        DX = D @ Xr.T  # P,C
        DP = D @ Pm.T  # P,B
        # gradient
        g_th = 4.0 * (Wth * (Z @ DX)).sum(1)  # n
        g_w = 4.0 * (Pm @ DX)  # B,C
        # theta-theta
        H = (Z @ Z.T)
        H *= 2.0 * (Wth @ K @ Wth.T)
        M = Wth @ A.T
        H += 2.0 * M * M.T
        del M
        if use_h3:
            H += 2.0 * (Z @ DZ) * (Wth @ Wth.T)
        # theta-w  (n, B*C)
        Zp = Z @ Pm.T  # n,B
        WK = Wth @ K  # n,C
        Hw = 2.0 * Zp[:, :, None] * WK[:, None, :]
        Nn = Wth @ Bp.T  # n,B
        Hw += 2.0 * A[:, None, :] * Nn[:, :, None]
        ZDP = Z @ DP  # n,B
        if use_h3:
            Hw += 2.0 * Wth[:, None, :] * ZDP[:, :, None]
        Hw = Hw.reshape(n, B * C)
        # w-w (B*C)^2
        Pp = Pm @ Pm.T
        PDP = Pm @ DP
        # H1_ww = 2 kron(Pp, K); H2_ww[(b,c),(b',c')] = 2 Bp[b,c'] Bp[b',c]; H3_ww = 2 kron(PDP, I)
        Hww = 2.0 * torch.kron(Pp, K)
        Hww += 2.0 * torch.einsum("bk,dc->bcdk", Bp, Bp).reshape(B * C, B * C)
        if use_h3:
            Hww += 2.0 * torch.kron(PDP, torch.eye(C, device=dev, dtype=dtype))
        Hww = 0.5 * (Hww + Hww.T)
        Lw, dmp_w = _chol(Hww, damp)
        S = torch.cholesky_solve(Hw.T.contiguous(), Lw)  # (BC, n) = Hww^{-1} Hw^T
        Heff = H - Hw @ S
        gw_flat = g_w.reshape(-1, 1)
        geff = g_th - (Hw @ torch.cholesky_solve(gw_flat, Lw)).reshape(-1)
        del H, S
        Heff = 0.5 * (Heff + Heff.T)
        Lh, dmp_h = _chol(Heff, damp)
        Heff += dmp_h * Heff.diagonal().clamp(min=0).mean() * torch.eye(n, device=dev, dtype=dtype)
        # continuous Newton step in the quadratic model: d* = -1/2 Heff^{-1} geff
        dstar = -0.5 * torch.cholesky_solve(geff.reshape(-1, 1), Lh).reshape(-1)
        th_live = theta[r][bI, tI].to(dtype) + dstar
        model_cont = float(e0 ** 2 + geff @ dstar + dstar @ (Heff @ dstar))
        # GPTQ: act-order by diag(Heff) descending
        perm = torch.argsort(Heff.diagonal(), descending=True)
        Hp = Heff[perm][:, perm]
        del Heff
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hp))
        Hinv = 0.5 * (Hinv + Hinv.T)
        U = torch.linalg.cholesky(Hinv, upper=True)
        del Hinv
        x = th_live[perm].clone()
        q = torch.empty_like(x)
        for i in range(n):
            qi = torch.round(x[i] / h) * h
            q[i] = qi
            err = (x[i] - qi) / U[i, i]
            if i + 1 < n:
                x[i + 1:] -= err * U[i, i + 1:]
        delta = torch.empty_like(q)
        delta[perm] = q
        dq = delta - theta[r][bI, tI].to(dtype)
        Hfull = Hp.new_zeros(n, n)
        Hfull[perm[:, None], perm[None, :]] = Hp
        model_q = float(e0 ** 2 + geff @ dq + dq @ (Hfull @ dq))
        del Hfull
        comp = (x - th_live[perm]).abs()
        theta[r][bI, tI] = delta.to(theta.dtype)
        uq = core.decode(theta.to(dtype))
        Xq = torch.matmul(w.to(dtype).transpose(1, 2), core.pack(uq)).reshape(R * C, -1)
        e_act = float(torch.linalg.norm(Xq.T @ Xq - core.G64.to(dtype)))
        log(f"[gptq]   model(q) {1e3*math.sqrt(max(model_q,0)):.3f} actual(q, w fixed) {1e3*e_act:.3f} mHa; "
            f"|dq| max {float(dq.abs().max()):.4f} rms {float(dq.pow(2).mean().sqrt()):.4f} (h={h:.4f})")
        del Hp, U, Z, DZ, Hw
    log(f"[gptq] group {r}: live {n}, e2 {1e3*e0:.3f} -> model(cont) {1e3*math.sqrt(max(model_cont,0)):.3f} mHa damp w {dmp_w:.0e} h {dmp_h:.0e} ({time.time()-t0:.1f}s)")
    return theta, w


def refit_free(core, theta, w, frozen, iters=300, nonneg=True, log=None, tag=""):
    """L-BFGS on the free (unfrozen) angles and all weights; frozen angles keep their values."""
    from fit import E2Loss
    th_fixed = theta.detach().float()
    fz = frozen.float()
    th = th_fixed.clone().requires_grad_(True)
    q = (torch.sqrt(torch.clamp(w.detach().float(), min=0)) if nonneg else w.detach().float()).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([th, q], lr=1.0, max_iter=iters, history_size=30, tolerance_grad=1e-15,
                            tolerance_change=1e-20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        te = th * (1 - fz) + th_fixed * fz
        ww = q * q if nonneg else q
        X = core.xmat(core.pack(core.decode(te)), ww)
        loss = E2Loss.apply(X, core.G32)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        te = (th * (1 - fz) + th_fixed * fz).double()
        ww = (q * q if nonneg else q).double()
        X = core.xmat(core.pack(core.decode(te)), ww)
        e = float(torch.sqrt(E2Loss.apply(X, core.G64)))
    if log:
        log(f"[refit_free{tag}] e2 {1e3*e:.4f} mHa")
    return te, ww, e


def gptq_round(core, theta0, w0, brot=7, order=None, refit_iters=400, nonneg=True, log=print, amp_thr=1e-2):
    R = theta0.shape[0]
    theta = theta0.clone().double()
    w = w0.clone().double()
    frozen = torch.zeros(theta.shape, dtype=torch.bool, device=theta.device)
    order = list(range(R)) if order is None else order
    for k, r in enumerate(order):
        theta, w = group_round(core, theta, w, r, frozen, brot=brot, amp_thr=amp_thr, log=log)
        frozen[r] = True
        theta, w, e = refit_free(core, theta, w, frozen, iters=refit_iters, nonneg=nonneg, log=log, tag=f" after g{r}")
        torch.cuda.empty_cache()
    return theta, w, e
