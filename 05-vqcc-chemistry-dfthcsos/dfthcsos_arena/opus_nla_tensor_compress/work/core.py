# SPDX-License-Identifier: Apache-2.0
"""Research engine: analytic gradients for compact DF-THC + L-BFGS on products of spheres."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_CACHE_PATH", str(WS / ".cache" / "cuda"))
os.environ.setdefault("TORCH_HOME", str(WS / ".cache" / "torch"))

import numpy as np
import torch

torch.set_num_threads(1)
if os.name == "nt" and os.environ.get("NLA_PRIO", "1") == "1":
    # one CPU thread only feeds the GPU; keep it responsive on a busy machine (own process only)
    import ctypes
    _k = ctypes.windll.kernel32
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass(ctypes.c_void_p(_k.GetCurrentProcess()), 0x8000)

PROJECT = WS.parent.parent
REF_CACHE = PROJECT / "dfthcsos_arena/island_neon_real_femoco/femoco_ref_cache.npz"
EIGS = PROJECT / "dfthcsos_arena/island_neon_real_femoco/femoco_h2s_eigs.npz"
BASELINE = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
E_UPPER, ETA, N, P = -22140.27335, 113, 76, 2926
F64 = torch.float64


class Engine:
    """Residual, metrics and gradients. Heavy P x P algebra in `dt`, small spectral part in float64."""

    def __init__(self, dev: str = "cuda", dt=torch.float32):
        self.dev, self.dt = torch.device(dev), dt
        with np.load(REF_CACHE, allow_pickle=False) as d:
            G = np.array(d["H2_mat"])
            rows, cols, scale = np.array(d["rows"]), np.array(d["cols"]), np.array(d["scale_pair"])
            h1 = d["h1_thc"] - 0.5 * ETA * d["S"] + float(d["beta_1"]) * np.eye(N)
            self.const = E_UPPER - float(d["ecore"]) + ETA * float(d["beta_1"])
        self.G_np = G
        self.G = torch.tensor(G, dtype=dt, device=self.dev)
        self.rows = torch.tensor(rows, device=self.dev)
        self.cols = torch.tensor(cols, device=self.dev)
        self.scale = torch.tensor(scale, dtype=dt, device=self.dev)
        unp = np.zeros((N, N), dtype=np.int64)
        unp[rows, cols] = np.arange(P)
        unp[cols, rows] = np.arange(P)
        fac = np.where(np.eye(N) > 0, 1.0, 1.0 / math.sqrt(2.0))
        self.unp = torch.tensor(unp.ravel(), device=self.dev)
        self.fac = torch.tensor(fac.ravel(), dtype=dt, device=self.dev)
        self.h1_np = h1
        self.h1 = torch.tensor(h1, dtype=F64, device=self.dev)
        self.eye = torch.eye(N, dtype=F64, device=self.dev)

    # ---- two-body residual -------------------------------------------------------------
    def phi(self, Ua):
        return Ua.index_select(1, self.rows) * Ua.index_select(1, self.cols) * self.scale

    def err_fg(self, U, w, need_grad=True):
        """err2 = ||sum v v^T - G||_F^2 and Euclidean gradients w.r.t. unit rows U and w."""
        R, B, C = w.shape
        A = R * B
        U, w = U.to(self.dt), w.to(self.dt)
        Ua = U.reshape(A, N)
        Phi = self.phi(Ua).view(R, B, P)
        V = torch.bmm(w.transpose(1, 2), Phi).reshape(R * C, P)
        E = torch.addmm(self.G, V.T, V, beta=-1.0)
        err2 = torch.linalg.vecdot(E, E).sum(dtype=F64)
        if not need_grad:
            return err2, None, None
        VE = (V @ E).view(R, C, P)
        gw = 4.0 * torch.bmm(Phi, VE.transpose(1, 2))
        gphi = 4.0 * torch.bmm(w, VE).view(A, P)
        Q = gphi.index_select(1, self.unp).mul_(self.fac).view(A, N, N)
        gU = 2.0 * torch.bmm(Q, Ua.unsqueeze(2)).view(R, B, N)
        return err2, gU, gw

    # ---- one-body / LCU metrics --------------------------------------------------------
    def lam_parts(self, U, w, W, eps_w=0.0, eps_h=0.0):
        R, B, C = w.shape
        W = W.to(F64)
        Ua = U.reshape(R * B, N).to(F64)
        alpha = torch.bmm(w, W.to(w.dtype).unsqueeze(2)).reshape(R * B).to(F64)
        h = self.h1 - Ua.T @ (alpha.unsqueeze(1) * Ua)
        t = w.sum(1, dtype=F64)
        wB = W + t
        aB = torch.sqrt(wB * wB + eps_w * eps_w) if eps_w > 0 else wB.abs()
        aw = torch.sqrt(w * w + eps_w * eps_w) if eps_w > 0 else w.abs()
        L1 = aB + aw.sum(1, dtype=F64)
        pk = torch.cat([h.reshape(-1), 0.25 * (L1 * L1).sum().view(1), 0.5 * (W * W).sum().view(1)]).cpu().numpy()
        h = pk[:N * N].reshape(N, N)
        ev, Q = np.linalg.eigh(0.5 * (h + h.T))
        a = np.sqrt(ev * ev + eps_h * eps_h)
        lam1, lam2, hw2 = float(a.sum()), float(pk[-2]), float(pk[-1])
        return dict(Ua=Ua, w=w, W=W, alpha=alpha, ev=ev, Q=Q, a=a, wB=wB, aB=aB, aw=aw, L1=L1,
                    lam1=lam1, lam2=lam2, Lam=lam1 + lam2, egap=self.const + lam1 - float(ev.sum()) + hw2)

    def lam_grad(self, q, cL, cE):
        """Gradient of cL*Lambda + cE*E_gap."""
        w, dt = q["w"], q["w"].dtype
        R, B, C = w.shape
        Sg = (q["Q"] * (q["ev"] / np.maximum(q["a"], 1e-300))) @ q["Q"].T
        Pm = torch.tensor((cL + cE) * Sg - cE * np.eye(N), dtype=F64, device=self.dev)
        PU = q["Ua"] @ Pm
        dal = -(PU * q["Ua"]).sum(1).view(R, B)
        gU = (-2.0 * q["alpha"].unsqueeze(1) * PU).view(R, B, N)
        sB = q["wB"] / q["aB"].clamp_min(1e-300)
        half = 0.5 * cL * q["L1"]
        gw = (w / q["aw"].clamp_min(1e-30)).mul_(half.to(dt).unsqueeze(1)).add_((half * sB).to(dt).unsqueeze(1))
        gw.baddbmm_(dal.to(dt).unsqueeze(2), q["W"].to(dt).unsqueeze(1))
        gW = half * sB + torch.bmm(dal.to(dt).unsqueeze(1), w).squeeze(1).to(F64) + cE * q["W"]
        return gU, gw, gW

    def metrics(self, U, w, W):
        U = U.to(F64) / U.to(F64).norm(dim=2, keepdim=True)
        e2, _, _ = self.err_fg(U, w, need_grad=False)
        q = self.lam_parts(U, w, W)
        rad = q["egap"] * (2 * q["Lam"] - q["egap"])
        return dict(err=math.sqrt(float(e2)), lam1=q["lam1"], lam2=q["lam2"], Lam=q["Lam"], egap=q["egap"],
                    leff=math.sqrt(rad) if rad > 0 else float("nan"))


# ------------------------------------------------------------------------------------------
class LBFGS:
    """Limited-memory BFGS in compact form; S g and Y g are cached so each iteration needs few passes over S, Y."""

    def __init__(self, n, m=20, dev="cuda", dt=torch.float32):
        self.m, self.n = m, n
        self.M = torch.zeros((2 * m, n), dtype=dt, device=dev)       # rows 0..m-1: S, m..2m-1: Y
        self.SY = np.zeros((m, m))
        self.YY = np.zeros((m, m))
        self.order: list[int] = []
        self.gamma = None

    def reset(self):
        self.order, self.gamma = [], None

    def push(self, s, y):
        d = torch.stack([torch.dot(s, y), torch.dot(y, y), torch.dot(s, s)]).double().cpu().numpy()
        sy, yy, ss = float(d[0]), float(d[1]), float(d[2])
        if not (sy > 1e-10 * math.sqrt(max(ss, 1e-300) * max(yy, 1e-300))):
            return False
        i = self.order.pop(0) if len(self.order) == self.m else len(self.order)
        self.M[i].copy_(s)
        self.M[self.m + i].copy_(y)
        self.order.append(i)
        k = (self.M @ y).double().cpu().numpy()                      # S y, Y y
        self.SY[:, i] = k[:self.m]
        self.YY[:, i] = k[self.m:]
        self.YY[i, :] = k[self.m:]
        self.gamma = sy / yy
        return True

    def direction(self, g):
        """d = -H g with H the inverse BFGS matrix (only the upper triangle of S^T Y is needed)."""
        if not self.order:
            return -g
        o = np.array(self.order)
        k = (self.M @ g).double().cpu().numpy()
        p, q = k[:self.m][o], k[self.m:][o]
        SY, YY = self.SY[np.ix_(o, o)], self.YY[np.ix_(o, o)]
        Ru = np.triu(SY)
        gam = self.gamma
        Rp = np.linalg.solve(Ru, p)
        a = np.linalg.solve(Ru.T, np.diag(SY) * Rp + gam * (YY @ Rp) - gam * q)
        c = np.zeros(2 * self.m)
        c[o] = a
        c[self.m + o] = -gam * Rp
        return -(gam * g + torch.tensor(c, dtype=g.dtype, device=g.device) @ self.M)


def minimize(fun, x, maxit=1000, m=30, gtol=0.0, ftol=0.0, fwin=100, tmax=1e9, cb=None, cbevery=100, step0=None,
             c1=1e-4, c2=0.9, maxls=20):
    """fun(x) -> (float f, tensor g). Returns x, f, info."""
    opt = LBFGS(x.numel(), m, x.device, x.dtype)
    f, g = fun(x)
    nfev, t0, hist, resets = 1, time.time(), [f], 0
    why = "maxit"
    it = 0
    for it in range(1, maxit + 1):
        d = opt.direction(g)
        gd = float(torch.dot(g, d))
        if not (gd < 0) or not math.isfinite(gd):
            opt.reset()
            d = -g
            gd = float(torch.dot(g, d))
        t = 1.0
        if not opt.order:
            t = step0 if step0 else min(1.0, 1e-2 / max(math.sqrt(-gd), 1e-30))
        lo, hi, ok = 0.0, math.inf, False
        best = None
        for _ in range(maxls):
            xn = x + t * d
            fn, gn = fun(xn)
            nfev += 1
            if not math.isfinite(fn) or fn > f + c1 * t * gd:
                hi = t
            else:
                best = (xn, fn, gn, t)
                if float(torch.dot(gn, d)) < c2 * gd:
                    lo = t
                else:
                    ok = True
                    break
            t = 0.5 * (lo + hi) if hi < math.inf else 2.0 * lo
        if best is None:
            if not opt.order or resets > 3:
                why = "linesearch"
                break
            opt.reset()
            resets += 1
            continue
        xn, fn, gn, t = best
        opt.push(xn - x, gn - g)
        x, f, g = xn, fn, gn
        hist.append(f)
        if cb is not None and it % cbevery == 0:
            if cb(it, x, f, g, time.time() - t0):
                why = "callback"
                break
        if gtol > 0 and float(g.norm()) < gtol:
            why = "gtol"
            break
        if ftol > 0 and len(hist) > fwin and hist[-fwin - 1] - f < ftol * max(1e-30, abs(f)):
            why = "ftol"
            break
        if time.time() - t0 > tmax:
            why = "time"
            break
    return x, f, dict(it=it, nfev=nfev, time=time.time() - t0, why=why)


# ------------------------------------------------------------------------------------------
class Packer:
    def __init__(self, R, B, C, with_W=True):
        self.R, self.B, self.C, self.with_W = R, B, C, with_W
        self.nu, self.nw, self.nW = R * B * N, R * B * C, R * C if with_W else 0
        self.n = self.nu + self.nw + self.nW

    def pack(self, U, w, W=None):
        parts = [U.reshape(-1), w.reshape(-1)] + ([W.reshape(-1)] if self.with_W else [])
        return torch.cat(parts)

    def unpack(self, x):
        U = x[: self.nu].view(self.R, self.B, N)
        w = x[self.nu: self.nu + self.nw].view(self.R, self.B, self.C)
        W = x[self.nu + self.nw:].view(self.R, self.C) if self.with_W else None
        return U, w, W


def tangent(U, nrm, gU):
    """Riemannian gradient on the sphere for the retraction u = z/||z||."""
    return (gU - (gU * U).sum(2, keepdim=True) * U) / nrm


def save(path, U, w, W, **meta):
    U = U.detach().to(F64).cpu().numpy() if torch.is_tensor(U) else np.asarray(U, dtype=np.float64)
    U = U / np.linalg.norm(U, axis=2, keepdims=True)
    w = w.detach().to(F64).cpu().numpy() if torch.is_tensor(w) else np.asarray(w, dtype=np.float64)
    W = W.detach().to(F64).cpu().numpy() if torch.is_tensor(W) else np.asarray(W, dtype=np.float64)
    np.savez(path, U=U, w=w, W=W, **meta)


def load(path, dev="cuda", dt=torch.float32):
    with np.load(path, allow_pickle=False) as d:
        if "w" in d.files:
            U, w, W = d["U"], d["w"], d["W"]
        else:
            U = np.array(d["U"], dtype=np.float64)
            w = np.array(d["W"], dtype=np.float64)
            W = np.array(d["H2_I"], dtype=np.float64) - w.sum(1)
            U = U / np.linalg.norm(U, axis=2, keepdims=True)
    return tuple(torch.tensor(np.asarray(a), dtype=dt, device=dev) for a in (U, w, W))
