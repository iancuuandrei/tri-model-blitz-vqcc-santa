# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Continuous positive-cone DF-THC fit of the raw FCIDUMP two-body target.

    X_rc = sum_b w_bc u_b u_b^T,  w = q^2 >= 0,  minimize ||sum_rc x_rc x_rc^T - G||_F

Schedule: seeded localized initialization of an over-complete shape, L-BFGS, then
priced fades (penalty mu * mask * w^2 on the least useful vectors / copies chosen by exact
leave-one-out damage) and excisions down to the requested (R, B, C), then a long polish.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from common import I_IDX, J_IDX, N, P, SCALE
from fit import E2Loss


def seed_init(ref, R, B, C, seed, log=print):
    """Localized seeds u = e_p +- e_q (+ noise) drawn by pair strength; w by ridge fit to the
    leading eigen-directions of G, split round-robin over the groups."""
    rng = np.random.default_rng(seed)
    G = ref["G"]
    t0 = time.time()
    lam, vec = np.linalg.eigh(G)
    order = np.argsort(-lam)[: R * C]
    lam, vec = lam[order], vec[:, order]
    log(f"[init] eigh done {time.time()-t0:.1f}s, top eig {lam[0]:.4f}, R*C-th {lam[-1]:.3e}")
    diagG = np.maximum(np.diag(G), 0.0)
    off = np.where(I_IDX != J_IDX)[0]
    strength = diagG[off] ** 0.58
    nsel = R * (B - N)
    ids = rng.choice(off, size=nsel, replace=nsel > len(off), p=strength / strength.sum())
    eye = np.eye(N)
    u = np.zeros((R, B, N))
    u[:, :N] = eye
    sgn = rng.choice([-1.0, 1.0], size=(nsel, 1))
    pairs = eye[I_IDX[ids]] + sgn * eye[J_IDX[ids]]
    u[:, N:] = pairs.reshape(R, B - N, N)
    u += rng.normal(size=u.shape) * 0.05
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    z = u[:, :, I_IDX] * u[:, :, J_IDX] * SCALE  # R,B,P
    y = (vec * np.sqrt(np.maximum(lam, 0))).T  # RC,P
    # PSD-friendly sign: make each eigen-direction's trace positive
    tr = y[:, I_IDX == J_IDX].sum(1)
    y *= np.where(tr < 0, -1.0, 1.0)[:, None]
    y = y.reshape(C, R, P).transpose(1, 0, 2)  # R,C,P (round robin)
    w = np.zeros((R, B, C))
    for r in range(R):
        A = z[r] @ z[r].T + 0.005 * np.eye(B)
        w[r] = np.linalg.solve(A, z[r] @ y[r].T)
    w = np.maximum(w, 1e-4)
    return u, w


def cholesky_cone_init(ref, R, B, C, seed, log=print, procrustes_iters=10):
    """Pivoted Cholesky of G (R*C columns) -> R groups of C factor matrices clustered by orbital
    profile -> per-group orthogonal (Procrustes) rotation towards the PSD cone -> the leading
    eigenvectors of the PSD-projected copies seed the B directions of each group."""
    from scipy.fft import dct
    rng = np.random.default_rng(seed)
    G = ref["G"]
    K = R * C
    t0 = time.time()
    diag = np.diag(G).copy()
    L = np.zeros((P, K))
    for k in range(K):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        col = G[:, p] - L[:, :k] @ L[p, :k]
        col /= math.sqrt(dp)
        L[:, k] = col
        diag = np.maximum(diag - col * col, 0.0)
    chol_err = float(np.linalg.norm(G - L @ L.T))
    mats = np.zeros((K, N, N))
    mats[:, I_IDX, J_IDX] = (L / SCALE[:, None]).T
    mats = mats + mats.transpose(0, 2, 1) - np.einsum("kii->ki", mats)[:, None, :] * np.eye(N)[None]
    tr = np.einsum("kii->k", mats)
    sg = np.where(tr < 0, -1.0, 1.0)
    mats *= sg[:, None, None]
    L *= sg[None, :]
    trabs = np.abs(tr)
    prof = (mats * mats).sum(2)
    prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
    kn = np.linalg.norm(L, axis=0)
    ordk = np.argsort(-kn)
    seeds = [int(ordk[0])]
    cents = [prof[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ordk[: min(K, R * 12)]
        sims = prof[pool] @ np.asarray(cents).T
        ms = sims.max(1)
        ms[np.isin(pool, seeds)] = 2.0
        nxt = int(pool[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(prof[nxt].copy())
    cents = np.asarray(cents)
    for _ in range(12):
        sim = prof @ cents.T
        groups = [[] for _ in range(R)]
        for kk in ordk:
            for g in np.argsort(-sim[kk]):
                if len(groups[g]) < C:
                    groups[g].append(int(kk))
                    break
        for g in range(R):
            cv = prof[groups[g]].mean(0)
            cents[g] = cv / max(np.linalg.norm(cv), 1e-12)
    U = np.zeros((R, B, N))
    Wt = np.zeros((R, B, C))
    targets = np.zeros((R, C, P))

    def unpackK(Xp):
        m = np.zeros((Xp.shape[0], N, N))
        m[:, I_IDX, J_IDX] = Xp / SCALE[None, :]
        return m + m.transpose(0, 2, 1) - np.einsum("kii->ki", m)[:, None, :] * np.eye(N)[None]

    for r in range(R):
        Xg = L[:, groups[r]].T  # C,P
        tg = trabs[groups[r]] / max(np.linalg.norm(trabs[groups[r]]), 1e-12)
        e0 = np.zeros(C); e0[0] = 1.0
        v = tg - e0
        Hh = np.eye(C) - 2.0 * np.outer(v, v) / max(v @ v, 1e-24) if np.linalg.norm(v) > 1e-12 else np.eye(C)
        Xr = dct(Hh @ Xg, type=2, norm="ortho", axis=0)
        for _ in range(procrustes_iters):
            ev, evec = np.linalg.eigh(unpackK(Xr))
            mp = np.einsum("kij,kj,klj->kil", evec, np.maximum(ev, 0), evec)
            Xp = mp[:, I_IDX, J_IDX] * SCALE[None, :]
            Us, _, Vt = np.linalg.svd(Xp @ Xg.T, full_matrices=False)
            Xr = (Us @ Vt) @ Xg
        ev, evec = np.linalg.eigh(unpackK(Xr))
        evp = np.maximum(ev, 0)
        mp = np.einsum("kij,kj,klj->kil", evec, evp, evec)
        targets[r] = mp[:, I_IDX, J_IDX] * SCALE[None, :]
        cands = sorted(((float(evp[c, j]), evec[c, :, j]) for c in range(C) for j in range(N) if evp[c, j] > 1e-5),
                       key=lambda z: -z[0])
        chosen = []
        for _, vec in cands:
            if all(abs(float(vec @ x)) < 0.96 for x in chosen):
                chosen.append(vec)
                if len(chosen) == B:
                    break
        gp = prof[groups[r]].sum(0)
        while len(chosen) < B:
            vv = rng.standard_normal(N) * np.sqrt(gp + 0.05)
            chosen.append(vv / np.linalg.norm(vv))
        U[r] = np.asarray(chosen)
        Wt[r] = np.maximum(np.einsum("bp,cpq,bq->bc", U[r], mp, U[r], optimize=True), 1e-4)
    floor = float(np.linalg.norm(G - targets.reshape(K, P).T @ targets.reshape(K, P)))
    log(f"[init] pivoted Cholesky err {1e3*chol_err:.2f} mHa, PSD-cone targets {1e3*floor:.1f} mHa ({time.time()-t0:.1f}s)")
    return U, Wt, targets


def fit_targets(core, U, Wt, targets, steps=600, log=print):
    """Adam fit of (u, w>=0) to the PSD-projected per-copy targets, then a global scale."""
    dev = core.dev
    Tt = torch.tensor(targets, dtype=torch.float32, device=dev)
    a = torch.tensor(U, dtype=torch.float32, device=dev, requires_grad=True)
    q = torch.tensor(np.sqrt(Wt), dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([a, q], lr=0.05)
    for it in range(steps):
        opt.zero_grad()
        u = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        X = torch.matmul((q * q).transpose(1, 2), core.pack(u))
        loss = ((X - Tt) ** 2).sum()
        loss.backward()
        opt.step()
        if it in (250, 450):
            for g in opt.param_groups:
                g["lr"] *= 0.35
    U = (a / a.norm(dim=-1, keepdim=True)).detach().double().cpu().numpy()
    W = (q * q).detach().double().cpu().numpy()
    with torch.no_grad():
        X = core.xmat(core.pack(torch.tensor(U, device=dev)), torch.tensor(W, device=dev))
        G = core.G64
        num = float(((X.T @ G) * X.T).sum())
        den = float(((X.T @ X) ** 2).sum())
    W *= math.sqrt(max(num / max(den, 1e-30), 1e-6))
    return U, W


class ConeModel(torch.nn.Module):
    """u = a/|a|, w = q^2.  Parameters are stored divided by diagonal Gauss-Newton scales
    (refreshed by ``rescale``) so that L-BFGS sees a well-conditioned problem."""

    def __init__(self, core, u, w):
        super().__init__()
        self.core = core
        a = torch.as_tensor(np.ascontiguousarray(u), dtype=torch.float32, device=core.dev)
        q = torch.sqrt(torch.clamp(torch.as_tensor(np.ascontiguousarray(w), dtype=torch.float32, device=core.dev), min=0))
        self.shape_a, self.shape_q = tuple(a.shape), tuple(q.shape)
        self.na = a.numel()
        self.sa = torch.ones(a.shape[:-1] + (1,), device=core.dev)
        self.sq = torch.ones_like(q)
        # one flat contiguous parameter (L-BFGS needs contiguous grads)
        self.z = torch.nn.Parameter(torch.cat([a.reshape(-1), q.reshape(-1)]).contiguous())

    @property
    def a_s(self):
        return self.z[:self.na].view(self.shape_a)

    @property
    def q_s(self):
        return self.z[self.na:].view(self.shape_q)

    @property
    def a(self):
        return self.a_s * self.sa

    @property
    def q(self):
        return self.q_s * self.sq

    def rescale(self, eps=0.006):
        with torch.no_grad():
            a, q = self.a.detach(), self.q.detach()
            u = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            w = q * q
            R, B, C = w.shape
            Pk = self.core.pack(u)
            X = torch.matmul(w.transpose(1, 2), Pk)  # R,C,P
            gram = torch.matmul(X, X.transpose(1, 2))  # R,C,C (within group)
            mu = ((w @ gram) * w).sum(-1, keepdim=True).clamp(min=0)  # R,B,1
            hv = 2 * mu
            hv = hv + eps * hv.mean().clamp(min=1e-12)
            sa = a.norm(dim=-1, keepdim=True) / hv.sqrt()
            px = torch.matmul(Pk, X.transpose(1, 2))  # R,B,C  (p_b . x_c)
            xx = torch.diagonal(gram, dim1=1, dim2=2).unsqueeze(1)  # R,1,C
            hq = 4 * w * (xx + px * px)
            hq = hq + eps * hq.mean().clamp(min=1e-12)
            sq = 1.0 / hq.sqrt()
            self.sa, self.sq = sa, sq
            self.z.data = torch.cat([(a / sa).reshape(-1), (q / sq).reshape(-1)]).contiguous()

    def uw(self):
        a = self.a
        u = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        q = self.q
        return u, q * q

    def X(self):
        u, w = self.uw()
        return self.core.xmat(self.core.pack(u), w)

    def e2sq(self):
        return E2Loss.apply(self.X(), self.core.G32)

    def export(self):
        u, w = self.uw()
        return u.detach().double().cpu().numpy(), w.detach().double().cpu().numpy()

    def export_raw(self):
        """Unnormalized a and q (float32 values) for exact resumption."""
        return self.a.detach().cpu().numpy().copy(), self.q.detach().cpu().numpy().copy()

    @classmethod
    def from_raw(cls, core, a, q):
        m = cls(core, np.ones_like(a), np.ones_like(q))
        at = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=core.dev)
        qt = torch.as_tensor(np.ascontiguousarray(q), dtype=torch.float32, device=core.dev)
        m.sa = torch.ones(at.shape[:-1] + (1,), device=core.dev)
        m.sq = torch.ones_like(qt)
        m.z.data = torch.cat([at.reshape(-1), qt.reshape(-1)]).contiguous()
        return m


def e2_exact_np(core, u, w):
    with torch.no_grad():
        ut = torch.as_tensor(u, device=core.dev, dtype=torch.float64)
        wt = torch.as_tensor(w, device=core.dev, dtype=torch.float64)
        X = core.xmat(core.pack(ut / ut.norm(dim=-1, keepdim=True)), wt)
        return float(torch.sqrt(E2Loss.apply(X, core.G64)))


def run_lbfgs(model, loss_fn, iters, history=20, chunk=500, log=print, tag=""):
    """L-BFGS in chunks (fresh history each chunk keeps it robust); returns last e2."""
    done = 0
    t0 = time.time()
    while done < iters:
        n = min(chunk, iters - done)
        if hasattr(model, "rescale"):
            model.rescale()
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=n, history_size=history,
                                tolerance_grad=1e-15, tolerance_change=1e-20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = loss_fn()
            l.backward()
            return l

        opt.step(closure)
        done += n
        with torch.no_grad():
            e = math.sqrt(float(model.e2sq()))
        log(f"[lbfgs{tag}] {done}/{iters} e2 {1e3*e:.4f} mHa ({time.time()-t0:.0f}s)")
    return e


def drop_masks(core, u, w, B_next, C_next):
    """Exact leave-one-out damage (first+second order in the excised term) per vector / copy."""
    with torch.no_grad():
        ut = torch.as_tensor(u, device=core.dev, dtype=torch.float64)
        wt = torch.as_tensor(w, device=core.dev, dtype=torch.float64)
        R, B, C = w.shape
        Pk = core.pack(ut)  # R,B,P
        X = torch.matmul(wt.transpose(1, 2), Pk)  # R,C,P
        Xf = X.reshape(R * C, -1)
        E = core.G64 - Xf.T @ Xf
        XE = Xf @ E
        imp_c = (2.0 * (XE * Xf).sum(1) + (Xf * Xf).sum(1) ** 2).reshape(R, C)
        drop_c = torch.zeros(R, C, dtype=torch.bool, device=core.dev)
        if C > C_next:
            for r in range(R):
                drop_c[r, torch.argsort(imp_c[r])[: C - C_next]] = True
        drop_b = torch.zeros(R, B, dtype=torch.bool, device=core.dev)
        if B > B_next:
            Pf = Pk.reshape(R * B, -1)
            EP = (Pf @ E).reshape(R, B, -1)
            for r in range(R):
                Y = wt[r] @ X[r]
                s = (wt[r] * wt[r]).sum(1)
                py = (Pk[r] * Y).sum(1)
                yy = (Y * Y).sum(1)
                e_py = (EP[r] * Y).sum(1)
                e_pp = (EP[r] * Pk[r]).sum(1)
                imp_b = 4.0 * e_py - 2.0 * s * e_pp + 2.0 * yy + 2.0 * py ** 2 - 4.0 * s * py + s ** 2
                drop_b[r, torch.argsort(imp_b)[: B - B_next]] = True
        return drop_b.cpu().numpy(), drop_c.cpu().numpy()


def fade_and_cut(core, u, w, B_next, C_next, each=150, mus=(1e-4, 1e-3, 1.2e-2, 0.14, 1.0), log=print):
    db, dc = drop_masks(core, u, w, B_next, C_next)
    mask = torch.as_tensor((db[:, :, None] | dc[:, None, :]).astype(np.float32), device=core.dev)
    m = ConeModel(core, u, w)
    for mu in mus:
        def f():
            _, ww = m.uw()
            return 0.25 * m.e2sq() + 0.25 * mu * (mask * ww * ww).sum()
        run_lbfgs(m, f, each, chunk=each, log=log, tag=f" fade mu={mu:g}")
    u, w = m.export()
    u = np.stack([ur[~mb] for ur, mb in zip(u, db)])
    w = np.stack([wr[~mb][:, ~mc] for wr, mb, mc in zip(w, db, dc)])
    log(f"[cut] -> {w.shape} e2 {1e3*e2_exact_np(core, u, w):.4f} mHa")
    return u, w


def train_continuous(core, ref, R=9, B=127, C=45, seed=20261226, schedule=None, log=print, init="cholesky",
                     ckpt=None, chunk=500):
    """Seeded, resumable schedule.  The checkpoint (raw a, q, stage, iterations done) is written
    after every L-BFGS chunk; L-BFGS restarts its history at every chunk anyway, so a resumed run
    follows the same trajectory as an uninterrupted one."""
    import os
    torch.manual_seed(seed)
    if schedule is None:
        schedule = [(186, 56, 5000), (155, 52, 2500), (139, 50, 2500), (127, 48, 5000), (127, 45, 8000)]
    st = None
    if ckpt is not None and os.path.exists(ckpt):
        with np.load(ckpt) as f:
            st = dict(a=f["a"], q=f["q"], stage=int(f["stage"]), done=int(f["done"]))
        log(f"[cont] resume stage {st['stage']} done {st['done']} shape {st['q'].shape}")
    if st is None:
        B0, C0, _ = schedule[0]
        if init == "cholesky":
            U0, W0, targets = cholesky_cone_init(ref, R, B0, C0, seed, log=log)
            u, w = fit_targets(core, U0, W0, targets, log=log)
        else:
            u, w = seed_init(ref, R, B0, C0, seed, log=log)
        m = ConeModel(core, u, w)
        a, q = m.export_raw()
        st = dict(a=a, q=q, stage=0, done=0)
        log(f"[cont] init {w.shape} e2 {1e3*e2_exact_np(core, u, w):.3f} mHa")
    for si in range(st["stage"], len(schedule)):
        Bn, Cn, its = schedule[si]
        a, q, done = st["a"], st["q"], st["done"] if si == st["stage"] else 0
        if done == 0 and tuple(q.shape[1:]) != (Bn, Cn):
            m = ConeModel.from_raw(core, a, q)
            u, w = m.export()
            u, w = fade_and_cut(core, u, w, Bn, Cn, log=log)
            m = ConeModel(core, u, w)
            a, q = m.export_raw()
        m = ConeModel.from_raw(core, a, q)
        while done < its:
            n = min(chunk, its - done)
            run_lbfgs(m, lambda: 0.25 * m.e2sq(), n, chunk=n, log=log, tag=f" {Bn}x{Cn} @{done + n}/{its}")
            done += n
            a, q = m.export_raw()
            if ckpt is not None:
                np.savez(ckpt + ".tmp.npz", a=a, q=q, stage=si, done=done)
                os.replace(ckpt + ".tmp.npz", ckpt)
        st = dict(a=a, q=q, stage=si + 1, done=0)
        if ckpt is not None:
            np.savez(ckpt + ".tmp.npz", a=a, q=q, stage=si + 1, done=0)
            os.replace(ckpt + ".tmp.npz", ckpt)
    m = ConeModel.from_raw(core, st["a"], st["q"])
    return m.export()
