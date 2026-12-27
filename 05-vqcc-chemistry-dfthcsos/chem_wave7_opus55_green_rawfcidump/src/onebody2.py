# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Vectorized exact local search (+ iterated perturbation) for the one-body words (error_1).

error_1^2 = ||H||^2, H = sum_j lam_{pi(j)} v_j v_j^T - h1'.  Moving word (j,t) to m changes row j
on its circle v' = a + b cos x_m + c sin x_m and changes error_1^2 by
    2 lam (v'Hv' - vHv) + 2 lam^2 (1 - (v.v')^2)
(exact for unit rows).  All (j, t, m) are scored at once; screened candidates are re-scored and
applied sequentially; the Hungarian assignment is refreshed between passes.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import N
from core import encode, factor_index, theta_to_words


def circle_np(theta, fidx):
    """theta (n,T) -> u (n,N), Bc, Cc (n,T,N)."""
    n, T = theta.shape
    L = fidx.shape[1]
    cs = np.concatenate([np.cos(theta), np.sin(theta), np.ones((n, 1))], 1)
    f = cs[:, fidx]  # n,N,L
    u = f.prod(-1)
    pre = np.cumprod(np.concatenate([np.ones_like(f[..., :1]), f[..., :-1]], -1), -1)
    suf = np.cumprod(np.concatenate([f[..., 1:], np.ones_like(f[..., :1])], -1)[..., ::-1], -1)[..., ::-1]
    loo = pre * suf
    Bc = np.zeros((n, T + 1, N))
    Cc = np.zeros((n, T + 1, N))
    kk = np.broadcast_to(np.arange(N)[:, None], (N, L))
    isc = fidx < T
    iss = (fidx >= T) & (fidx < 2 * T)
    ac = np.where(isc, fidx, T)
    asn = np.where(iss, fidx - T, T)
    for i in range(n):
        np.add.at(Bc[i], (ac, kk), loo[i] * isc)
        np.add.at(Cc[i], (asn, kk), loo[i] * iss)
    return u, Bc[:, :T], Cc[:, :T]


class OneBody:
    def __init__(self, edges, h1p, words=None, brot=7):
        self.edges = np.asarray(edges)
        self.fidx = factor_index(self.edges)
        self.Q = 1 << (brot - 1)
        self.h = np.pi / self.Q
        ang = self.h * np.arange(2 * self.Q)
        self.cc, self.ss = np.cos(ang), np.sin(ang)
        self.set_h1p(h1p)
        if words is None:
            words = theta_to_words(encode(self.vecs.T, self.edges), brot)
        self.words = np.array(words, dtype=np.int64)
        self.refresh()

    def set_h1p(self, h1p):
        self.h1p = np.asarray(h1p, dtype=np.float64)
        self.lam, self.vecs = np.linalg.eigh(self.h1p)

    def rows(self):
        u, _, _ = circle_np(self.words * self.h, self.fidx)
        return u

    def refresh(self):
        V = self.rows()
        ov = np.abs(V @ self.vecs)
        qi, ii = linear_sum_assignment(-ov)
        ml = np.empty(N)
        ml[qi] = self.lam[ii]
        self.ml = ml
        self.V = V
        self.H = (V.T * ml) @ V - self.h1p
        self.e1 = float(np.linalg.norm(self.H))
        return self.e1

    def score_all(self):
        th = self.words * self.h
        u, Bc, Cc = circle_np(th, self.fidx)
        ct, st = np.cos(th)[..., None], np.sin(th)[..., None]
        A = u[:, None, :] - Bc * ct - Cc * st  # n,T,N
        H = self.H
        HA, HB, HC = A @ H, Bc @ H, Cc @ H
        aHa = (A * HA).sum(-1)[..., None]
        bHb = (Bc * HB).sum(-1)[..., None]
        cHc = (Cc * HC).sum(-1)[..., None]
        aHb = (A * HB).sum(-1)[..., None]
        aHc = (A * HC).sum(-1)[..., None]
        bHc = (Bc * HC).sum(-1)[..., None]
        av = (A * u[:, None, :]).sum(-1)[..., None]
        bv = (Bc * u[:, None, :]).sum(-1)[..., None]
        cv = (Cc * u[:, None, :]).sum(-1)[..., None]
        cm, sm = self.cc[None, None, :], self.ss[None, None, :]
        vHv_new = aHa + cm * cm * bHb + sm * sm * cHc + 2 * cm * aHb + 2 * sm * aHc + 2 * cm * sm * bHc
        vHv_old = np.einsum("jp,pq,jq->j", u, H, u)[:, None, None]
        dot = av + cm * bv + sm * cv
        lam = self.ml[:, None, None]
        d = 2 * lam * (vHv_new - vHv_old) + 2 * lam * lam * (1 - dot * dot)
        return d  # n,T,M

    def apply(self, j, t, m):
        th = self.words[j] * self.h
        u, Bc, Cc = circle_np(th[None], self.fidx)
        u, b, c = u[0], Bc[0, t], Cc[0, t]
        a = u - b * np.cos(th[t]) - c * np.sin(th[t])
        vn = a + b * self.cc[m] + c * self.ss[m]
        lj = self.ml[j]
        d = 2 * lj * (vn @ self.H @ vn - u @ self.H @ u) + 2 * lj * lj * (1 - (u @ vn) ** 2)
        if d < -1e-15:
            self.H += lj * (np.outer(vn, vn) - np.outer(u, u))
            self.words[j, t] = m
            return d
        return 0.0

    def descend(self, passes=50, K=600, log=None, tag=""):
        for p in range(passes):
            d = self.score_all()
            vm = d.min(2)
            im = d.argmin(2)
            flat = np.argsort(vm, axis=None)[:K]
            acc = 0
            for f in flat:
                j, t = divmod(int(f), vm.shape[1])
                if vm[j, t] >= -1e-15:
                    break
                if self.apply(j, t, int(im[j, t])) < 0:
                    acc += 1
            e = self.refresh()
            if log and (p % 5 == 0 or acc == 0):
                log(f"[onebody{tag}] pass {p} moves {acc} e1 {1e3*e:.4f} mHa")
            if acc == 0:
                break
        return self.e1

    def ils(self, rounds=30, kick=40, seed=0, passes=30, log=None):
        """Iterated local search: random +-1/+-2 kicks on live words, re-descend, keep if better."""
        rng = np.random.default_rng(seed)
        self.descend(passes, log=log, tag=" init")
        best_w, best_e = self.words.copy(), self.e1
        for r in range(rounds):
            self.words = best_w.copy()
            self.refresh()
            js = rng.integers(0, N, kick)
            ts = rng.integers(0, N - 1, kick)
            for j, t in zip(js, ts):
                self.words[j, t] = (self.words[j, t] + rng.choice([-2, -1, 1, 2])) % (2 * self.Q)
            self.refresh()
            e = self.descend(passes)
            if e < best_e:
                best_w, best_e = self.words.copy(), e
            if log:
                log(f"[onebody ils] round {r} e1 {1e3*e:.4f} best {1e3*best_e:.4f} mHa")
        self.words = best_w
        self.refresh()
        return self.e1


def anneal_onebody(edges, h1p, brot=7, stages=20, iters=200, mu0=1e-3, mu_mult=1.8, device="cuda", log=None, theta0=None):
    """Continuous rows on the sphere minimizing error_1^2 + mu * sum a^2 sin^2(pi theta/h) (h/pi)^2.

    Near-degenerate eigenspaces of h1' are (almost) free rotations for error_1, so the periodic
    penalty can pull the rows onto the 7-bit grid there at little error_1 cost."""
    import math
    import torch
    from core import factor_index
    dev = torch.device(device)
    h = math.pi / (1 << (brot - 1))
    fidx = torch.tensor(factor_index(edges), device=dev)
    hp = torch.tensor(h1p, device=dev, dtype=torch.float64)
    lam, vecs = torch.linalg.eigh(hp)
    if theta0 is None:
        theta0 = encode(vecs.T.cpu().numpy(), edges)
    th = torch.tensor(theta0, device=dev, dtype=torch.float64, requires_grad=True)

    def decode(t):
        one = torch.ones(t.shape[0], 1, device=dev, dtype=t.dtype)
        cs = torch.cat([torch.cos(t), torch.sin(t), one], 1)
        return cs[:, fidx].prod(-1)

    def assign(V):
        ov = (V @ vecs).abs().detach().cpu().numpy()
        qi, ii = linear_sum_assignment(-ov)
        a = np.empty(N, dtype=np.int64)
        a[qi] = ii
        return torch.tensor(a, device=dev)

    mu = mu0
    for st in range(stages):
        with torch.no_grad():
            V = decode(th)
            asg = assign(V)
            # incoming amplitude per angle (lever arm)
            v = torch.zeros(N, N, device=dev, dtype=torch.float64)
            v[:, 0] = 1.0
            amp = torch.zeros_like(th)
            for t, (p, c) in enumerate(edges):
                amp[:, t] = v[:, p].abs()
                co, si = torch.cos(th[:, t]), torch.sin(th[:, t])
                pv, cv = v[:, p].clone(), v[:, c].clone()
                v[:, p] = co * pv - si * cv
                v[:, c] = si * pv + co * cv
            a2 = amp * amp
        opt = torch.optim.LBFGS([th], lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-14,
                                tolerance_change=1e-18, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            V = decode(th)
            Hm = (V.T * lam[asg]) @ V - hp
            pen = (a2 * torch.sin(math.pi * th / h) ** 2).sum() * (h / math.pi) ** 2
            loss = (Hm * Hm).sum() + mu * pen
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            V = decode(th)
            Hm = (V.T * lam[asg]) @ V - hp
            e_c = float(torch.linalg.norm(Hm))
            thq = torch.round(th / h) * h
            Vq = decode(thq)
            Hq = (Vq.T * lam[assign(Vq)]) @ Vq - hp
            e_q = float(torch.linalg.norm(Hq))
            dist = (torch.remainder(th + h / 2, h) - h / 2) / h
            rms = float(torch.sqrt((dist[amp > 1e-3] ** 2).mean()))
        if log:
            log(f"[ob-anneal] stage {st} mu {mu:.3g} e1 cont {1e3*e_c:.3f} rounded {1e3*e_q:.3f} mHa rms dist/h {rms:.3f}")
        mu *= mu_mult
    with torch.no_grad():
        words = np.mod(np.rint(th.detach().cpu().numpy() / h).astype(np.int64), 2 * (1 << (brot - 1)))
    return words


_SA = None


def _sa_lib():
    global _SA
    if _SA is None:
        import ctypes
        import os
        import subprocess
        from pathlib import Path
        here = Path(__file__).resolve().parent
        dll, src = here / "sa1b.dll", here / "sa1b.cc"
        if not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
            subprocess.check_call([os.environ.get("CXX", "g++"), "-O3", "-march=native", "-ffast-math",
                                   "-fno-finite-math-only", "-shared", "-static", "-o", str(dll), str(src)])
        _SA = ctypes.CDLL(str(dll))
        f = _SA.sa_onebody
        f.restype = ctypes.c_double
        ip = ctypes.POINTER(ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, dp, dp, ip,
                      ctypes.c_longlong, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                      ctypes.c_ulonglong, ctypes.c_double]
    return _SA


def clusters_from_gaps(ob, gap=3e-3):
    """Row -> cluster id, clustering the matched eigenvalues with consecutive gaps < gap."""
    order = np.argsort(ob.ml)
    cl = np.zeros(N, dtype=np.int32)
    c = 0
    for i in range(1, N):
        if ob.ml[order[i]] - ob.ml[order[i - 1]] > gap:
            c += 1
        cl[order[i]] = c
    return cl


def sa_onebody(ob: OneBody, nsteps=2_000_000, T0=1e-6, T1=1e-9, pair_frac=0.3, max_step=2, seed=1, gap=3e-3):
    import ctypes
    lib = _sa_lib()
    ob.refresh()
    words = np.ascontiguousarray(ob.words.astype(np.int32))
    best = np.zeros_like(words)
    H = np.ascontiguousarray(ob.H.copy())
    lam = np.ascontiguousarray(ob.ml.astype(np.float64))
    cl = np.ascontiguousarray(clusters_from_gaps(ob, gap))
    fidx = np.ascontiguousarray(ob.fidx.astype(np.int32))
    ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    brot = int(round(np.log2(ob.Q))) + 1
    lib.sa_onebody(N, N - 1, fidx.shape[1], brot, ip(fidx), ip(words), ip(best), dp(H), dp(lam), ip(cl),
                   nsteps, T0, T1, pair_frac, max_step, seed, float(ob.e1 ** 2))
    ob.words = best.astype(np.int64)
    return ob.refresh()


def coadapt_offsets(ob: OneBody, h, X, W0, const, target_gap, iters=200, mu_g=1e3, mu_p=1e-3, device="cuda",
                    log=None, rounds=3):
    """Given fixed quantized one-body rows, move the offsets W to reduce error_1 (exact formula with
    the current Hungarian assignment) while holding the SOS gap at target and penalizing positive
    spectrum.  Returns new W (numpy)."""
    import torch
    dev = torch.device(device)
    V = torch.tensor(ob.rows(), device=dev, dtype=torch.float64)
    ht = torch.tensor(h, device=dev, dtype=torch.float64)
    Xt = torch.tensor(X, device=dev, dtype=torch.float64)
    W = torch.tensor(W0, device=dev, dtype=torch.float64, requires_grad=True)
    for rnd in range(rounds):
        with torch.no_grad():
            h1p = ht - torch.einsum("rc,rcpq->pq", W, Xt)
            lam, vecs = torch.linalg.eigh(0.5 * (h1p + h1p.T))
            ov = (V @ vecs).abs().cpu().numpy()
            qi, ii = linear_sum_assignment(-ov)
            asg = np.empty(N, dtype=np.int64)
            asg[qi] = ii
            asg = torch.tensor(asg, device=dev)
        opt = torch.optim.LBFGS([W], lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-14,
                                tolerance_change=1e-20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            h1p = ht - torch.einsum("rc,rcpq->pq", W, Xt)
            h1p = 0.5 * (h1p + h1p.T)
            lam = torch.linalg.eigvalsh(h1p)
            Hm = (V.T * lam[asg]) @ V - h1p
            pos = torch.relu(lam).sum()
            neg = torch.relu(-lam).sum()
            Eg = const + 2 * neg + 0.5 * (W * W).sum()
            loss = (Hm * Hm).sum() + mu_g * (Eg - target_gap) ** 2 + mu_p * pos
            loss.backward()
            return loss

        opt.step(closure)
        if log:
            with torch.no_grad():
                h1p = ht - torch.einsum("rc,rcpq->pq", W, Xt)
                lam = torch.linalg.eigvalsh(0.5 * (h1p + h1p.T))
                Hm = (V.T * lam[asg]) @ V - h1p
                pos = float(torch.relu(lam).sum()); neg = float(torch.relu(-lam).sum())
                Eg = const + 2 * neg + 0.5 * float((W * W).sum())
            log(f"[coadapt] round {rnd}: e1 {1e3*float(torch.linalg.norm(Hm)):.4f} mHa E_gap {Eg:.6f} pos {pos:.4f}")
    return W.detach().cpu().numpy()
