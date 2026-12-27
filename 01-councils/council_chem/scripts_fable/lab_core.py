"""Converged small-scale laboratory on a sub-active-space of the real FeMoCo tensor (Round 2 version).

Everything the Round 2 lab tests need:
  * the n_sub-orbital pair block of the official shifted M_pack (real Coulomb structure, 300 pairs at n_sub = 24);
  * a tied DF-THC fit (L-BFGS, analytic gradient) with an optional Astra projector term  mu * e_out^2;
  * e_out (error outside the span of ALL projectors) and its exact gradient  -4 G^-1 Z M Pi M (I - Pi);
  * Neon's O(RC) Polar-Quartimax localisation of the eigen-factors and the frame initialiser built from it;
  * coset (XOR-mask) sharing designs on a miniature address layout  a = n1 + rho*B + b.
RAM: < 100 MB.  BLAS threads: 2.
"""
from __future__ import annotations

import itertools

import _paths  # noqa: F401  (thread caps + sys.path)
import fx_common as fx

import numpy as np
from scipy.optimize import minimize


class Lab:
    def __init__(self, n_sub: int = 24):
        m_full = fx.build_mpack()
        orbs = np.arange(n_sub)
        pos = {int(o): i for i, o in enumerate(orbs)}
        sel = [k for k, (p, q) in enumerate(zip(fx.TRIL_P, fx.TRIL_Q)) if int(p) in pos and int(q) in pos]
        self.m = m_full[np.ix_(sel, sel)].copy()
        del m_full
        self.n = n_sub
        self.tp = np.array([pos[int(fx.TRIL_P[k])] for k in sel])
        self.tq = np.array([pos[int(fx.TRIL_Q[k])] for k in sel])
        self.sc = np.where(self.tp == self.tq, 1.0, np.sqrt(2.0))
        self.npair = len(sel)
        self.idx, self.idx_t = self.tp * n_sub + self.tq, self.tq * n_sub + self.tp
        self.m_norm = float(np.linalg.norm(self.m))
        ev, evec = np.linalg.eigh(self.m)
        self.ev, self.evec = ev[::-1], evec[:, ::-1]

    # ---- packing -------------------------------------------------------------------------------
    def pack(self, u):
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        return u[..., self.tp] * u[..., self.tq] * self.sc

    def unpack(self, y):
        out = np.zeros((self.n, self.n))
        vals = y / self.sc
        out[self.tp, self.tq] = vals
        out[self.tq, self.tp] = vals
        return out

    def _gu(self, gp, uf):
        """d f / d u for packed-row gradients gp (rows x npair) and unit vectors uf."""
        g = np.zeros((uf.shape[0], self.n * self.n))
        vals = gp / self.sc
        g[:, self.idx] = vals
        g[:, self.idx_t] = vals
        return 2.0 * np.matmul(g.reshape(uf.shape[0], self.n, self.n), uf[:, :, None])[:, :, 0]

    # ---- Astra's projector error ---------------------------------------------------------------
    def e_out2_and_grad(self, ud):
        """e_out^2 = ||M||^2 - ||Pi M Pi||^2 for the span of all distinct projectors, and d/du."""
        z = self.pack(ud)                                         # (nd, npair)
        g = z @ z.T
        g += 1e-11 * np.trace(g) / g.shape[0] * np.eye(g.shape[0])
        zm = z @ self.m
        s = zm @ z.T
        ginv_s = np.linalg.solve(g, s)
        f_in = float(np.trace(ginv_s @ ginv_s))
        a1 = np.linalg.solve(g, z)                                # G^-1 Z
        w1 = np.linalg.solve(g, zm)                               # G^-1 Z M
        w2 = w1 - (w1 @ z.T) @ a1                                 # G^-1 Z M (I - Pi)
        gz = -4.0 * ginv_s @ w2
        return self.m_norm ** 2 - f_in, self._gu(gz, ud)

    def e_out(self, ud):
        return float(np.sqrt(max(self.e_out2_and_grad(fx.unit(ud))[0], 0.0)))

    # ---- model ---------------------------------------------------------------------------------
    def loss_grad(self, x, R, B, C, tie, nd, mu_out=0.0, w_only=None):
        n = self.n
        if w_only is not None:                                    # optimise weights only, vectors frozen
            vd = w_only
            w = x.reshape(R, B, C)
        else:
            vd = x[: nd * n].reshape(nd, n)
            w = x[nd * n:].reshape(R, B, C)
        nrm = np.linalg.norm(vd, axis=1, keepdims=True)
        ud = vd / nrm
        uf = ud[tie]
        outer = (uf[:, :, None] * uf[:, None, :]).reshape(R * B, n * n)
        p3 = (outer[:, self.idx] * self.sc).reshape(R, B, self.npair)
        y = np.matmul(w.transpose(0, 2, 1), p3).reshape(R * C, self.npair)
        e = self.m - y.T @ y
        loss = float(np.sum(e * e))
        gy3 = (-4.0 * (y @ e)).reshape(R, C, self.npair)
        gw = np.matmul(p3, gy3.transpose(0, 2, 1))
        if w_only is not None:
            return loss, gw.ravel()
        gu = self._gu(np.matmul(w, gy3).reshape(R * B, self.npair), uf)
        gud = np.zeros((nd, n))
        np.add.at(gud, tie, gu)
        if mu_out:
            eo2, go = self.e_out2_and_grad(ud)
            loss += mu_out * eo2
            gud += mu_out * go
        gv = (gud - ud * np.sum(gud * ud, axis=1, keepdims=True)) / nrm
        return loss, np.concatenate([gv.ravel(), gw.ravel()])

    def e2(self, vd, w, tie):
        R, B, C = w.shape
        tie = np.asarray(tie).reshape(-1)
        x = np.concatenate([np.asarray(vd).ravel(), w.ravel()])
        return float(np.sqrt(max(self.loss_grad(x, R, B, C, tie, int(tie.max()) + 1)[0], 0.0)))

    def fit(self, R, B, C, tie, init=None, restarts=2, iters=6000, mu_out=0.0, seed0=17):
        """Returns (best e2 [Ha], vd, w).  init = (vd0, w0) gives one deterministic run."""
        tie = np.asarray(tie).reshape(-1)
        nd = int(tie.max()) + 1
        best = None
        runs = [init] if init is not None else [None] * restarts
        for rs, ini in enumerate(runs):
            if ini is None:
                rng = np.random.default_rng(1000 * rs + seed0)
                x0 = np.concatenate([rng.normal(size=nd * self.n),
                                     0.3 * np.sqrt(self.m_norm / (R * C)) * rng.normal(size=R * B * C)])
            else:
                x0 = np.concatenate([np.asarray(ini[0]).ravel(), np.asarray(ini[1]).ravel()])
            res = minimize(self.loss_grad, x0, args=(R, B, C, tie, nd, mu_out), jac=True, method="L-BFGS-B",
                           options={"maxiter": iters, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)})
            vd = res.x[: nd * self.n].reshape(nd, self.n)
            w = res.x[nd * self.n:].reshape(R, B, C)
            e = self.e2(vd, w, tie)
            if best is None or e < best[0]:
                best = (e, fx.unit(vd), w.copy())
        return best

    def refit_weights(self, vd, w, tie, iters=600):
        R, B, C = w.shape
        tie = np.asarray(tie).reshape(-1)
        nd = int(tie.max()) + 1
        res = minimize(self.loss_grad, w.ravel(), args=(R, B, C, tie, nd, 0.0, np.asarray(vd)), jac=True,
                       method="L-BFGS-B", options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-12})
        return float(np.sqrt(max(res.fun, 0.0))), res.x.reshape(R, B, C)

    # ---- Neon's Polar-Quartimax ----------------------------------------------------------------
    def factors(self, k):
        """Top-k eigen-factors as an (n*n, k) matrix of vec(symmetric matrices): M_k = L L^T in pair space."""
        lp = self.evec[:, :k] * np.sqrt(np.maximum(self.ev[:k], 0.0))          # (npair, k)
        full = np.zeros((self.n * self.n, k))
        vals = lp / self.sc[:, None]
        full[self.idx] = vals
        full[self.idx_t] = vals
        return full

    def polar_quartimax(self, lfull, iters=200):
        """Maximise J(Q) = 1/4 sum_k sum_p (sum_q (LQ)_k[p,q]^2)^2 over Q in O(k) by polar iteration."""
        k = lfull.shape[1]
        q = np.eye(k)
        hist = []
        for _ in range(iters):
            y = (lfull @ q).reshape(self.n, self.n, k)                         # [p, q, factor]
            en = np.sum(y * y, axis=1)                                         # (n, k) row energies
            hist.append(0.25 * float(np.sum(en * en)))
            grad_y = (en[:, None, :] * y).reshape(self.n * self.n, k)
            uu, _, vv = np.linalg.svd(lfull.T @ grad_y, full_matrices=False)
            q = uu @ vv
        return q, hist

    def localisation_stats(self, yfull):
        """Neon's two numbers: average 99 %-energy matrix rank and singular-value IPR of the factors."""
        k = yfull.shape[1]
        r99, ipr = [], []
        for j in range(k):
            sv = np.abs(np.linalg.eigvalsh(yfull[:, j].reshape(self.n, self.n)))
            sv = np.sort(sv)[::-1]
            e = sv ** 2
            if e.sum() <= 0:
                continue
            r99.append(int(np.searchsorted(np.cumsum(e) / e.sum(), 0.99) + 1))
            ipr.append(float(sv.sum() ** 2 / e.sum()))
        return float(np.mean(r99)), float(np.mean(ipr))

    def init_from_factors(self, yfull, R, B, C, seed=0):
        """Neon's prescription: balanced clustering of the factors by orbital support, frame = best rank-one
        terms of the group's factors, weights = least-squares fit of the group's factors in that frame."""
        k = yfull.shape[1]
        assert k == R * C
        ymat = yfull.reshape(self.n, self.n, k)
        feat = np.sum(ymat * ymat, axis=1).T                                   # (k, n) row energies
        feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        rng = np.random.default_rng(seed)
        centers = feat[rng.choice(k, R, replace=False)]
        assign = np.zeros(k, dtype=int)
        for _ in range(15):
            d = 1.0 - feat @ centers.T                                         # (k, R)
            order = np.argsort(np.partition(d, 1, axis=1)[:, 1] - d.min(axis=1))[::-1]
            cap = np.full(R, C)
            for j in order:
                for g in np.argsort(d[j]):
                    if cap[g] > 0:
                        assign[j] = g
                        cap[g] -= 1
                        break
            centers = np.stack([feat[assign == g].mean(axis=0) for g in range(R)])
            centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        vd = np.zeros((R * B, self.n))
        w = np.zeros((R, B, C))
        for g in range(R):
            members = np.flatnonzero(assign == g)
            cands, scores = [], []
            for j in members:
                mu, ev = np.linalg.eigh(ymat[:, :, j])
                for i in range(self.n):
                    cands.append(ev[:, i])
                    scores.append(mu[i] ** 2)
            chosen = []
            for i in np.argsort(scores)[::-1]:
                if all(abs(float(cands[i] @ c)) < 0.98 for c in chosen):
                    chosen.append(cands[i])
                if len(chosen) == B:
                    break
            while len(chosen) < B:
                chosen.append(fx.unit(rng.normal(size=self.n)))
            frame = np.array(chosen)
            vd[g * B:(g + 1) * B] = frame
            p = self.pack(frame)
            tgt = np.stack([ymat[:, :, j][self.tp, self.tq] * self.sc for j in members], axis=1)   # (npair, C)
            sol, *_ = np.linalg.lstsq(p @ p.T + 1e-9 * np.eye(B), p @ tgt, rcond=None)
            w[g] = sol
        return vd, w


# ---- sharing designs -------------------------------------------------------------------------------
def unshared(R, B):
    return np.arange(R * B).reshape(R, B)


def coset_design(R, B, n1, masks):
    """Rows shared along cosets of span(masks) on the address a = n1 + rho*B + b (two-body rows only).
    Returns (tie, forced) with forced = number of two-body slots whose coset contains a one-body address."""
    n_addr = n1 + R * B
    span = {0}
    for k in masks:
        span |= {s ^ k for s in span}
    span = sorted(span)
    a = np.arange(n1, n_addr)
    key = a.copy()
    forced = np.zeros(a.size, dtype=bool)
    for s in span[1:]:
        x = a ^ s
        forced |= x < n1
        ok = (x >= n1) & (x < n_addr)
        key = np.where(ok & (x < key), x, key)
    ids = np.unique(key, return_inverse=True)[1].reshape(R, B)
    return ids, int(forced.sum())


def design_stats(tie):
    R, B = tie.shape
    n = int(tie.max()) + 1
    inc = np.zeros((R, n), dtype=np.float32)
    for r in range(R):
        inc[r, tie[r]] = 1.0
    co = inc.T @ inc
    pairs = int((np.triu(co, 1) > 0).sum())
    dup = int(R * B - inc.sum())
    return {"n_distinct": n, "distinct_pairs": pairs, "terms": 2 * pairs + n, "dup_slots": dup,
            "nominal_terms": R * B * B}
