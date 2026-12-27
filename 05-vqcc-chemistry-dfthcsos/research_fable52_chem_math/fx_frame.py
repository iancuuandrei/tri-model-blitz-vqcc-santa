"""Frame-capacity solvers for the DF-THC model with FIXED vectors u (the 'frames').

For frames U = {u_b^rho}, group rho spans V_rho = span{pack(u_b u_b^T)} (dim <= B) inside Sym^2(R^76) = R^2926.
With Q_rho an orthonormal basis of V_rho (rows), every admissible model is

    M_approx = sum_rho Q_rho^T H_rho Q_rho,     H_rho symmetric r_rho x r_rho, PSD, rank <= C.

All problems below are exact in the weights (no optimiser noise):

  * free      : H_rho any symmetric matrix            (linear least squares, block CG)
  * psd       : H_rho >= 0, any rank                  (convex; block coordinate descent, exact block step)
  * rank C    : H_rho >= 0, rank <= C                 (non-convex; BCD with exact Eckart-Young block step)
  * full core : M_approx in span{p_i (x) p_j} over ALL R*B vectors (ordinary THC, no block structure)
"""
from __future__ import annotations

import numpy as np

import fx_common as fx


class Frames:
    def __init__(self, m: np.ndarray, u: np.ndarray, rtol: float = 1e-10):
        """m: M_pack; u: (R, B, 76)."""
        self.R, self.B, _ = u.shape
        self.m_norm2 = float(np.sum(m * m))
        qs, ls = [], []
        for r in range(self.R):
            p = fx.pack(u[r])                                  # (B, 2926)
            s = p @ p.T                                        # = (u u^T)^{o2}
            ev, evec = np.linalg.eigh(s)
            keep = ev > rtol * ev[-1]
            lam = ev[keep]
            vk = evec[:, keep]
            q = (vk / np.sqrt(lam)).T @ p                      # orthonormal rows (r_rho, 2926)
            qs.append(q)
            ls.append(vk * np.sqrt(lam))                       # P = L Q
        self.dims = [q.shape[0] for q in qs]
        self.off = np.concatenate([[0], np.cumsum(self.dims)])
        self.q = np.concatenate(qs, axis=0)                    # (sum r, 2926)
        self.l = ls
        qm = self.q @ m
        self.a_full = qm @ self.q.T                            # Q M Q^T for all pairs of groups
        del qm
        self.t = self.q @ self.q.T                             # cross Gram T_{rho sigma}
        self.cond = [float(np.linalg.cond(l)) for l in ls]

    # --- helpers -----------------------------------------------------------------------------
    def sl(self, r):
        return slice(self.off[r], self.off[r + 1])

    def a(self, r):
        return self.a_full[self.sl(r), self.sl(r)]

    def tt(self, r, s):
        return self.t[self.sl(r), self.sl(s)]

    def apply(self, hs):
        """Normal operator: out_rho = sum_sigma T_{rho sigma} H_sigma T_{sigma rho}."""
        out = []
        for r in range(self.R):
            acc = np.zeros((self.dims[r], self.dims[r]))
            for s in range(self.R):
                t = self.tt(r, s)
                acc += t @ hs[s] @ t.T
            out.append(acc)
        return out

    def err(self, hs) -> float:
        """||M - sum_rho Q^T H Q||_F for arbitrary symmetric H (exact, via the kernel trick)."""
        nh = self.apply(hs)
        val = self.m_norm2
        for r in range(self.R):
            val += float(np.sum(hs[r] * (nh[r] - 2.0 * self.a(r))))
        return float(np.sqrt(max(val, 0.0)))

    # --- exact solvers -----------------------------------------------------------------------
    def solve_free(self, iters: int = 400, tol: float = 1e-11):
        """Unconstrained symmetric least squares by conjugate gradients on the block normal equations."""
        x = [np.zeros((d, d)) for d in self.dims]
        r = [self.a(k).copy() for k in range(self.R)]
        p = [rk.copy() for rk in r]
        rs = sum(float(np.sum(rk * rk)) for rk in r)
        rs0 = rs
        for it in range(iters):
            ap = self.apply(p)
            alpha = rs / sum(float(np.sum(pk * apk)) for pk, apk in zip(p, ap))
            for k in range(self.R):
                x[k] += alpha * p[k]
                r[k] -= alpha * ap[k]
            rs_new = sum(float(np.sum(rk * rk)) for rk in r)
            if rs_new < tol * tol * rs0:
                break
            beta = rs_new / rs
            for k in range(self.R):
                p[k] = r[k] + beta * p[k]
            rs = rs_new
        return x, self.err(x), it + 1

    def bcd(self, rank: int | None, sweeps: int = 200, init=None, tol: float = 1e-7, psd: bool = True):
        """Block coordinate descent with exact block minimiser.

        Block step: H_rho <- Proj( A_rho - sum_{sigma != rho} T H_sigma T^T ), Proj = PSD part truncated to
        `rank` leading positive eigenvalues (Eckart-Young inside the PSD cone; exact because Q_rho is orthonormal).
        """
        hs = [np.zeros((d, d)) for d in self.dims] if init is None else [h.copy() for h in init]
        last = self.err(hs)
        hist = [last]
        for sweep in range(sweeps):
            for r in range(self.R):
                tgt = self.a(r).copy()
                for s in range(self.R):
                    if s != r:
                        t = self.tt(r, s)
                        tgt -= t @ hs[s] @ t.T
                tgt = 0.5 * (tgt + tgt.T)
                if psd or rank is not None:
                    ev, evec = np.linalg.eigh(tgt)
                    if psd:
                        ev = np.maximum(ev, 0.0)
                    if rank is not None and rank < len(ev):
                        if psd:
                            ev[: len(ev) - rank] = 0.0
                        else:
                            order = np.argsort(-np.abs(ev))
                            ev[order[rank:]] = 0.0
                    hs[r] = (evec * ev) @ evec.T
                else:
                    hs[r] = tgt
            cur = self.err(hs)
            hist.append(cur)
            if last - cur < tol * max(cur, 1e-12):
                break
            last = cur
        return hs, hist

    def full_core_error(self, rtol: float = 1e-10) -> tuple[float, int]:
        """Ordinary-THC floor of the union of all vectors: project M on span{q_i (x) q_j} (all groups coupled)."""
        ev, evec = np.linalg.eigh(self.t)
        keep = ev > rtol * ev[-1]
        b = evec[:, keep] / np.sqrt(ev[keep])                  # orthonormalises the union (rows of b^T Q)
        core = b.T @ self.a_full @ b
        val = self.m_norm2 - float(np.sum(core * core))
        return float(np.sqrt(max(val, 0.0))), int(keep.sum())

    def weights_from(self, hs, rank: int):
        """Recover w (R, B, rank) with G_rho = w w^T reproducing Q^T H Q (H PSD rank <= rank)."""
        ws = []
        for r in range(self.R):
            ev, evec = np.linalg.eigh(hs[r])
            ev, evec = ev[::-1][:rank], evec[:, ::-1][:, :rank]
            root = evec * np.sqrt(np.maximum(ev, 0.0))         # H = root root^T
            # Q = L^+ P  ->  Q^T H Q = P^T (L^+T root)(L^+T root)^T P
            lp = np.linalg.pinv(self.l[r])                     # (r_rho, B)
            ws.append(lp.T @ root)
        return np.stack(ws)
