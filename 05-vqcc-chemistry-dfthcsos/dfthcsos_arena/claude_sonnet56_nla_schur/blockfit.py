"""Variable-projection optimiser for the block-diagonal (R, B, C) symmetric THC model.

    min_{U, K}  || sum_rho Phi_rho^T K_rho Phi_rho - G ||_F^2 + mu * sum_rho tr(K_rho)
    s.t.        K_rho >= 0,  rank(K_rho) <= C,  |u_b| = 1.

K is solved by warm-started exact block-coordinate descent in the M x M space
(M = R B), U by preconditioned L-BFGS on the envelope gradient.
"""
from __future__ import annotations

from nla_common import *  # noqa: F401,F403

import time

import scipy.linalg as sla

from lbfgs import lbfgs
from thc_fast import Target, apply_voigt_grad, gram2, phi_fast


class BlockProblem:
    def __init__(self, R, B, C, rank=400, dtype=np.float32, mu=0.0, sweeps=3, reg=1e-9):
        self.R, self.B, self.C = R, B, C
        self.M = R * B
        self.T = Target(rank, dtype)
        self.mu = mu
        self.sweeps = sweeps
        self.reg = reg
        self.sl = [slice(r * B, (r + 1) * B) for r in range(R)]
        self.K = [np.zeros((B, B)) for _ in range(R)]
        self.w = [np.zeros((B, C)) for _ in range(R)]
        self.state = {}

    # ---------------- core solve -------------------------------------------------
    def solve_core(self, P, H, sweeps=None, tol=0.0):
        R, B, C = self.R, self.B, self.C
        k = min(B, C)
        chol = [np.linalg.cholesky(P[s, s] + self.reg * np.eye(B)) for s in self.sl]
        KP = np.empty((self.M, self.M))
        for r, s in enumerate(self.sl):
            KP[s] = self.K[r] @ P[s]
        for _ in range(sweeps or self.sweeps):
            change = 0.0
            for r, s in enumerate(self.sl):
                S_r = P[s] @ KP[:, s]
                rhs = H[s, s] - (S_r - P[s, s] @ self.K[r] @ P[s, s])
                if self.mu:
                    rhs = rhs - 0.5 * self.mu * np.eye(B)
                L = chol[r]
                T1 = sla.solve_triangular(L, rhs, lower=True, check_finite=False)
                T2 = sla.solve_triangular(L, T1.T, lower=True, check_finite=False)
                ev, q = np.linalg.eigh(0.5 * (T2 + T2.T))
                ev = np.maximum(ev[-k:], 0.0)
                F = sla.solve_triangular(L, q[:, -k:] * np.sqrt(ev), lower=True, trans="T", check_finite=False)
                Kn = F @ F.T
                change = max(change, float(np.abs(Kn - self.K[r]).max()))
                self.K[r] = Kn
                self.w[r][:, :] = 0.0
                self.w[r][:, :k] = F[:, ::-1]
                KP[s] = Kn @ P[s]
            if change <= tol:
                break
        return KP

    # ---------------- value / gradient ------------------------------------------
    def fg(self, x, sweeps=None):
        M = self.M
        Vm = x.reshape(M, N)
        nrm = np.linalg.norm(Vm, axis=1, keepdims=True)
        U = Vm / nrm
        T = self.T
        Ph64 = phi_fast(U, np.float64)
        A = Ph64 @ T.Y64  # float64: cond(P) amplifies rounding here
        Ph = Ph64.astype(T.dtype, copy=False)
        P = gram2(U)
        H = A @ A.T
        KP = self.solve_core(P, H, sweeps=sweeps)
        k = min(self.B, self.C)
        n = self.R * k
        if n < M:  # factored form: Z = w^T Phi, g = -4 w [(Z Y) Y^T - (Z Z^T) Z]
            Z = np.empty((n, M_PAIRS), dtype=T.dtype)
            for r, s in enumerate(self.sl):
                Z[r * k : (r + 1) * k] = self.w[r][:, :k].T.astype(T.dtype) @ Ph[s]
            ZY = Z @ T.Y
            ZZ = Z @ Z.T
            Tm = ZY @ T.Y.T - ZZ @ Z
            g = np.empty((M, M_PAIRS), dtype=T.dtype)
            for r, s in enumerate(self.sl):
                g[s] = -4.0 * (self.w[r][:, :k].astype(T.dtype) @ Tm[r * k : (r + 1) * k])
            del Tm, Z
        else:
            C = np.empty((M, T.rank))
            for r, s in enumerate(self.sl):
                C[s] = self.K[r] @ A[s]
            KPK = np.empty((M, M))
            for r, s in enumerate(self.sl):
                KPK[:, s] = KP[:, s] @ self.K[r]
            g = -4.0 * (C.astype(T.dtype) @ T.Y.T - KPK.astype(T.dtype) @ Ph)
        gu = apply_voigt_grad(g, U).astype(np.float64)
        gu -= U * np.sum(gu * U, axis=1, keepdims=True)
        gu /= nrm
        tr2 = float(np.sum(KP * KP.T))
        cross = sum(float(np.sum(self.K[r] * H[s, s])) for r, s in enumerate(self.sl))
        f = tr2 - 2.0 * cross + T.normY2
        if self.mu:
            f += self.mu * sum(float(np.trace(kk)) for kk in self.K)
        # per-atom scale ||(K Phi)_i|| = sqrt((K P K)_ii), block by block
        kdiag = np.concatenate([np.einsum("ij,ji->i", KP[s, s], self.K[r]) for r, s in enumerate(self.sl)])
        self.state = dict(U=U, kdiag=kdiag, err2=tr2 - 2.0 * cross + T.normY2 + T.tail2)
        return f, gu.ravel()

    def metric(self, x):
        d = np.sqrt(np.maximum(self.state["kdiag"], 0.0))
        d = d + 0.2 * np.median(d) + 1e-10
        return np.repeat(1.0 / d**2, N)

    def w_tensor(self):
        return np.array(self.w)

    def optimize(self, U0, iters=2000, minutes=10, mem=30, refresh=150, log_every=50, save=None, label="", target_mha=None):
        x0 = unit_rows(U0.reshape(self.M, N)).ravel()
        t0 = time.time()
        for _ in range(3):  # warm up the core at the start point
            self.fg(x0, sweeps=5)
        print(f"  [{label}] start err2~{np.sqrt(max(self.state['err2'],0))*1e3:.3f} mHa", flush=True)

        def cb(it, x, f, ok=True):
            if it % log_every == 0 or it == 1:
                e = np.sqrt(max(self.state["err2"], 0.0)) * 1e3
                print(f"  [{label}] it {it:5d} err2~{e:9.3f} mHa ({time.time()-t0:.0f}s){'' if ok else ' LSfail'}", flush=True)
                if save:
                    np.savez(save, U=unit_rows(x.reshape(self.M, N)).reshape(self.R, self.B, N), w=self.w_tensor(), it=it, err_mha=e)
                if target_mha and e <= target_mha:
                    return True
            return time.time() - t0 > minutes * 60

        x, f, g = lbfgs(self.fg, x0, iters=iters, mem=mem, metric=self.metric, refresh=refresh, callback=cb)
        self.fg(x, sweeps=30)
        U = unit_rows(x.reshape(self.M, N)).reshape(self.R, self.B, N)
        return U, self.w_tensor()
