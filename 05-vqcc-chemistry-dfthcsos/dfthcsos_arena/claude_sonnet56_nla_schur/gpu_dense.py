"""GPU dense-core THC floor: VarPro err(U)^2 with L-BFGS, then LM polishing.

usage: gpuvenv/Scripts/python.exe gpu_dense.py M [--init-file f] [--lbfgs n] [--lm n] [--seed s]
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import cupy as cp

from gpu_core import GTarget, cp_solve_tri, cphi, cvgrad, unit_np
from lbfgs import lbfgs


class Dense:
    def __init__(self, M, T: GTarget, reg=1e-9):
        self.M, self.T, self.reg = M, T, reg
        self.eye = cp.eye(M)
        self.state = {}

    def _solve(self, U):
        T = self.T
        Ph = cphi(U)
        A = Ph @ T.Y64
        P = (U @ U.T) ** 2 + self.reg * self.eye
        L = cp.linalg.cholesky(P)
        C = cp_solve_tri(L, cp_solve_tri(L, A, lower=True), lower=True, trans="T")
        Ph32 = Ph.astype(cp.float32)
        R = T.Y - Ph32.T @ C.astype(cp.float32)
        r2 = cp.sum(R.astype(cp.float32) ** 2, axis=0).astype(cp.float64)
        RtR = (R.T @ R).astype(cp.float64)
        f = 2.0 * float(cp.dot(T.lam, r2)) - float(cp.vdot(RtR, RtR))
        return Ph32, A, L, C, R, f

    def fg(self, x):
        V = cp.asarray(x.reshape(self.M, N))
        nrm = cp.linalg.norm(V, axis=1, keepdims=True)
        U = V / nrm
        Ph32, A, L, C, R, f = self._solve(U)
        W = A.T @ C
        CW = (C @ W).astype(cp.float32)
        g = -4.0 * (CW @ R.T)
        gu = cvgrad(g, U).astype(cp.float64)
        gu -= U * cp.sum(gu * U, axis=1, keepdims=True)
        gu /= nrm
        kdiag = cp.sum((C * cp.sqrt(self.T.lam)) ** 2, axis=1)
        self.state = {"d": cp.asnumpy(cp.sqrt(kdiag))}
        return f, cp.asnumpy(gu).ravel()

    def metric(self, x):
        d = self.state["d"]
        d = d + 0.2 * np.median(d) + 1e-12
        return np.repeat(1.0 / d**2, N)

    def err_mha(self, f):
        return float(np.sqrt(max(f + self.T.tail2, 0.0)) * 1e3)

    # ---------------- Levenberg-Marquardt ---------------------------------------
    def linearize(self, U):
        Ph32, A, L, C, R, f = self._solve(U)
        W = A.T @ C
        CW = (C @ W).astype(cp.float32)
        g = -4.0 * (CW @ R.T)
        gu = cvgrad(g, U).astype(cp.float64)
        gu -= U * cp.sum(gu * U, axis=1, keepdims=True)
        sq = cp.sqrt(self.T.lam)
        Sig = ((C * self.T.lam) @ C.T).astype(cp.float32)
        Rw = R * sq.astype(cp.float32)
        Linv = cp_solve_tri(L, self.eye, lower=True)
        Sinv = (Linv.T @ Linv).astype(cp.float32)
        self.c = dict(U=U, Ph=Ph32, L=L, Sig=Sig, Rw=Rw, Sinv=Sinv,
                      diag=cp.diag(Sig).astype(cp.float64) + cp.diag(Sinv).astype(cp.float64) * float(cp.vdot(Rw, Rw)) / N)
        return f, gu

    def jtj(self, dU):
        c = self.c
        U, Ph, L = c["U"], c["Ph"], c["L"]
        dPh = (dU[:, cp.asarray(ROWS)] * U[:, cp.asarray(COLS)] + U[:, cp.asarray(ROWS)] * dU[:, cp.asarray(COLS)])
        dPh *= cp.asarray(VSCALE) * 1.0
        dPh = dPh.astype(cp.float32)
        Tm = c["Sig"] @ dPh
        rhs = (Ph @ Tm.T).astype(cp.float64)
        coef = cp_solve_tri(L, cp_solve_tri(L, rhs, lower=True), lower=True, trans="T")
        Tm -= coef.T.astype(cp.float32) @ Ph
        dR = dPh @ c["Rw"]
        Tm += (c["Sinv"] @ dR) @ c["Rw"].T
        out = 2.0 * cvgrad(Tm, U).astype(cp.float64)
        out -= U * cp.sum(out * U, axis=1, keepdims=True)
        return out

    def lm(self, U, iters=50, cg_max=60, cg_tol=0.05, mu=1e-3, log=5, minutes=30, save=None, t0=None):
        t0 = t0 or time.time()
        U = cp.asarray(unit_np(U))
        f, g = self.linearize(U)
        nu = 2.0
        for it in range(1, iters + 1):
            d = self.c["diag"]
            d = d + 0.05 * cp.median(d) + 1e-12
            D = 4.0 * d[:, None]

            def op(v):
                return self.jtj(v) + mu * D * v

            def prec(r):
                z = r / (D * (1.0 + mu))
                return z - U * cp.sum(z * U, axis=1, keepdims=True)

            b = -0.5 * g
            x = cp.zeros_like(b)
            r = b.copy()
            z = prec(r)
            p = z.copy()
            rz = float(cp.vdot(r, z))
            bn = float(cp.linalg.norm(b))
            ncg = 0
            for ncg in range(1, cg_max + 1):
                Ap = op(p)
                pAp = float(cp.vdot(p, Ap))
                if pAp <= 0 or rz == 0:
                    break
                a = rz / pAp
                x += a * p
                r -= a * Ap
                if float(cp.linalg.norm(r)) <= cg_tol * bn:
                    break
                z = prec(r)
                rz_new = float(cp.vdot(r, z))
                p = z + (rz_new / rz) * p
                rz = rz_new
            Un = U + x
            Un = Un / cp.linalg.norm(Un, axis=1, keepdims=True)
            fn = self._solve(Un)[-1]
            pred = -0.5 * float(cp.vdot(g, x)) + mu * float(cp.vdot(D * x, x))
            rho = (f - fn) / max(pred, 1e-300)
            if fn < f:
                U = Un
                f, g = self.linearize(U)
                mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
            else:
                mu *= nu
                nu *= 2.0
                if mu > 1e8:
                    break
            if log and (it % log == 0 or it == 1):
                print(f"  LM {it:3d} err~{self.err_mha(f):9.3f} mHa cg={ncg:2d} mu={mu:.1e} rho={rho:5.2f} ({time.time()-t0:.0f}s)", flush=True)
                if save:
                    np.savez(save, U=cp.asnumpy(U), M=self.M, err_surrogate=self.err_mha(f))
            if time.time() - t0 > minutes * 60:
                break
        return cp.asnumpy(U), self.err_mha(f)

    def exact_error(self, U):
        Ug = cp.asarray(unit_np(U))
        Ph = cphi(Ug)
        Q, _ = cp.linalg.qr(Ph.T)
        B = Q.T @ (self.T.G64 @ Q)
        return float(cp.sqrt(max(self.T.normG2 - float(cp.vdot(B, B)), 0.0)))


def pivot_init(M, T: GTarget, seed=0):
    """Greedy pivoted selection of rank-one atoms among mode eigenvectors (CPU)."""
    import scipy.linalg as sla

    rng = np.random.default_rng(seed)
    lam, V = load_eig()
    cands = []
    for k in range(340):
        v = V[:, k] * np.sqrt(max(lam[k], 0.0))
        X = voigt_to_mats(v[None, :])[0]
        ev, Uk = np.linalg.eigh(X)
        for i in np.argsort(-np.abs(ev))[:12]:
            if abs(ev[i]) > 2e-3:
                cands.append(Uk[:, i])
    cands = np.array(cands)
    Yk = V[:, :340] * np.sqrt(np.maximum(lam[:340], 0.0))
    A = (phi(cands) @ Yk).T
    A = A + 1e-3 * rng.standard_normal(A.shape) * np.abs(A).mean() * (seed > 0)
    _, _, piv = sla.qr(A, mode="economic", pivoting=True)
    sel = cands[piv[: min(M, A.shape[0])]]
    if M > sel.shape[0]:
        sel = np.vstack([sel, unit_np(rng.standard_normal((M - sel.shape[0], N)))])
    return unit_np(sel)


def run(M, T, init_file=None, n_lbfgs=1500, n_lm=40, seed=0, tag=None, init_kind="pivot", minutes=30):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if init_file:
        U0 = np.load(init_file)["U"].reshape(-1, N)
        U0 = U0[:M] if len(U0) >= M else np.vstack([U0, unit_np(rng.standard_normal((M - len(U0), N)))])
    elif init_kind == "random":
        U0 = unit_np(rng.standard_normal((M, N)))
    else:
        U0 = pivot_init(M, T, seed)
    tag = tag or f"gpu_M{M}_{init_kind}_s{seed}"
    D = Dense(M, T)
    x0 = U0.ravel().copy()
    f0, _ = D.fg(x0)
    print(f"[{tag}] M={M} init err~{D.err_mha(f0):.2f} mHa ({time.time()-t0:.0f}s)", flush=True)

    def cb(it, x, f, ok=True):
        if it % 200 == 0:
            print(f"  lbfgs {it:5d} err~{D.err_mha(f):9.3f} ({time.time()-t0:.0f}s){'' if ok else ' LSfail'}", flush=True)
        return time.time() - t0 > minutes * 60

    x, f, g = lbfgs(D.fg, x0, iters=n_lbfgs, mem=60, metric=D.metric, refresh=300, callback=cb)
    U = unit_np(x.reshape(M, N))
    print(f"[{tag}] after L-BFGS err~{D.err_mha(f):.3f} ({time.time()-t0:.0f}s)", flush=True)
    if n_lm:
        U, e = D.lm(U, iters=n_lm, minutes=minutes, save=WORK / f"s02g_{tag}.npz", t0=t0)
    err = D.exact_error(U)
    print(f"[{tag}] M={M} FINAL exact err2 = {err*1e3:.3f} mHa ({time.time()-t0:.0f}s)", flush=True)
    np.savez(WORK / f"s02g_{tag}.npz", U=U, M=M, err=err)
    dump_json(WORK / f"s02g_{tag}.json", {"M": M, "init": init_kind if not init_file else str(init_file), "seed": seed, "err2_mHa": err * 1e3, "seconds": time.time() - t0})
    return err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("M", type=int, nargs="+")
    ap.add_argument("--init-file", default=None)
    ap.add_argument("--init", default="pivot")
    ap.add_argument("--lbfgs", type=int, default=1500)
    ap.add_argument("--lm", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=500)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    T = GTarget(args.rank, with_G=True)
    for M in args.M:
        run(M, T, init_file=args.init_file, n_lbfgs=args.lbfgs, n_lm=args.lm, seed=args.seed, tag=args.tag, init_kind=args.init, minutes=args.minutes)
