"""Levenberg-Marquardt (truncated-CG Gauss-Newton, Kaufman VarPro) for dense-core THC.

Residual F = sqrt(2) (I - P_U) G,  J dU = -sqrt(2) (I - P_U) dPhi^T C,  C = K* Phi,
so J^T J dU = 2 D^T [ (I - P_U) dPhi^T Sigma ],  Sigma = C Lambda C^T  (M x M).
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import scipy.linalg as sla

from thc_fast import Target, apply_voigt_grad, dense_exact_error, gram2, phi_fast, _ROW_START


def dphi_fast(U, dU, dtype=np.float32):
    U = U.astype(dtype, copy=False)
    dU = dU.astype(dtype, copy=False)
    out = np.empty((U.shape[0], M_PAIRS), dtype=dtype)
    r2 = dtype(np.sqrt(2.0))
    for p in range(N):
        a = _ROW_START[p]
        out[:, a : a + p] = r2 * (dU[:, p : p + 1] * U[:, :p] + U[:, p : p + 1] * dU[:, :p])
        out[:, a + p] = 2.0 * U[:, p] * dU[:, p]
    return out


class DenseVarPro:
    def __init__(self, M, T, reg=1e-8):
        self.M, self.T, self.reg = M, T, reg

    def linearize(self, U):
        T = self.T
        Ph64 = phi_fast(U, np.float64)
        A = Ph64 @ T.Y64
        Ph = Ph64.astype(T.dtype)
        P = gram2(U)
        P[np.diag_indices(self.M)] += self.reg
        cf = sla.cho_factor(P, lower=True, check_finite=False)
        C64 = sla.cho_solve(cf, A, check_finite=False)
        C = C64.astype(T.dtype)
        R = T.Y - Ph.T @ C
        r2 = np.einsum("pk,pk->k", R, R, optimize=True).astype(np.float64)
        RtR = (R.T @ R).astype(np.float64)
        f = 2.0 * float(np.dot(T.lam, r2)) - float(np.sum(RtR * RtR))
        W = A.T @ C64
        CW = (C64 @ W).astype(T.dtype)
        g = -4.0 * (CW @ R.T)
        gu = apply_voigt_grad(g, U).astype(np.float64)
        gu -= U * np.sum(gu * U, axis=1, keepdims=True)
        sig = (C64 * T.lam[None, :]) @ C64.T
        Sinv = sla.cho_solve(cf, np.eye(self.M), check_finite=False)
        sq = np.sqrt(T.lam).astype(T.dtype)
        Rw = R * sq[None, :]  # M_PAIRS x K, residual weighted by sqrt(lambda)
        self.cache = dict(U=U, Ph=Ph, cf=cf, Sig=sig.astype(T.dtype), sdiag=np.diag(sig).copy(),
                          Rw=Rw, Sinv=Sinv.astype(T.dtype), sinv_diag=np.diag(Sinv).copy(),
                          rdiag=None)
        return f, gu

    def value(self, U):
        T = self.T
        Ph64 = phi_fast(U, np.float64)
        A = Ph64 @ T.Y64
        Ph = Ph64.astype(T.dtype)
        P = gram2(U)
        P[np.diag_indices(self.M)] += self.reg
        cf = sla.cho_factor(P, lower=True, check_finite=False)
        C = sla.cho_solve(cf, A, check_finite=False).astype(T.dtype)
        R = T.Y - Ph.T @ C
        r2 = np.einsum("pk,pk->k", R, R, optimize=True).astype(np.float64)
        RtR = (R.T @ R).astype(np.float64)
        return 2.0 * float(np.dot(T.lam, r2)) - float(np.sum(RtR * RtR))

    def jtj(self, dU):
        """2 D^T (I-P) dPhi^T Sigma  (rows = atoms)."""
        c = self.cache
        U, Ph = c["U"], c["Ph"]
        dPh = dphi_fast(U, dU, self.T.dtype)
        Tm = c["Sig"] @ dPh  # M x M_PAIRS
        coef = sla.cho_solve(c["cf"], (Ph @ Tm.T).astype(np.float64), check_finite=False)
        Tm -= coef.T.astype(self.T.dtype) @ Ph
        # second Golub-Pereyra term: Phi^+ (dPhi R), mutually orthogonal to the first
        dR = dPh @ c["Rw"]  # M x K
        Tm += (c["Sinv"] @ dR) @ c["Rw"].T
        out = 2.0 * apply_voigt_grad(Tm, U).astype(np.float64)
        out -= U * np.sum(out * U, axis=1, keepdims=True)
        return out


def pcg(op, b, prec, maxit, tol):
    x = np.zeros_like(b)
    r = b.copy()
    z = prec(r)
    p = z.copy()
    rz = float(np.sum(r * z))
    b_norm = np.linalg.norm(b)
    for it in range(1, maxit + 1):
        Ap = op(p)
        pAp = float(np.sum(p * Ap))
        if pAp <= 0:
            break
        a = rz / pAp
        x += a * p
        r -= a * Ap
        if np.linalg.norm(r) <= tol * b_norm:
            break
        z = prec(r)
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, it


def lm(U0, T, iters=100, minutes=20, cg_max=30, cg_tol=0.1, mu0=1e-2, save=None, log=True, label="lm"):
    M = U0.shape[0]
    vp = DenseVarPro(M, T)
    U = unit_rows(U0)
    f, g = vp.linearize(U)
    mu = mu0
    nu = 2.0
    t0 = time.time()
    for it in range(1, iters + 1):
        sdiag = np.maximum(vp.cache["sdiag"], 0.0)
        Rw = vp.cache["Rw"]
        r2 = float(np.sum(Rw.astype(np.float64) ** 2)) / N
        sdiag = sdiag + vp.cache["sinv_diag"] * r2
        floor = 0.05 * np.median(sdiag) + 1e-12
        D = 4.0 * (sdiag + floor)
        damp = mu * D[:, None]

        def op(v):
            return vp.jtj(v) + damp * v

        def prec(r):
            z = r / (D[:, None] * (1.0 + mu))
            z -= U * np.sum(z * U, axis=1, keepdims=True)
            return z

        step, ncg = pcg(op, -0.5 * g, prec, cg_max, cg_tol)
        Un = unit_rows(U + step)
        fn = vp.value(Un)
        # predicted reduction of ||F||^2: -(g.s + s.H.s), with H s ~= -g/2 - damp*s from CG
        pred = -(float(np.sum(g * step)) * 0.5) + float(np.sum(damp * step * step))
        rho = (f - fn) / max(pred, 1e-300)
        if fn < f:
            U = Un
            f, g = vp.linearize(U)
            mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
            nu = 2.0
        else:
            mu *= nu
            nu *= 2.0
        e = np.sqrt(max(f + T.tail2, 0.0)) * 1e3
        if log:
            print(f"  [{label}] LM {it:3d} err2~{e:9.3f} mHa  cg={ncg:2d} mu={mu:.2e} rho={rho:6.2f} ({time.time()-t0:.0f}s)", flush=True)
        if save and it % 5 == 0:
            np.savez(save, U=U, M=M, err_surrogate=e)
        if time.time() - t0 > minutes * 60:
            break
    return U


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("M", type=int)
    ap.add_argument("--init-file", required=True)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--rank", type=int, default=400)
    ap.add_argument("--cg", type=int, default=30)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    T = Target(args.rank, np.float32)
    U0 = np.load(args.init_file)["U"].reshape(-1, N)[: args.M]
    if U0.shape[0] < args.M:
        rng = np.random.default_rng(0)
        U0 = np.vstack([U0, unit_rows(rng.standard_normal((args.M - U0.shape[0], N)))])
    U = lm(U0, T, iters=args.iters, minutes=args.minutes, cg_max=args.cg, save=WORK / f"s02_dense_{args.tag}.npz", label=args.tag)
    err = dense_exact_error(U, load_problem()["G"])
    print(f"M={args.M} FINAL exact err2 = {err*1e3:.3f} mHa")
    np.savez(WORK / f"s02_dense_{args.tag}.npz", U=U, M=args.M, err=err)
    dump_json(WORK / f"s02_dense_{args.tag}.json", {"M": args.M, "err2_mHa": err * 1e3, "solver": "LM", "init": args.init_file})
