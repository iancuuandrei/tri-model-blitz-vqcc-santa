"""GPU fit of the block-diagonal (R, B, C) model: joint preconditioned L-BFGS on (U, w)
with periodic exact block-coordinate re-solve of the cores.

usage: gpuvenv/Scripts/python.exe gpu_block.py R B C --init {random,dense:FILE,file:FILE} ...
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import cupy as cp

from gpu_core import BlockJoint, GTarget, bcd_core, cphi, unit_np
from lbfgs import lbfgs


class Fitter:
    def __init__(self, R, B, C, T: GTarget, mu=0.0):
        self.R, self.B, self.C, self.T = R, B, C, T
        self.M = R * B
        self.obj = BlockJoint(R, B, C, T, mu=mu)
        self.norm = None

    def fg(self, x):
        V, w = self.obj.split(x)
        U, nrm, Ph, wg, Z = self.obj.forward(V, w)
        E = Z.T @ Z
        E -= self.T.G
        f = float(cp.vdot(E, E))
        dZ = 4.0 * (Z @ E)
        del E
        dZr = dZ.reshape(self.R, self.C, M_PAIRS)
        gw = cp.matmul(Ph, cp.swapaxes(dZr, 1, 2))
        gPh = cp.matmul(wg, dZr).reshape(self.M, M_PAIRS)
        from gpu_core import cvgrad

        gu = cvgrad(gPh, U).astype(cp.float64)
        gu -= U * cp.sum(gu * U, axis=1, keepdims=True)
        gu /= nrm
        err2 = f
        if self.obj.mu:
            f += self.obj.mu * float(cp.sum(wg * wg))
            gw = gw + 2.0 * self.obj.mu * wg
        # Gauss-Newton scales: atom i -> ||(K Phi)_i||^2, copy (r,c) -> ||z_rc||^2
        Zr = Z.reshape(self.R, self.C, M_PAIRS)
        y = cp.matmul(wg, Zr)  # (R, B, P) = K Phi per atom
        du = cp.sum(y.astype(cp.float32) ** 2, axis=2).ravel()
        dw = cp.sum(Zr**2, axis=2)  # (R, C)
        self.norm = (cp.asnumpy(du).astype(np.float64), cp.asnumpy(dw).astype(np.float64))
        self.err2 = err2
        return f, np.concatenate([cp.asnumpy(gu).ravel(), cp.asnumpy(gw).astype(np.float64).ravel()])

    def metric(self, x):
        du, dw = self.norm
        du = du + 0.02 * np.median(du) + 1e-8
        dw = dw + 0.02 * np.median(dw) + 1e-8
        Du = np.repeat(1.0 / (4.0 * du), N)
        Dw = np.repeat(1.0 / (4.0 * dw), self.B, axis=0)  # (R*B, C)
        Dw = np.repeat(1.0 / (4.0 * dw)[:, None, :], self.B, axis=1)
        return np.concatenate([Du, Dw.ravel()])

    def resolve_w(self, U, w, sweeps=20):
        wn, err = bcd_core(U, self.R, self.B, self.C, self.T, w0=w, sweeps=sweeps)
        return wn, err

    def optimize(self, U, w, iters=3000, minutes=5, tag="", log=500, resolve_every=0, save=None, t0=None, verbose=True):
        t0 = t0 or time.time()
        x = self.obj.join(unit_np(U.reshape(self.M, N)), w)
        rounds = max(1, iters // resolve_every) if resolve_every else 1
        per = iters // rounds
        for rd in range(rounds):
            def cb(it, x, f, ok=True):
                if verbose and it % log == 0:
                    print(f"  [{tag}] it {rd*per+it:6d} err~{np.sqrt(self.err2)*1e3:9.3f} mHa ({time.time()-t0:.0f}s){'' if ok else ' LSfail'}", flush=True)
                    if save:
                        V, wv = self.obj.split(x)
                        np.savez(save, U=unit_np(V).reshape(self.R, self.B, N), w=wv, err_mha=np.sqrt(self.err2) * 1e3)
                return time.time() - t0 > minutes * 60

            x, f, g = lbfgs(self.fg, x, iters=per, mem=60, metric=self.metric, refresh=500, callback=cb)
            V, wv = self.obj.split(x)
            U_, w_ = unit_np(V), wv
            if resolve_every and rd < rounds - 1:
                w_, _ = self.resolve_w(U_, w_, sweeps=10)
                x = self.obj.join(U_, w_)
            if time.time() - t0 > minutes * 60:
                break
        U = unit_np(V).reshape(self.R, self.B, N)
        return U, wv


def balance_gauge(U, w):
    """Rotate each group's copies so that the modes are orthogonal (O(C) gauge) and ordered."""
    R, B, C = w.shape
    Ug = cp.asarray(unit_np(U.reshape(R * B, N)))
    Ph = cphi(Ug).reshape(R, B, M_PAIRS)
    wg = cp.asarray(w)
    for r in range(R):
        Z = wg[r].T @ Ph[r]
        ev, Q = cp.linalg.eigh(Z @ Z.T)
        wg[r] = wg[r] @ Q[:, ::-1]
    return cp.asnumpy(wg)


def parse_init(spec, R, B, C, T, seed=0):
    import inits

    rng = np.random.default_rng(seed)
    if spec == "random":
        U = unit_np(rng.standard_normal((R * B, N))).reshape(R, B, N)
        w = None
    elif spec.startswith("dense:"):
        U = inits.from_dense(np.load(spec[6:])["U"], R, B, seed=seed)
        w = None
    elif spec.startswith("file:"):
        d = np.load(spec[5:])
        U, w = d["U"], d["w"] if "w" in d.files else None
        if U.shape[:2] != (R, B):
            from compress import prune

            U, w = prune(U, w, R, B)
        if w is not None and w.shape[2] != C:
            w = None
    elif spec == "baseline":
        from compress import baseline_factors, prune

        U, w = baseline_factors()
        U, w = prune(U, w, R, B)
        w = None
    else:
        raise ValueError(spec)
    if w is None:
        w, err = bcd_core(U, R, B, C, T, sweeps=15)
    return U, w


def fit(R, B, C, T, init="random", iters=4000, minutes=5, seed=0, tag=None, mu=0.0, resolve_every=1000, verbose=True):
    t0 = time.time()
    tag = tag or f"{R}x{B}x{C}_{init.split(':')[0]}_s{seed}"
    U, w = parse_init(init, R, B, C, T, seed)
    F = Fitter(R, B, C, T, mu=mu)
    e0 = F.obj.error(U, w)
    if verbose:
        print(f"[{tag}] init err {e0*1e3:.3f} mHa ({time.time()-t0:.0f}s)", flush=True)
    U, w = F.optimize(U, w, iters=iters, minutes=minutes, tag=tag, resolve_every=resolve_every, save=WORK / f"s03g_{tag}.ckpt.npz", t0=t0, verbose=verbose)
    w, _ = bcd_core(U, R, B, C, T, w0=w, sweeps=30)
    err = F.obj.error(U, w)
    print(f"[{tag}] FINAL exact err2 = {err*1e3:.3f} mHa ({time.time()-t0:.0f}s)", flush=True)
    np.savez(WORK / f"s03g_{tag}.npz", U=U, w=w, err2=err)
    dump_json(WORK / f"s03g_{tag}.json", {"shape": [R, B, C], "init": init, "seed": seed, "err2_mHa": err * 1e3, "seconds": time.time() - t0, "mu": mu})
    return U, w, err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int)
    ap.add_argument("B", type=int)
    ap.add_argument("C", type=int)
    ap.add_argument("--init", default="random")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=500)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    T = GTarget(args.rank, with_G=True)
    fit(args.R, args.B, args.C, T, init=args.init, iters=args.iters, minutes=args.minutes, seed=args.seed, tag=args.tag, mu=args.mu)
