"""tlab.py -- trainer/quantizer laboratory for Council #4 (Fable chair).  CPU only, 2 BLAS threads, < 350 MB.

Reduced FeMoCo model: the pair block of the official shifted M_pack on the first n_sub orbitals
(n_sub = 24 -> 300 pairs, ||M_24||_F = 6.631208627599 Ha; same object as council_chem Round 1/2 labs).

Model (verifier ansatz, tied frames):
    Z   = pack(u_d u_d^T)            (N distinct unit vectors, N x npair)
    P_r = Z[tie[r]]                  (B x npair)      tie: (R, B) gather map
    Y_r = W_r^T P_r                  (C x npair)
    Mhat = sum_r Y_r^T Y_r = Z^T Lam Z,   Lam = sum_r A_r^T W_r W_r^T A_r   (N x N assembled PSD core)
    f = ||M - Mhat||_F^2,  e2 = sqrt(f)

Provides: exact loss/gradient, exact Gauss-Newton Hessian-vector product, kernel-space exact weight solve
(block Eckart-Young BCD = variable projection), Givens-tree chart (verifier semantics), LM-CG engine.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import itertools
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RES = HERE / "results"
CACHE.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
MPACK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_fable52_chem_math\cache\M_pack.npy")
N_FULL = 76


def load_m(n_sub: int = 24) -> np.ndarray:
    f = CACHE / f"m{n_sub}.npy"
    if f.exists():
        return np.load(f)
    full = np.load(MPACK, mmap_mode="r")
    tp, tq = np.tril_indices(N_FULL)
    sel = np.flatnonzero((tp < n_sub) & (tq < n_sub))
    m = np.empty((sel.size, sel.size))
    for i, s in enumerate(sel):
        m[i] = np.asarray(full[s])[sel]
    np.save(f, m)
    return m


def dump(name: str, obj) -> None:
    def default(o):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RES / name).write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- designs
def unshared(R, B):
    return np.arange(R * B).reshape(R, B)


def subset2(R, B):
    """Every vector in exactly 2 groups (classes = pairs of groups).  Same design as council_chem S2."""
    msz = B // (R - 1)
    tie = [[] for _ in range(R)]
    nid = 0
    for i, j in itertools.combinations(range(R), 2):
        ids = list(range(nid, nid + msz))
        nid += msz
        tie[i] += ids
        tie[j] += ids
    return np.array(tie)


def subset3(R, B):
    per = (R - 1) * (R - 2) // 2
    msz = B // per
    tie = [[] for _ in range(R)]
    nid = 0
    for trip in itertools.combinations(range(R), 3):
        ids = list(range(nid, nid + msz))
        nid += msz
        for g in trip:
            tie[g] += ids
    return np.array(tie)


def unit(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------------------------- model
class Model:
    def __init__(self, m: np.ndarray, tie: np.ndarray, C: int):
        self.m = m
        self.npair = m.shape[0]
        self.n = n = int(round((np.sqrt(8 * self.npair + 1) - 1) / 2))
        self.tp, self.tq = np.tril_indices(n)
        self.sc = np.where(self.tp == self.tq, 1.0, np.sqrt(2.0))
        self.idx, self.idx_t = self.tp * n + self.tq, self.tq * n + self.tp
        self.tie = np.asarray(tie)
        self.R, self.B = self.tie.shape
        self.C = C
        self.N = int(self.tie.max()) + 1
        scat = np.zeros((self.N, self.R * self.B))
        scat[self.tie.ravel(), np.arange(self.R * self.B)] = 1.0
        self.scat = scat
        self.mult = scat.sum(1)                      # multiplicity of each distinct vector
        self.m_norm2 = float(np.sum(m * m))
        self.nu, self.nw = self.N * n, self.R * self.B * C
        self.evals = 0
        self.hvps = 0

    # ---- packing
    def pack(self, U):
        return U[:, self.tp] * U[:, self.tq] * self.sc

    def dpack(self, U, dU):
        return (dU[:, self.tp] * U[:, self.tq] + U[:, self.tp] * dU[:, self.tq]) * self.sc

    def pull(self, g, U):
        """Pull packed-row gradients g (N, npair) back to u:  2 X_g u  (X_g = unpack(g / sc))."""
        n = self.n
        full = np.zeros((g.shape[0], n * n))
        vals = g / self.sc
        full[:, self.idx] = vals
        full[:, self.idx_t] = vals
        return 2.0 * np.einsum("dpq,dq->dp", full.reshape(-1, n, n), U)

    def core(self, U, W):
        Z = self.pack(U)
        P = Z[self.tie]
        Y = np.matmul(W.transpose(0, 2, 1), P).reshape(self.R * self.C, self.npair)
        return Z, P, Y

    def f(self, U, W):
        _, _, Y = self.core(U, W)
        E = self.m - Y.T @ Y
        return float(np.sum(E * E))

    def e2(self, U, W):
        return 1e3 * float(np.sqrt(max(self.f(U, W), 0.0)))

    def fg(self, U, W, project=True):
        """f, df/dU (tangent-projected if project), df/dW, cache."""
        R, B, C, npair = self.R, self.B, self.C, self.npair
        Z, P, Y = self.core(U, W)
        E = self.m - Y.T @ Y
        f = float(np.sum(E * E))
        GY = (-4.0 * (Y @ E)).reshape(R, C, npair)
        gW = np.matmul(P, GY.transpose(0, 2, 1))
        gZ = self.scat @ np.matmul(W, GY).reshape(R * B, npair)
        gU = self.pull(gZ, U)
        if project:
            gU -= U * np.sum(gU * U, axis=1, keepdims=True)
        self.evals += 1
        return f, gU, gW, (Z, P, Y, E)

    def hv(self, U, W, cache, dU, dW, project=True):
        """Gauss-Newton Hessian of f (= 2 J^T J) applied to (dU, dW).  dU must be tangent."""
        R, B, C, npair = self.R, self.B, self.C, self.npair
        Z, P, Y, _ = cache
        dY = np.zeros((R, C, npair))
        if dU is not None:
            dP = self.dpack(U, dU)[self.tie]
            dY += np.matmul(W.transpose(0, 2, 1), dP)
        if dW is not None:
            dY += np.matmul(dW.transpose(0, 2, 1), P)
        dY = dY.reshape(R * C, npair)
        T = dY.T @ Y
        D = T + T.T
        GY = (4.0 * (Y @ D)).reshape(R, C, npair)
        hW = np.matmul(P, GY.transpose(0, 2, 1))
        hZ = self.scat @ np.matmul(W, GY).reshape(R * B, npair)
        hU = self.pull(hZ, U)
        if project:
            hU -= U * np.sum(hU * U, axis=1, keepdims=True)
        self.hvps += 1
        return hU, hW

    def carriers(self, W, Y):
        """a_d = sum over slots of (G_r P_r)_b  (N, npair): the carrier of distinct vector d."""
        R, B, C, npair = self.R, self.B, self.C, self.npair
        return self.scat @ np.matmul(W, Y.reshape(R, C, npair)).reshape(R * B, npair)

    def diag_gn(self, U, W, cache):
        """Jacobi estimates of the GN Hessian diagonal: per-vector isotropic part for U, Kronecker diag for W."""
        Z, P, Y, _ = cache
        a2 = np.sum(self.carriers(W, Y) ** 2, axis=1)                     # ||a_d||^2
        dU = np.repeat(8.0 * a2[:, None], self.n, axis=1)
        y2 = np.sum(Y * Y, axis=1).reshape(self.R, 1, self.C)
        py = np.matmul(P, Y.reshape(self.R, self.C, self.npair).transpose(0, 2, 1))   # (R,B,C)
        dW = 4.0 * y2 + 4.0 * py * py
        return dU, np.broadcast_to(dW, (self.R, self.B, self.C)).copy()

    # ---- exact weights for fixed frames: kernel-space block Eckart-Young BCD (variable projection)
    def w_solve(self, U, W=None, sweeps=200, tol=1e-12, rtol=1e-10, rank=None):
        R, B, C, N = self.R, self.B, (self.C if rank is None else rank), self.N
        Z = self.pack(U)
        K = Z @ Z.T
        BM = Z @ self.m @ Z.T
        G = [np.zeros((B, B)) if W is None else W[r] @ W[r].T for r in range(R)]
        Lam = np.zeros((N, N))
        for r in range(R):
            t = self.tie[r]
            Lam[np.ix_(t, t)] += G[r]
        KLK = K @ Lam @ K
        fval = lambda: self.m_norm2 - 2.0 * float(np.sum(Lam * BM)) + float(np.sum(Lam * KLK))
        frames = []
        for r in range(R):
            t = self.tie[r]
            ev, V = np.linalg.eigh(K[np.ix_(t, t)])
            keep = ev > rtol * ev[-1]
            frames.append((V[:, keep], np.sqrt(ev[keep])))
        Wn = np.zeros((R, B, C))
        last = fval()
        for sweep in range(sweeps):
            for r in range(R):
                t = self.tie[r]
                V, sq = frames[r]
                Krr = K[np.ix_(t, t)]
                Tg = BM[np.ix_(t, t)] - (KLK[np.ix_(t, t)] - Krr @ G[r] @ Krr)
                Tw = (V.T @ Tg @ V) / sq[:, None] / sq[None, :]
                ev, V2 = np.linalg.eigh(0.5 * (Tw + Tw.T))
                ev, V2 = ev[::-1][:C], V2[:, ::-1][:, :C]
                Wt = V2 * np.sqrt(np.maximum(ev, 0.0))
                Wr = V @ (Wt / sq[:, None])
                if Wr.shape[1] < C:
                    Wr = np.pad(Wr, ((0, 0), (0, C - Wr.shape[1])))
                Gn = Wr @ Wr.T
                dG = Gn - G[r]
                Lam[np.ix_(t, t)] += dG
                KLK += K[:, t] @ dG @ K[t, :]
                G[r] = Gn
                Wn[r] = Wr
            cur = fval()
            if last - cur < tol * max(cur, 1e-300):
                break
            last = cur
        return Wn, max(cur, 0.0), sweep + 1

    def random_init(self, seed):
        rng = np.random.default_rng(seed)
        U = unit(rng.normal(size=(self.N, self.n)))
        W = 0.3 * np.sqrt(np.sqrt(self.m_norm2) / (self.R * self.C)) * rng.normal(size=(self.R, self.B, self.C))
        return U, W


# ---------------------------------------------------------------------------------------------- chart
def balanced_tree(n):
    """Log-depth Givens tree in the verifier's (parent, child) convention, root orbital 0."""
    out = []

    def rec(ids, depth):
        if len(ids) == 1:
            return
        h = (len(ids) + 1) // 2
        out.append((depth, ids[0], ids[h]))
        rec(ids[:h], depth + 1)
        rec(ids[h:], depth + 1)
    rec(list(range(n)), 0)
    out.sort(key=lambda e: e[0])
    return np.array([(p, c) for _, p, c in out], dtype=np.int64)


class Chart:
    def __init__(self, edges, bits=7):
        self.E = np.asarray(edges)
        self.n = len(edges) + 1
        self.bits = bits
        self.step = np.pi / 2 ** (bits - 1)

    def decode(self, th):
        N = th.shape[0]
        v = np.zeros((N, self.n))
        v[:, 0] = 1.0
        amp = np.empty_like(th)
        for k, (p, c) in enumerate(self.E):
            pv = v[:, p].copy()
            amp[:, k] = pv
            v[:, p] = np.cos(th[:, k]) * pv
            v[:, c] = np.sin(th[:, k]) * pv
        return v, amp

    def jac(self, th):
        """U (N, n), dU/dtheta (N, n, n-1), amp (N, n-1)."""
        N, n = th.shape[0], self.n
        v = np.zeros((N, n))
        v[:, 0] = 1.0
        J = np.zeros((N, n, n - 1))
        amp = np.empty_like(th)
        for k, (p, c) in enumerate(self.E):
            co, si = np.cos(th[:, k]), np.sin(th[:, k])
            pv = v[:, p].copy()
            Jp = J[:, p, :].copy()
            amp[:, k] = pv
            v[:, p] = co * pv
            v[:, c] = si * pv
            J[:, p, :] = co[:, None] * Jp
            J[:, c, :] = si[:, None] * Jp
            J[:, p, k] = -si * pv
            J[:, c, k] = co * pv
        return v, J, amp

    def encode(self, U):
        v = unit(np.asarray(U, dtype=np.float64)).copy()
        th = np.zeros((v.shape[0], self.n - 1))
        for k in range(self.n - 2, -1, -1):
            p, c = self.E[k]
            a, b = v[:, p].copy(), v[:, c].copy()
            th[:, k] = np.arctan2(b, a)
            v[:, p] = np.hypot(a, b)
            v[:, c] = 0.0
        return th

    def snap(self, th):
        return np.rint(th / self.step) * self.step


# ---------------------------------------------------------------------------------------------- problems
class ProbU:
    """x = (U on spheres, W).  Riemannian (embedded) gradient, GN HVP, retraction by normalisation."""

    def __init__(self, model: Model):
        self.md = model

    def split(self, x):
        md = self.md
        return x[:md.nu].reshape(md.N, md.n), x[md.nu:].reshape(md.R, md.B, md.C)

    def join(self, U, W):
        return np.concatenate([U.ravel(), W.ravel()])

    def fg(self, x):
        U, W = self.split(x)
        f, gU, gW, cache = self.md.fg(U, W)
        return f, self.join(gU, gW), cache

    def hv(self, x, cache, v):
        U, W = self.split(x)
        dU, dW = self.split(v)
        dU = dU - U * np.sum(dU * U, axis=1, keepdims=True)
        hU, hW = self.md.hv(U, W, cache, dU, dW)
        return self.join(hU, hW)

    def diag(self, x, cache):
        U, W = self.split(x)
        return self.join(*self.md.diag_gn(U, W, cache))

    def retract(self, x, s):
        U, W = self.split(x + s)
        return self.join(unit(U), W)

    def metric(self, x, cache, kron=True):
        """Block preconditioner M ~ GN Hessian: (apply M, apply M^-1).  kron: exact Kronecker block 4 K_rr (x) Y_r Y_r^T
        for the weights; U block = 8 ||a_d||^2 on the tangent space."""
        U, W = self.split(x)
        if not kron:
            dg = self.diag(x, cache)
            dg = np.maximum(dg, 1e-12 * float(dg.max()))
            return (lambda v: dg * v), (lambda v: v / dg)
        dU = self.md.diag_gn(U, W, cache)[0]
        return kron_metric(self.md, self, W, cache, np.maximum(dU, 1e-12 * float(dU.max())), None)


class ProbTheta:
    """x = (theta, W) in the Givens chart.  Optional free mask on angles and separable grid penalty.

    penalty kinds:  None | ('sin', lam)  -> sum lam_i (step/pi)^2 sin^2(pi theta_i / step)
                           ('quad', rho, centre) -> sum rho_i (theta_i - c_i)^2
    """

    def __init__(self, model: Model, chart: Chart):
        self.md, self.ch = model, chart
        self.nth = model.N * (model.n - 1)
        self.free = np.ones(self.nth, dtype=bool)
        self.pen = None
        self.w_free = True

    def split(self, x):
        md = self.md
        return x[:self.nth].reshape(md.N, md.n - 1), x[self.nth:].reshape(md.R, md.B, md.C)

    def join(self, th, W):
        return np.concatenate([th.ravel(), W.ravel()])

    def _pen(self, th):
        if self.pen is None:
            return 0.0, 0.0, 0.0
        if self.pen[0] == "sin":
            lam, st = self.pen[1], self.ch.step
            s = np.sin(np.pi * th / st)
            c = np.cos(np.pi * th / st)
            return float(np.sum(lam * (st / np.pi) ** 2 * s * s)), lam * (st / np.pi) * 2.0 * s * c, 2.0 * lam * c * c
        rho, cen = self.pen[1], self.pen[2]
        d = th - cen
        return float(np.sum(rho * d * d)), 2.0 * rho * d, 2.0 * rho * np.ones_like(th)

    def fg(self, x):
        th, W = self.split(x)
        U, J, amp = self.ch.jac(th)
        f, gU, gW, cache = self.md.fg(U, W, project=False)
        gth = np.einsum("dnk,dn->dk", J, gU)
        pv, pg, ph = self._pen(th)
        rho = getattr(self, "rho_neg", 0.0)          # optional price on negative group-core entries (wrong-sign tax)
        if rho and self.w_free:
            G = np.matmul(W, W.transpose(0, 2, 1))
            rt = np.sqrt(G * G + 1e-10)
            pv += rho * 0.5 * float(np.sum(rt - G))
            gW = gW + rho * 2.0 * np.matmul(0.5 * (G / rt - 1.0), W)
        g = self.join(gth + pg, gW if self.w_free else np.zeros_like(gW))
        g[:self.nth] *= self.free
        return f + pv, g, (cache, U, J, amp, ph, f)

    def hv(self, x, cache, v):
        th, W = self.split(x)
        mc, U, J, amp, ph, _ = cache
        vth, vW = self.split(v)
        vth = vth * self.free.reshape(vth.shape)
        dU = np.einsum("dnk,dk->dn", J, vth)
        hU, hW = self.md.hv(U, W, mc, dU, vW if self.w_free else None, project=False)
        hth = np.einsum("dnk,dn->dk", J, hU) + ph * vth
        out = self.join(hth, hW if self.w_free else np.zeros_like(hW))
        out[:self.nth] *= self.free
        return out

    def diag(self, x, cache):
        th, W = self.split(x)
        mc, U, J, amp, ph, _ = cache
        dU, dW = self.md.diag_gn(U, W, mc)
        dth = dU[:, :1] * amp * amp + ph
        return self.join(dth, dW)

    def retract(self, x, s):
        return x + s

    def metric(self, x, cache, kron=True):
        th, W = self.split(x)
        mc, U, J, amp, ph, _ = cache
        if not kron or not self.w_free:
            dg = self.diag(x, cache)
            dg = np.maximum(dg, 1e-12 * float(dg.max()))
            return (lambda v: dg * v), (lambda v: v / dg)
        dU = self.md.diag_gn(U, W, mc)[0]
        dth = dU[:, :1] * amp * amp + ph
        dth = np.maximum(dth, 1e-12 * float(dth.max()))
        return kron_metric(self.md, self, W, mc, dth, self.free.reshape(dth.shape))


def kron_metric(md, prob, W, mc, dfirst, mask):
    """M = blockdiag(diag(dfirst), {4 K_rr (x) Gam_r}) with eigen-factorised Kronecker inverses."""
    Z, P, Y, _ = mc
    R, B, C = md.R, md.B, md.C
    Y3 = Y.reshape(R, C, md.npair)
    kv, kV, gv, gV = [], [], [], []
    for r in range(R):
        a, b = np.linalg.eigh(P[r] @ P[r].T)
        c, d = np.linalg.eigh(Y3[r] @ Y3[r].T)
        kv.append(np.maximum(a, 1e-6 * a[-1]))
        kV.append(b)
        gv.append(np.maximum(c, 1e-6 * c[-1]))
        gV.append(d)
    kv, kV, gv, gV = np.array(kv), np.array(kV), np.array(gv), np.array(gV)
    den = 4.0 * kv[:, :, None] * gv[:, None, :]

    def mf(v):
        a, w = prob.split(v)
        t = np.matmul(np.matmul(kV.transpose(0, 2, 1), w), gV) * den
        out = prob.join(dfirst * a if mask is None else dfirst * a * mask, np.matmul(np.matmul(kV, t), gV.transpose(0, 2, 1)))
        return out

    def mi(v):
        a, w = prob.split(v)
        t = np.matmul(np.matmul(kV.transpose(0, 2, 1), w), gV) / den
        out = prob.join(a / dfirst if mask is None else a / dfirst * mask, np.matmul(np.matmul(kV, t), gV.transpose(0, 2, 1)))
        return out
    return mf, mi


# ---------------------------------------------------------------------------------------------- LM-CG
def pcg(apply, b, minv, kmax, tol):
    x = np.zeros_like(b)
    r = b.copy()
    z = minv(r)
    p = z.copy()
    rz = float(r @ z)
    b2 = rz
    it = 0
    for it in range(1, kmax + 1):
        ap = apply(p)
        pap = float(p @ ap)
        if pap <= 0:
            break
        al = rz / pap
        x += al * p
        r -= al * ap
        z = minv(r)
        rz_new = float(r @ z)
        if rz_new < tol * tol * b2:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, it


def lmcg(prob, x, iters, lam=1e-2, cg_max=40, cg_tol=0.05, tmax=None, hist=None, ftol=0.0, verbose=0, kron=True):
    """Levenberg-Marquardt with truncated preconditioned CG on the exact GN operator (Nielsen damping)."""
    t0 = time.time()
    f, g, cache = prob.fg(x)
    nu = 2.0
    stall = 0
    for it in range(iters):
        mf, mi = prob.metric(x, cache, kron)
        lam_c = lam
        s, k = pcg(lambda v: prob.hv(x, cache, v) + lam_c * mf(v), -g, lambda r: mi(r) / (1.0 + lam_c), cg_max, cg_tol)
        hs = prob.hv(x, cache, s)
        pred = -float(g @ s) - 0.5 * float(s @ hs)
        xn = prob.retract(x, s)
        fn, gn, cn = prob.fg(xn)
        rho = (f - fn) / max(pred, 1e-300)
        if fn < f and np.isfinite(fn):
            rel = (f - fn) / max(f, 1e-300)
            x, f, g, cache = xn, fn, gn, cn
            lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
            lam = max(lam, 1e-9)
            nu = 2.0
            stall = stall + 1 if rel < ftol else 0
        else:
            lam *= nu
            nu *= 2.0
            stall += 1
        if hist is not None:
            hist.append((it + 1, time.time() - t0, f))
        if verbose and (it + 1) % verbose == 0:
            print(f"   lm {it + 1:5d} f {f:.6e} e {1e3 * np.sqrt(max(f, 0)):.3f} lam {lam:.2e} cg {k}", flush=True)
        if (tmax is not None and time.time() - t0 > tmax) or lam > 1e12 or (ftol and stall >= 8):
            break
    return x, f


# ---------------------------------------------------------------------------------------------- baselines
def adam(prob, x, steps, lr, hist=None, every=50, b1=0.9, b2=0.999, cosine=True):
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    t0 = time.time()
    best = (np.inf, x)
    for t in range(1, steps + 1):
        f, g, _ = prob.fg(x)
        if f < best[0]:
            best = (f, x.copy())
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        lr_t = lr * (0.5 * (1 + np.cos(np.pi * t / steps)) if cosine else 1.0)
        x = prob.retract(x, -lr_t * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-12))
        if hist is not None and t % every == 0:
            hist.append((t, time.time() - t0, best[0]))
    f, _, _ = prob.fg(x)
    return (x, f) if f < best[0] else (best[1], best[0])


def lbfgs(prob, x, iters, hist=None, maxcor=40):
    """SciPy L-BFGS-B on the flat vector (U rows are re-normalised inside the objective: scale gauge)."""
    from scipy.optimize import minimize
    t0 = time.time()
    md = prob.md
    is_u = isinstance(prob, ProbU)
    count = [0]

    def fun(z):
        if is_u:
            V = z[:md.nu].reshape(md.N, md.n)
            nrm = np.linalg.norm(V, axis=1, keepdims=True)
            xx = np.concatenate([(V / nrm).ravel(), z[md.nu:]])
            f, g, _ = prob.fg(xx)
            g = g.copy()
            g[:md.nu] = (g[:md.nu].reshape(md.N, md.n) / nrm).ravel()
        else:
            f, g, _ = prob.fg(z)
        count[0] += 1
        if hist is not None:
            hist.append((count[0], time.time() - t0, f))
        return f, g
    res = minimize(fun, x, jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": maxcor, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)})
    z = res.x
    if is_u:
        U = unit(z[:md.nu].reshape(md.N, md.n))
        z = np.concatenate([U.ravel(), z[md.nu:]])
    return z, float(res.fun)


def plbfgs(prob, x, iters, mem=15, update=50, tmax=None, hist=None, kron=True, clock=time.time):
    """L-BFGS with the block (Kronecker) preconditioner as H0, refreshed every `update` iterations (wave-12 style)."""
    t0 = clock()
    f, g, cache = prob.fg(x)
    mf, mi = prob.metric(x, cache, kron)
    S, Yv, rho = [], [], []
    for it in range(iters):
        q = g.copy()
        al = []
        for s_, y_, r_ in zip(reversed(S), reversed(Yv), reversed(rho)):
            a = r_ * float(s_ @ q)
            al.append(a)
            q -= a * y_
        d = mi(q)
        if S:
            gam = float(S[-1] @ Yv[-1]) / max(float(Yv[-1] @ mi(Yv[-1])), 1e-300)
            d *= min(max(gam, 1e-6), 10.0)
        for (s_, y_, r_), a in zip(zip(S, Yv, rho), reversed(al)):
            d += (a - r_ * float(y_ @ d)) * s_
        slope = -float(d @ g)
        if slope >= 0:
            S, Yv, rho = [], [], []
            d = mi(g)
            slope = -float(d @ g)
        t = 1.0
        ok = False
        for _ in range(60):
            xn = prob.retract(x, -t * d)
            fn, gn, cn = prob.fg(xn)
            if np.isfinite(fn) and fn <= f + 1e-4 * t * slope:
                ok = True
                break
            t *= 0.5
        if not ok:
            if not S:
                break
            S, Yv, rho = [], [], []
            continue
        s_, y_ = xn - x, gn - g
        sy = float(s_ @ y_)
        if sy > 1e-20:
            S.append(s_)
            Yv.append(y_)
            rho.append(1.0 / sy)
            if len(S) > mem:
                S.pop(0), Yv.pop(0), rho.pop(0)
        x, f, g, cache = xn, fn, gn, cn
        if hist is not None:
            hist.append((it + 1, clock() - t0, f))
        if (it + 1) % update == 0:
            mf, mi = prob.metric(x, cache, kron)
        if tmax is not None and clock() - t0 > tmax:
            break
    return x, f


# ---------------------------------------------------------------------------------------------- regularised problem
def tree_nodes(chart):
    """(memb, depth): memb[k, p] = 1 if leaf p lies under the node split by edge k; depth_p = #edges on the path."""
    n = chart.n
    memb = np.array([(chart.decode(chart.encode(np.eye(n)[p:p + 1]))[1][0] ** 2 > 0.5) for p in range(n)]).T.astype(float)
    return memb, memb.sum(0)


class ProbUReg(ProbU):
    """f + c * T(U, W) + tau * sum_nodes sqrt(mass + eps^2), optional frozen support mask.

    T = 4 sum_d ||a_d||^2 A(u_d), A(u) = sum_p u_p^2 depth_p: (12 / D^2) x expected first-order error of independent
    rounding at grid step D (noise-aware training);  the tau term is the tree-structured group lasso (dead cells)."""

    def __init__(self, model, chart, c=0.0, tau=0.0, mask=None, eps=1e-3):
        super().__init__(model)
        self.memb, self.depth = tree_nodes(chart)
        self.nodes = np.vstack([self.memb, np.eye(chart.n)])
        self.c, self.tau, self.mask, self.eps = c, tau, mask, eps

    def noise_T(self, U, W, cache, grad=True):
        md = self.md
        Z, P, Y, _ = cache
        R, B, C = md.R, md.B, md.C
        Y3 = Y.reshape(R, C, md.npair)
        Acar = md.carriers(W, Y)
        a2 = np.sum(Acar * Acar, axis=1)
        Ad = (U * U) @ self.depth
        val = 4.0 * float(np.sum(a2 * Ad))
        if not grad:
            return val
        GQ = (md.scat.T @ (8.0 * Ad[:, None] * Acar)).reshape(R, B, md.npair)
        gW = np.matmul(GQ, Y3.transpose(0, 2, 1))
        gY3 = np.matmul(W.transpose(0, 2, 1), GQ)
        gW += np.matmul(P, gY3.transpose(0, 2, 1))
        gZ = md.scat @ np.matmul(W, gY3).reshape(R * B, md.npair)
        gU = md.pull(gZ, U) + 8.0 * a2[:, None] * U * self.depth[None, :]
        return val, gU, gW

    def fg(self, x):
        f, g, cache = super().fg(x)
        U, W = self.split(x)
        gU = np.zeros_like(U)
        gW = np.zeros_like(W)
        if self.c:
            val, gU, gW = self.noise_T(U, W, cache)
            f += self.c * val
            gU *= self.c
            gW *= self.c
        if self.tau:
            rt = np.sqrt((U * U) @ self.nodes.T + self.eps ** 2)
            f += self.tau * float(np.sum(rt) - self.eps * rt.size)
            gU = gU + self.tau * ((1.0 / rt) @ self.nodes) * U
        gU -= U * np.sum(gU * U, axis=1, keepdims=True)
        g = g + self.join(gU, gW)
        if self.mask is not None:
            g[:self.md.nu] *= self.mask.ravel()
        return f, g, cache

    def retract(self, x, s):
        U, W = self.split(x + s)
        if self.mask is not None:
            U = U * self.mask
        return self.join(unit(U), W)


# ---------------------------------------------------------------------------------------------- dense reduced Hessian
def reduced_hessian(PT, x):
    """Dense GN Hessian of f in theta after exact elimination of W:  S = H_tt - H_tw H_ww^+ H_wt  (lab scale only).
    Returns (S, trace of H_tt).  Peak RAM ~ 8 (nw^2 + nw nth + nth^2) bytes."""
    from scipy.linalg import cholesky, solve_triangular
    _, _, cache = PT.fg(x)
    nth, nw = PT.nth, PT.md.nw
    v = np.zeros(nth + nw)
    Hww = np.empty((nw, nw))
    for j in range(nw):
        v[nth + j] = 1.0
        Hww[:, j] = PT.hv(x, cache, v)[nth:]
        v[nth + j] = 0.0
    Hww = 0.5 * (Hww + Hww.T)
    Hww[np.diag_indices(nw)] += 1e-10 * float(np.trace(Hww)) / nw
    L = cholesky(Hww, lower=True, overwrite_a=True)
    del Hww
    S = np.empty((nth, nth))
    V = np.empty((nw, nth))
    for i in range(nth):
        v[i] = 1.0
        col = PT.hv(x, cache, v)
        v[i] = 0.0
        S[:, i] = col[:nth]
        V[:, i] = col[nth:]
    S = 0.5 * (S + S.T)
    tr_marg = float(np.trace(S))
    V = solve_triangular(L, V, lower=True, overwrite_b=True, check_finite=False)
    del L
    for a in range(0, nth, 256):
        S[:, a:a + 256] -= V.T @ V[:, a:a + 256]
    del V
    return 0.5 * (S + S.T), tr_marg
