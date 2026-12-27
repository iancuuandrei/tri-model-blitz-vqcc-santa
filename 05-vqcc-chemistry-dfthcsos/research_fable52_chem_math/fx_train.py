"""CPU-light continuous DF-THC trainer on the real FeMoCo M_pack (L-BFGS + exact block weight solves).

Objective (two-body only, what `error_2` measures):
    f(v, w) = || M - sum_rho Y_rho^T Y_rho ||_F^2,   Y_rho = w_rho^T P(v_rho)      (C x 2926)

M is used through its positive eigen-factor  M_K = F^T F  (K leading positive eigenpairs, default 800:
||M - M_800||_F = 0.30 mHa, of which 0.2977 mHa is the single negative eigenvalue that no PSD model can
represent), so one loss+gradient costs ~3 GFlop instead of ~20:

    f = sum_k lam_k^2 - 2 ||F Y^T||^2 + ||Y Y^T||^2 (+ const),   grad_Y = 4 (Y Y^T) Y - 4 (Y F^T) F

Exact e2 against the full M is always re-measured at the end with fx_common.e2_of.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

import fx_common as fx
from fx_frame import Frames


class LowRankTarget:
    def __init__(self, k: int = 800):
        w, v = fx.eig_mpack()
        w, v = w[::-1], v[:, ::-1]
        k = min(k, int((w > 0).sum()))
        self.f = (v[:, :k].astype(np.float64) * np.sqrt(w[:k])).T.copy()      # (K, 2926)
        self.const = float(np.sum(w[:k] ** 2))
        self.tail2 = float(np.sum(w[k:] ** 2))


def _grad_u_from_gp(gp: np.ndarray, u: np.ndarray) -> np.ndarray:
    """d f / d u_b = 2 Gamma_b u_b where Gamma_b = unpack(gp_b) (off-diagonals carry 1/sqrt 2)."""
    b = u.shape[0]
    g3 = np.zeros((b, fx.N, fx.N))
    vals = gp / fx.PAIR_SCALE                    # diag: g, offdiag: g / sqrt2
    g3[:, fx.TRIL_P, fx.TRIL_Q] = vals
    g3[:, fx.TRIL_Q, fx.TRIL_P] = vals
    return 2.0 * np.einsum("bpq,bq->bp", g3, u)


_IDX = fx.TRIL_P * fx.N + fx.TRIL_Q          # flat index of (p, q), p >= q, in a 76 x 76 matrix
_IDX_T = fx.TRIL_Q * fx.N + fx.TRIL_P


class Trainer:
    def __init__(self, target: LowRankTarget, R: int, B: int, C: int, tie: np.ndarray | None = None):
        """tie: optional (R, B) integer array; slot (rho, b) uses distinct vector tie[rho, b] (vector sharing)."""
        self.t, self.R, self.B, self.C = target, R, B, C
        self.tie = None if tie is None else np.asarray(tie, dtype=np.int64).reshape(-1)
        self.nd = R * B if tie is None else int(self.tie.max()) + 1          # number of distinct vectors
        self.nv = self.nd * fx.N
        self.evals = 0

    def split(self, x):
        v = x[: self.nv].reshape(self.nd, fx.N)
        w = x[self.nv:].reshape(self.R, self.B, self.C)
        return v, w

    def join(self, v, w):
        return np.concatenate([np.asarray(v).reshape(-1), w.ravel()])

    def expand(self, vd):
        """Distinct vectors (nd, 76) -> per-slot frames (R, B, 76)."""
        vd = np.asarray(vd).reshape(self.nd, fx.N)
        full = vd if self.tie is None else vd[self.tie]
        return full.reshape(self.R, self.B, fx.N)

    def loss_grad(self, x):
        self.evals += 1
        vd, w = self.split(x)
        R, B, C = self.R, self.B, self.C
        rb = R * B
        nrm_d = np.linalg.norm(vd, axis=1, keepdims=True)
        ud = vd / nrm_d
        uf = ud if self.tie is None else ud[self.tie]
        outer = (uf[:, :, None] * uf[:, None, :]).reshape(rb, fx.N * fx.N)
        p3 = (np.take(outer, _IDX, axis=1) * fx.PAIR_SCALE).reshape(R, B, fx.NPAIR)
        del outer
        y = np.matmul(w.transpose(0, 2, 1), p3).reshape(R * C, fx.NPAIR)       # (RC, 2926)
        fy = self.t.f @ y.T                                                      # (K, RC)
        yy = y @ y.T                                                             # (RC, RC)
        loss = self.t.const - 2.0 * float(np.sum(fy * fy)) + float(np.sum(yy * yy))
        gy3 = (4.0 * (yy @ y) - 4.0 * (fy.T @ self.t.f)).reshape(R, C, fx.NPAIR)
        gw = np.matmul(p3, gy3.transpose(0, 2, 1))                               # (R, B, C)
        vals = np.matmul(w, gy3).reshape(rb, fx.NPAIR) / fx.PAIR_SCALE           # d f / d P, unpack scale
        g = np.zeros((rb, fx.N * fx.N))
        g[:, _IDX] = vals
        g[:, _IDX_T] = vals
        gu = 2.0 * np.matmul(g.reshape(rb, fx.N, fx.N), uf[:, :, None])[:, :, 0]
        if self.tie is not None:                                                 # accumulate over sharing slots
            gud = np.zeros((self.nd, fx.N))
            np.add.at(gud, self.tie, gu)
            gu = gud
        gv = (gu - ud * np.sum(gu * ud, axis=1, keepdims=True)) / nrm_d
        return loss, self.join(gv, gw)

    def e_mha(self, loss: float) -> float:
        return 1e3 * float(np.sqrt(max(loss + self.t.tail2, 0.0)))


def balance(v: np.ndarray, w: np.ndarray):
    """Gauge fix: unit vectors; per-group orthogonal rotation of the copies so w^T S w is diagonal-ish.

    The loss is invariant under w_rho -> w_rho O (O in O(C)); we pick the eigenbasis of w^T w, which
    orders the copies by weight and removes the rotational drift that slows quasi-Newton methods.
    """
    v = fx.unit(v)
    w2 = np.empty_like(w)
    for r in range(w.shape[0]):
        ev, o = np.linalg.eigh(w[r].T @ w[r])
        w2[r] = w[r] @ o[:, ::-1]
    return v, w2


def exact_weight_step(m: np.ndarray, v: np.ndarray, w: np.ndarray, sweeps: int = 60):
    """Exact (block-coordinate Eckart-Young) rank-C re-solve of the weights for the current frames."""
    fr = Frames(m, v)
    R, B, C = w.shape
    h0 = [fr.l[r].T @ (w[r] @ w[r].T) @ fr.l[r] for r in range(R)]
    hc, hist = fr.bcd(rank=C, init=h0, sweeps=sweeps)
    return fr.weights_from(hc, C), hist[0], hist[-1]


def train(m, v0, w0, iters=2000, rounds=1, weight_step=True, k=800, log=print, tag="", maxcor=30, target=None,
          tie=None):
    """L-BFGS on (v, w) in `rounds` restarts, each followed by an exact weight step.

    v0: (R, B, 76) frames, or (nd, 76) distinct vectors when `tie` (R, B) is given (vector sharing).
    Returns (v, w, history) with v in the same layout as v0.
    """
    R, B, C = w0.shape
    tgt = target or LowRankTarget(k)
    tr = Trainer(tgt, R, B, C, tie=tie)
    v = fx.unit(np.asarray(v0).reshape(tr.nd, fx.N))
    w = w0.copy()
    if tie is None:
        v, w = balance(v.reshape(R, B, fx.N), w)
        v = v.reshape(tr.nd, fx.N)
    hist = []
    t0 = time.time()
    e_start = 1e3 * fx.e2_of(m, tr.expand(v), w)
    log(f"[{tag}] start ({R},{B},{C}) distinct vectors {tr.nd}  e2 = {e_start:.4f} mHa")
    for rd in range(rounds):
        x0 = tr.join(v, w)
        last = [time.time()]

        def cb(xk):
            if time.time() - last[0] > 60:
                l, _ = tr.loss_grad(xk)
                log(f"[{tag}]   round {rd} evals {tr.evals} e2~{tr.e_mha(l):.4f} mHa  {time.time() - t0:.0f}s")
                last[0] = time.time()

        res = minimize(tr.loss_grad, x0, jac=True, method="L-BFGS-B", callback=cb,
                       options={"maxiter": iters, "maxcor": maxcor, "ftol": 1e-15, "gtol": 1e-12, "maxfun": int(iters * 1.3)})
        v, w = tr.split(res.x)
        v, w = fx.unit(v.copy()), w.copy()
        e_lb = 1e3 * fx.e2_of(m, tr.expand(v), w)
        e_ws = e_lb
        if weight_step:
            w_new, e_a, e_b = exact_weight_step(m, tr.expand(v), w)
            e_ws = 1e3 * fx.e2_of(m, tr.expand(v), w_new)
            if e_ws < e_lb:
                w = w_new
        hist.append({"round": rd, "evals": tr.evals, "e_lbfgs_mHa": e_lb, "e_after_weight_step_mHa": min(e_ws, e_lb),
                     "seconds": time.time() - t0, "nit": int(res.nit)})
        log(f"[{tag}] round {rd}: lbfgs {e_lb:.4f} -> weight step {min(e_ws, e_lb):.4f} mHa  nit {res.nit} evals {tr.evals} {time.time() - t0:.0f}s")
    out_v = v.reshape(R, B, fx.N) if tie is None else v
    return out_v, w, hist
