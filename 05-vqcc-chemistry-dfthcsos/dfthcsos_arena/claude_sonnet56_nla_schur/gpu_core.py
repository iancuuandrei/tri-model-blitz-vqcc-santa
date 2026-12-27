"""GPU (CuPy) kernels for the block-diagonal and dense-core symmetric THC fits.

Run with the workspace virtualenv:  gpuvenv/Scripts/python.exe <script>
"""
from __future__ import annotations

from nla_common import *  # noqa: F401,F403  (thread env + numpy)

import cupy as cp
from cupyx.scipy.linalg import solve_triangular as cp_solve_tri

PAIR = np.zeros((N, N), dtype=np.int64)
PAIR[ROWS, COLS] = np.arange(M_PAIRS)
PAIR[COLS, ROWS] = np.arange(M_PAIRS)

cROWS = cp.asarray(ROWS)
cCOLS = cp.asarray(COLS)
cPAIR_FLAT = cp.asarray(PAIR.ravel())


def cscale(dtype):
    return cp.asarray(VSCALE, dtype=dtype)


class GTarget:
    """G on the GPU (float32 + float64) and its rank-K square root."""

    def __init__(self, rank=500, with_G=True):
        lam, V = load_eig()
        self.lam_all = lam
        lamK = np.maximum(lam[:rank], 0.0)
        Y = V[:, :rank] * np.sqrt(lamK)
        self.rank = rank
        self.lam = cp.asarray(lamK)
        self.Y64 = cp.asarray(Y)
        self.Y = self.Y64.astype(cp.float32)
        self.normY2 = float(np.sum(lamK**2))
        self.tail2 = float(np.sum(lam**2) - np.sum(lamK**2))
        if with_G:
            G = load_problem()["G"]
            self.G64 = cp.asarray(G)
            self.G = self.G64.astype(cp.float32)
            self.normG2 = float(np.sum(G * G))


def cphi(U, dtype=None):
    """voigt(u u^T) rows; U is (..., N) -> (..., M_PAIRS)."""
    dtype = dtype or U.dtype
    out = U[..., cROWS] * U[..., cCOLS]
    out *= cscale(out.dtype)
    return out.astype(dtype, copy=False)


def cvgrad(g, U):
    """2 S_i u_i for every row i: the pull-back of <g_i, voigt(u_i u_i^T)>. g (M, P), U (M, N)."""
    M = g.shape[0]
    S = g[:, cPAIR_FLAT]
    S /= cscale(g.dtype)[cPAIR_FLAT]
    S = S.reshape(M, N, N)
    return 2.0 * cp.matmul(S, U[:, :, None].astype(g.dtype))[:, :, 0]


def unit_np(U):
    return U / np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-300)


# ---------------------------------------------------------------------------
# Block model, joint (U, w) objective  ||Z^T Z - G||_F^2,  Z = [w_r^T Phi_r]
# ---------------------------------------------------------------------------


class BlockJoint:
    def __init__(self, R, B, C, T: GTarget, mu=0.0, dtype=cp.float32):
        self.R, self.B, self.C, self.T = R, B, C, T
        self.M, self.n = R * B, R * C
        self.mu = mu
        self.dtype = dtype
        self.nU = self.M * N
        self.last = {}

    def split(self, x):
        V = x[: self.nU].reshape(self.M, N)
        w = x[self.nU :].reshape(self.R, self.B, self.C)
        return V, w

    def join(self, U, w):
        return np.concatenate([np.ravel(U), np.ravel(w)])

    def forward(self, V, w):
        dt = self.dtype
        Vg = cp.asarray(V, dtype=cp.float64)
        nrm = cp.linalg.norm(Vg, axis=1, keepdims=True)
        U = Vg / nrm
        Ph = cphi(U, dt).reshape(self.R, self.B, M_PAIRS)
        wg = cp.asarray(w, dtype=dt)
        Z = cp.matmul(cp.swapaxes(wg, 1, 2), Ph).reshape(self.n, M_PAIRS)
        return U, nrm, Ph, wg, Z

    def fg(self, x):
        V, w = self.split(x)
        U, nrm, Ph, wg, Z = self.forward(V, w)
        E = Z.T @ Z
        E -= self.T.G64 if self.dtype == cp.float64 else self.T.G
        f = float(cp.vdot(E, E))
        dZ = 4.0 * (Z @ E)
        del E
        dZr = dZ.reshape(self.R, self.C, M_PAIRS)
        gw = cp.matmul(Ph, cp.swapaxes(dZr, 1, 2))
        gPh = cp.matmul(wg, dZr).reshape(self.M, M_PAIRS)
        gu = cvgrad(gPh, U).astype(cp.float64)
        gu -= U * cp.sum(gu * U, axis=1, keepdims=True)
        gu /= nrm
        if self.mu:
            f += self.mu * float(cp.sum(wg * wg))
            gw = gw + 2.0 * self.mu * wg
        self.last = {"err2": f - (self.mu * float(np.sum(w * w)) if self.mu else 0.0)}
        return f, np.concatenate([cp.asnumpy(gu).ravel(), cp.asnumpy(gw).astype(np.float64).ravel()])

    def error(self, U, w):
        """Exact float64 ||Z^T Z - G||_F (GPU)."""
        Ug = cp.asarray(unit_np(U).reshape(self.M, N), dtype=cp.float64)
        Ph = cphi(Ug).reshape(self.R, self.B, M_PAIRS)
        Z = cp.matmul(cp.swapaxes(cp.asarray(w, dtype=cp.float64), 1, 2), Ph).reshape(self.n, M_PAIRS)
        E = Z.T @ Z - self.T.G64
        return float(cp.linalg.norm(E))


# ---------------------------------------------------------------------------
# Exact core re-solve for fixed U (BCD in the M x M space, CPU)
# ---------------------------------------------------------------------------


def bcd_core(U, R, B, C, T: GTarget, w0=None, sweeps=50, tol=1e-12, mu=0.0, reg=1e-10, verbose=False):
    """min ||sum_r Phi_r^T K_r Phi_r - G_rank||^2 over K_r >= 0, rank <= C. Returns (w, err)."""
    import scipy.linalg as sla

    M = R * B
    k = min(B, C)
    Ug = cp.asarray(unit_np(U).reshape(M, N), dtype=cp.float64)
    Ph = cphi(Ug)
    A = Ph @ T.Y64
    H = cp.asnumpy(A @ A.T)
    Pg = (Ug @ Ug.T) ** 2
    P = cp.asnumpy(Pg)
    sl = [slice(r * B, (r + 1) * B) for r in range(R)]
    K = [np.zeros((B, B)) for _ in range(R)]
    if w0 is not None:
        K = [w0[r] @ w0[r].T for r in range(R)]
    Lc = [np.linalg.cholesky(P[s, s] + reg * np.eye(B)) for s in sl]
    KP = np.vstack([K[r] @ P[s] for r, s in enumerate(sl)])
    w = np.zeros((R, B, C))
    prev = np.inf
    for sweep in range(sweeps):
        for r, s in enumerate(sl):
            S_r = P[s] @ KP[:, s]
            rhs = H[s, s] - (S_r - P[s, s] @ K[r] @ P[s, s])
            if mu:
                rhs = rhs - 0.5 * mu * np.eye(B)
            L = Lc[r]
            T1 = sla.solve_triangular(L, rhs, lower=True, check_finite=False)
            T2 = sla.solve_triangular(L, T1.T, lower=True, check_finite=False)
            ev, q = np.linalg.eigh(0.5 * (T2 + T2.T))
            ev = np.maximum(ev[-k:], 0.0)
            F = sla.solve_triangular(L, q[:, -k:] * np.sqrt(ev), lower=True, trans="T", check_finite=False)
            K[r] = F @ F.T
            w[r] = 0.0
            w[r, :, :k] = F[:, ::-1]
            KP[s] = K[r] @ P[s]
        val = float(np.sum(KP * KP.T)) - 2.0 * sum(float(np.sum(K[r] * H[s, s])) for r, s in enumerate(sl)) + T.normY2
        if verbose and sweep % 10 == 0:
            print(f"    bcd sweep {sweep}: err~{np.sqrt(max(val + T.tail2, 0))*1e3:.4f} mHa")
        if prev - val < tol * max(val, 1e-12):
            break
        prev = val
    err = float(np.sqrt(max(val + T.tail2, 0.0)))
    return w, err
