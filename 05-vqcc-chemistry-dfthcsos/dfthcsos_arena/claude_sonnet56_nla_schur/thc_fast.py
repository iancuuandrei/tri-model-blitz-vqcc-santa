"""Variable-projection evaluators for (dense-core and block-diagonal) symmetric THC.

Everything is expressed through the M x M Gram  P = (U U^T)^{o2} = Phi Phi^T  and the
M x K matrix  A = Phi Y  (Y Y^T ~= G), so the 2926-dimensional pair space only enters
through three rectangular products.
"""
from __future__ import annotations

from nla_common import *  # noqa: F401,F403

import scipy.linalg as sla

# flat (p, q) -> voigt index map, for unpacking gradient rows into symmetric matrices
_PAIR = np.zeros((N, N), dtype=np.int64)
_PAIR[ROWS, COLS] = np.arange(M_PAIRS)
_PAIR[COLS, ROWS] = np.arange(M_PAIRS)
_PAIR_FLAT = _PAIR.ravel()
_INV_SCALE_FLAT = (1.0 / VSCALE)[_PAIR_FLAT]


_ROW_START = np.arange(N) * (np.arange(N) + 1) // 2  # voigt offset of row p


def phi_fast(U: np.ndarray, dtype=np.float32) -> np.ndarray:
    """phi(U) assembled from contiguous row slices (no fancy-index gather)."""
    U = U.astype(dtype, copy=False)
    out = np.empty((U.shape[0], M_PAIRS), dtype=dtype)
    r2 = dtype(np.sqrt(2.0))
    for p in range(N):
        a = _ROW_START[p]
        out[:, a : a + p] = (r2 * U[:, p : p + 1]) * U[:, :p]
        out[:, a + p] = U[:, p] * U[:, p]
    return out


def apply_voigt_grad(g: np.ndarray, U: np.ndarray) -> np.ndarray:
    """d/du of <g_i, vec(u_i u_i^T)> = 2 S_i u_i, for all rows i of g (M x M_PAIRS)."""
    U = U.astype(g.dtype, copy=False)
    out = np.zeros_like(U)
    r2 = g.dtype.type(np.sqrt(2.0))
    for p in range(N):
        a = _ROW_START[p]
        h = r2 * g[:, a : a + p]
        d = g[:, a + p]
        out[:, p] += np.einsum("iq,iq->i", h, U[:, :p]) + 2.0 * d * U[:, p]
        out[:, :p] += h * U[:, p : p + 1]
    return out


class Target:
    """G ~= Y Y^T at a chosen rank, in a chosen working precision."""

    def __init__(self, rank: int, dtype=np.float32):
        lam, V = load_eig()
        lamK = np.maximum(lam[:rank], 0.0)
        self.lam = lamK
        self.dtype = dtype
        self.Y64 = V[:, :rank] * np.sqrt(lamK)
        self.Y = self.Y64.astype(dtype)
        self.rank = rank
        # exact ||G - Y Y^T||_F^2 (dropped eigenvalues, including the negative ones)
        self.tail2 = float(np.sum(lam**2) - np.sum(lamK**2))
        self.normY2 = float(np.sum(lamK**2))

    def A(self, Ph: np.ndarray) -> np.ndarray:
        return Ph.astype(self.dtype) @ self.Y


def gram2(U: np.ndarray) -> np.ndarray:
    g = U @ U.T
    return g * g


# ---------------------------------------------------------------------------
# Dense-core THC
# ---------------------------------------------------------------------------


def dense_fg(x: np.ndarray, M: int, T: Target, reg: float = 1e-8, need_C: bool = False):
    """err^2 (rank-truncated G) and gradient for the dense-core model. x = M x N flat."""
    Vm = x.reshape(M, N)
    nrm = np.linalg.norm(Vm, axis=1, keepdims=True)
    U = Vm / nrm
    Ph64 = phi_fast(U, np.float64)
    A = Ph64 @ T.Y64  # float64: cond(P) amplifies any rounding here
    Ph = Ph64.astype(T.dtype, copy=False)
    P = gram2(U)
    P[np.diag_indices(M)] += reg
    cf = sla.cho_factor(P, lower=True, check_finite=False)
    C64 = sla.cho_solve(cf, A, check_finite=False)  # M x K : (Phi Phi^T)^-1 Phi Y
    C = C64.astype(T.dtype)
    R = T.Y - Ph.T @ C  # M_PAIRS x K : (I - P_U) Y
    r2 = np.einsum("pk,pk->k", R, R, optimize=True).astype(np.float64)
    RtR = (R.T @ R).astype(np.float64)
    f = 2.0 * float(np.dot(T.lam, r2)) - float(np.sum(RtR * RtR))
    W = A.T @ C64  # Y^T P_U Y
    CW = (C64 @ W).astype(T.dtype)  # = K* Phi Y with K* the optimal dense core
    g = -4.0 * (CW @ R.T)
    gu = apply_voigt_grad(g, U).astype(np.float64)
    gu -= U * np.sum(gu * U, axis=1, keepdims=True)
    gu /= nrm
    if need_C:
        # per-atom Gauss-Newton scale  ||(K* Phi)_i||  ~  ||C_i Lambda^{1/2}||
        return f, gu.ravel(), C64 * np.sqrt(T.lam)[None, :]
    return f, gu.ravel()


def dense_exact_error(U: np.ndarray, G: np.ndarray) -> float:
    Ph = phi(unit_rows(U))
    Q, _ = np.linalg.qr(Ph.T)
    B = Q.T @ (G @ Q)
    return float(np.sqrt(max(np.sum(G * G) - np.sum(B * B), 0.0)))


# ---------------------------------------------------------------------------
# Block-diagonal core: groups of B atoms, core K_rho >= 0 with rank <= C
# ---------------------------------------------------------------------------


def group_slices(R: int, B: int):
    return [slice(r * B, (r + 1) * B) for r in range(R)]


class BlockCore:
    """Exact block-coordinate minimisation of ||Phi^T K Phi - G||_F over block-diagonal
    PSD K with rank(K_rho) <= C.  K_rho = w_rho w_rho^T."""

    def __init__(self, R: int, B: int, C: int, reg: float = 1e-9):
        self.R, self.B, self.C, self.reg = R, B, C, reg
        self.sl = group_slices(R, B)
        self.K = [np.zeros((B, B)) for _ in range(R)]

    def solve(self, P: np.ndarray, H: np.ndarray, sweeps: int = 4, tol: float = 0.0):
        R, B, C = self.R, self.B, self.C
        chol = []
        for s in self.sl:
            Pr = P[s, s] + self.reg * np.eye(B)
            chol.append(np.linalg.cholesky(Pr))
        # Q = P K P restricted to what is needed: accumulate W = K_bd P (M x M)
        M = R * B
        KP = np.empty((M, M))
        for r, s in enumerate(self.sl):
            KP[s] = self.K[r] @ P[s]
        for _ in range(sweeps):
            change = 0.0
            for r, s in enumerate(self.sl):
                # residual Gram seen by group r, excluding its own contribution
                S_r = P[s] @ KP[:, s]  # sum_sigma P_{r sigma} K_sigma P_{sigma r}
                own = P[s, s] @ self.K[r] @ P[s, s]
                rhs = H[s, s] - (S_r - own)
                L = chol[r]
                T1 = sla.solve_triangular(L, rhs, lower=True, check_finite=False)
                T2 = sla.solve_triangular(L, T1.T, lower=True, check_finite=False)
                w, q = np.linalg.eigh(0.5 * (T2 + T2.T))
                k = min(C, B)
                w = np.maximum(w[-k:], 0.0)
                F = sla.solve_triangular(L, q[:, -k:] * np.sqrt(w), lower=True, trans="T", check_finite=False)
                Knew = F @ F.T
                change = max(change, float(np.abs(Knew - self.K[r]).max()))
                self.K[r] = Knew
                KP[s] = Knew @ P[s]
            if change <= tol:
                break
        return KP

    def factors(self):
        """w_rho (B x C) with K_rho = w_rho w_rho^T."""
        out = []
        for Kr in self.K:
            w, q = np.linalg.eigh(Kr)
            k = min(self.C, self.B)
            wk = q[:, -k:] * np.sqrt(np.maximum(w[-k:], 0.0))
            if self.C > k:
                wk = np.hstack([wk, np.zeros((self.B, self.C - k))])
            out.append(wk[:, ::-1])
        return np.array(out)


def block_value(KP: np.ndarray, core: BlockCore, H: np.ndarray, T: Target) -> float:
    """||M - Y Y^T||^2 from M x M quantities only (cancellation-prone near 0)."""
    tr2 = float(np.sum(KP * KP.T))
    cross = sum(float(np.sum(core.K[r] * H[s, s])) for r, s in enumerate(core.sl))
    return tr2 - 2.0 * cross + T.normY2


def block_fg(x: np.ndarray, core: BlockCore, T: Target, sweeps: int = 3, need_state: bool = False):
    """VarPro value/gradient for the block model (core re-solved by warm-started BCD)."""
    M = core.R * core.B
    Vm = x.reshape(M, N)
    nrm = np.linalg.norm(Vm, axis=1, keepdims=True)
    U = Vm / nrm
    Ph64 = phi_fast(U, np.float64)
    A = Ph64 @ T.Y64
    Ph = Ph64.astype(T.dtype, copy=False)
    P = gram2(U)
    H = A @ A.T
    KP = core.solve(P, H, sweeps=sweeps)
    C = np.empty((M, T.rank))
    for r, s in enumerate(core.sl):
        C[s] = core.K[r] @ A[s]
    KPK = np.empty((M, M))
    for r, s in enumerate(core.sl):
        KPK[:, s] = KP[:, s] @ core.K[r]
    g = -4.0 * (C.astype(T.dtype) @ T.Y.T - KPK.astype(T.dtype) @ Ph)
    gu = apply_voigt_grad(g, U).astype(np.float64)
    gu -= U * np.sum(gu * U, axis=1, keepdims=True)
    gu /= nrm
    f = block_value(KP, core, H, T)
    if need_state:
        return f, gu.ravel(), dict(U=U, C=C, P=P, H=H, KP=KP)
    return f, gu.ravel()


def block_exact_error(U: np.ndarray, w: np.ndarray, G: np.ndarray) -> float:
    """||sum_rc vec(X) vec(X)^T - G||_F with X^{rc} = sum_b w[r,b,c] u u^T."""
    R, B, C = w.shape
    Ph = phi(unit_rows(U.reshape(R * B, N))).reshape(R, B, M_PAIRS)
    X = np.einsum("rbc,rbp->rcp", w, Ph, optimize=True).reshape(R * C, M_PAIRS)
    return float(np.linalg.norm(X.T @ X - G))
