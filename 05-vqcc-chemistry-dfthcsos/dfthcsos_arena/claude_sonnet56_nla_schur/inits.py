"""Initial (R, B, N) atom tensors for the block model."""
from __future__ import annotations

from nla_common import *  # noqa: F401,F403

import scipy.linalg as sla
from scipy.optimize import linear_sum_assignment


def quartimax(Z: np.ndarray, iters: int = 40, tol: float = 1e-8) -> np.ndarray:
    """Orthogonal rotation Q maximising sum (Z Q)^4 (Z: pair-space modes as columns)."""
    q = np.eye(Z.shape[1])
    prev = 0.0
    for _ in range(iters):
        Y = Z @ q
        u, _, vt = np.linalg.svd(Z.T @ (Y**3), full_matrices=False)
        q = u @ vt
        obj = float(np.sum((Z @ q) ** 4))
        if obj - prev < tol * max(obj, 1.0):
            break
        prev = obj
    return q


def random_init(R, B, seed=0):
    rng = np.random.default_rng(seed)
    return unit_rows(rng.standard_normal((R * B, N))).reshape(R, B, N)


def from_dense(U: np.ndarray, R: int, B: int, seed=0, iters=50):
    """Balanced partition of the atoms of a dense-core solution so that the optimal dense
    core K* is as block diagonal as possible (swap-based refinement of |K*|^2 mass)."""
    rng = np.random.default_rng(seed)
    M = R * B
    U = unit_rows(U.reshape(-1, N))[:M]
    lam, V = load_eig()
    Y = V[:, :400] * np.sqrt(np.maximum(lam[:400], 0.0))
    Ph = phi(U)
    A = Ph @ Y
    P = (U @ U.T) ** 2
    P[np.diag_indices(M)] += 1e-8
    C = sla.solve(P, A, assume_a="pos")
    W = C @ C.T  # K* (dense core)
    s = np.sqrt(np.maximum(np.diag(P @ W @ P), 0.0))
    D = np.sqrt(np.maximum(np.diag(W), 0.0))
    aff = np.abs(W) * np.sqrt(np.outer(np.maximum(np.diag(P), 0), np.maximum(np.diag(P), 0)))
    aff = aff / (np.outer(D, D) + 1e-12) * np.sqrt(np.outer(s, s))
    aff = 0.5 * (aff + aff.T)
    np.fill_diagonal(aff, 0.0)
    best_lab, best_val = None, -1.0
    for trial in range(4):
        order = rng.permutation(M)
        lab = np.zeros(M, dtype=int)
        lab[order] = np.repeat(np.arange(R), B)
        for _ in range(iters):
            onehot = np.eye(R)[lab]
            gain = aff @ onehot  # M x R : affinity of atom to each group
            # balanced assignment: R*B slots
            cost = -np.repeat(gain, B, axis=1)
            ri, ci = linear_sum_assignment(cost)
            new = np.empty(M, dtype=int)
            new[ri] = ci // B
            if np.array_equal(new, lab):
                break
            lab = new
        onehot = np.eye(R)[lab]
        val = float(np.sum((aff @ onehot) * onehot))
        if val > best_val:
            best_val, best_lab = val, lab
    idx = np.argsort(best_lab, kind="stable")
    return U[idx].reshape(R, B, N)


def df_modes(L: int):
    lam, V = load_eig()
    return V[:, :L] * np.sqrt(np.maximum(lam[:L], 0.0))


def cluster_modes(Zq: np.ndarray, R: int, per: int, seed=0, iters=40):
    """Balanced clustering of (rotated) modes by orbital support profile."""
    rng = np.random.default_rng(seed)
    L = Zq.shape[1]
    mats = voigt_to_mats(Zq.T)  # L x N x N
    prof = np.sum(mats**2, axis=2)
    norms = np.sqrt(prof.sum(axis=1))
    prof = prof / np.maximum(prof.sum(axis=1, keepdims=True), 1e-30)
    sq = np.sqrt(prof)
    centers = sq[rng.choice(L, R, replace=False, p=norms**2 / np.sum(norms**2))]
    lab = None
    slots = R * per
    for _ in range(iters):
        dist = ((sq[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2) * (norms**2)[:, None]
        cost = np.repeat(dist, per, axis=1)
        if L > slots:
            raise ValueError("not enough slots")
        ri, ci = linear_sum_assignment(cost)
        new = np.empty(L, dtype=int)
        new[ri] = ci // per
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        for r in range(R):
            m = lab == r
            if m.any():
                c = (sq[m] * (norms[m] ** 2)[:, None]).sum(axis=0)
                centers[r] = c / max(np.linalg.norm(c), 1e-30)
    return lab, mats, norms


def atoms_for_cluster(mats: np.ndarray, B: int, rng) -> np.ndarray:
    """Pick B atoms spanning a cluster's modes: pivoted QR over eigenvector candidates."""
    if len(mats) == 0:
        return unit_rows(rng.standard_normal((B, N)))
    cands = []
    for X in mats:
        ev, U = np.linalg.eigh(X)
        order = np.argsort(-np.abs(ev))
        for i in order[: max(B, 8)]:
            if abs(ev[i]) > 1e-3 * np.abs(ev).max():
                cands.append(U[:, i] * 1.0)
    moment = np.einsum("kpq,kqs->ps", mats, mats)
    _, mv = np.linalg.eigh(moment)
    cands.extend(list(mv[:, -min(B, N) :].T))
    cands = np.array(cands)
    target = X_to_voigt(mats)  # k x M_PAIRS
    A = target @ phi(cands).T  # k x ncand
    _, _, piv = sla.qr(np.vstack([A, 0.05 * np.abs(A).mean() * rng.standard_normal((4, A.shape[1]))]), mode="economic", pivoting=True)
    sel = cands[piv[: min(B, len(piv))]]
    if len(sel) < B:
        rest = [c for i, c in enumerate(cands) if i not in set(piv[: len(sel)])]
        sel = np.vstack([sel] + rest[: B - len(sel)]) if rest else sel
    if len(sel) < B:
        sel = np.vstack([sel, unit_rows(rng.standard_normal((B - len(sel), N)))])
    return unit_rows(sel)


def from_df(R: int, B: int, C: int, seed=0, rotate=True, fit_iters=150, verbose=False):
    """Quartimax-localised DF modes, clustered into R groups of <= C modes, each group's
    atoms fitted to its own cluster target by the single-block VarPro problem."""
    from blockfit import BlockProblem  # local import (heavy)

    rng = np.random.default_rng(seed)
    L = R * C
    Z = df_modes(L)
    if rotate:
        Z = Z @ quartimax(Z)
    per = C
    lab, mats, norms = cluster_modes(Z, R, per, seed=seed)
    U = np.zeros((R, B, N))
    for r in range(R):
        sel = mats[lab == r]
        U0 = atoms_for_cluster(sel, B, rng)
        if fit_iters:
            bp = BlockProblem(1, B, C, rank=1, dtype=np.float64, sweeps=1)
            Zr = X_to_voigt(sel).T  # M_PAIRS x k
            bp.T.Y64 = Zr.astype(np.float64)
            bp.T.Y = bp.T.Y64
            bp.T.lam = np.linalg.norm(Zr, axis=0) ** 2
            bp.T.rank = Zr.shape[1]
            bp.T.normY2 = float(np.sum((Zr.T @ Zr) ** 2))
            bp.T.tail2 = 0.0
            Ur, _ = bp.optimize(U0, iters=fit_iters, minutes=1.0, mem=30, refresh=60, log_every=10**6, label=f"g{r}")
            U[r] = Ur[0]
        else:
            U[r] = U0
    return U
