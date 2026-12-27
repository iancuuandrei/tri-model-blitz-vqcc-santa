"""Compression of a feasible block solution (R,B,C) -> (R',B',C') by importance pruning
followed by exact K re-solve (VarPro) -- the warm start used by the continuation runs.

Group importance  : tr(K P K P) restricted to the group, i.e. ||M_rho||_F^2.
Atom importance   : the increase of the group's own error when the atom is removed
                    (Schur complement of P_rho in the current K_rho).
Copy truncation   : handled by rank(K_rho) <= C inside the block solve itself.
"""
from __future__ import annotations

from nla_common import *  # noqa: F401,F403

from thc_fast import gram2


def baseline_factors():
    with np.load(SAMPLE_NPZ, allow_pickle=False) as d:
        U = unit_rows(np.array(d["U"], dtype=np.float64))
        w = np.array(d["W"], dtype=np.float64)
    return U, w


def K_of(w):
    return [w[r] @ w[r].T for r in range(w.shape[0])]


def atom_importance(U, w):
    """For every atom b of group r: ||M_r - Proj_{span(other atoms)} M_r||^2, with
    M_r = Phi_r^T K_r Phi_r. In M-space: deleting atom b from group r leaves the best
    approximation of M_r within the remaining span; the loss is c^T c / (P^-1)_bb."""
    R, B, _ = U.shape
    imp = np.zeros((R, B))
    for r in range(R):
        P = gram2(U[r]) + 1e-10 * np.eye(B)
        K = w[r] @ w[r].T
        Pinv = np.linalg.inv(P)
        # M = Phi^T K Phi. Residual after deleting atom b (projection on the others):
        # ||(I - Proj_{-b}) M||^2 = [Phi_dual_b^T M^2 Phi_dual_b] / ||Phi_dual_b||^2
        KP = K @ P
        S = KP @ K  # Phi^+ M^2 Phi^+T  = K P K
        imp[r] = np.diag(S) / np.maximum(np.diag(Pinv), 1e-30)
    return imp


def group_norms(U, w):
    R = U.shape[0]
    out = np.zeros(R)
    for r in range(R):
        P = gram2(U[r])
        KP = w[r] @ (w[r].T @ P)
        out[r] = float(np.sum(KP * KP.T))
    return out


def prune(U, w, R2, B2, rng=None):
    """Keep the R2 strongest groups and in each the B2 most important atoms. If B2 > B or
    R2 > R, pad with random atoms (zero weight)."""
    rng = rng or np.random.default_rng(0)
    R, B, _ = U.shape
    C = w.shape[2]
    order_r = np.argsort(-group_norms(U, w))[: min(R2, R)]
    imp = atom_importance(U, w)
    U2 = unit_rows(rng.standard_normal((R2, B2, N)))
    w2 = np.zeros((R2, B2, C))
    for i, r in enumerate(order_r):
        keep = np.argsort(-imp[r])[: min(B2, B)]
        U2[i, : len(keep)] = U[r, keep]
        # re-express the group operator M_r on the kept atoms (least squares)
        P_keep = gram2(U[r, keep]) + 1e-9 * np.eye(len(keep))
        cross = (U[r, keep] @ U[r].T) ** 2
        T = np.linalg.solve(P_keep, cross @ w[r])
        w2[i, : len(keep)] = T
    return U2, w2
