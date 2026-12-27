# SPDX-License-Identifier: Apache-2.0
"""Factorization-independent quantities of an EXACT factorization.

For G = sum_k x_k x_k^T exactly, with identity offsets W_k = -Tr X_k + c_k (c_k = w_B):
  sum_k (Tr X_k)^2         = d^T G d                       (d = diagonal-pair indicator)
  sum_k Tr X_k * X_k       = unpack(G d)
so at perfect centering (c = 0) both h1_prime = h + unpack(G d) and
E_gap = const + neg(h1') + 1/2 d^T G d are FIXED by the Hamiltonian and the fixed S shift.
Also prints the general W-dependence for the current factorization.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

ref = RF.load()
G, h, const = ref["G"], ref["h"], float(ref["const"])
d = (RF.I_IDX == RF.J_IDX).astype(np.float64)
dGd = float(d @ G @ d)
hc = h + RF.unpack(G @ d)
lam_c = np.linalg.eigvalsh(hc)
neg_c = float(np.abs(lam_c).sum() - lam_c.sum())
Ec = const + neg_c + 0.5 * dGd
print("d^T G d = sum_k (Tr X_k)^2 (exact) = %.6f  -> 1/2 of it = %.6f" % (dGd, 0.5 * dGd))
print("perfect centering: neg(h_c) = %.6f, Lambda_1c = sum|lam| = %.6f, #neg %d" % (neg_c, np.abs(lam_c).sum(), (lam_c < 0).sum()))
print("perfect centering: E_gap_c = %.6f  (floor %.6f)" % (Ec, RF.E_GAP_FLOOR))
print("eigs of h_c (lowest 8):", np.round(np.sort(lam_c)[:8], 4), " highest 4:", np.round(np.sort(lam_c)[-4:], 4))
# no-W (W=0) case
lam_0 = np.linalg.eigvalsh(h)
print("W = 0: neg(h) = %.4f, Lambda_1 = %.4f, E_gap = %.4f" % (np.abs(lam_0).sum() - lam_0.sum(), np.abs(lam_0).sum(), const + np.abs(lam_0).sum() - lam_0.sum()))
# eigen-decomposition of G: PSD part, negative part
ev = np.linalg.eigvalsh(G)
print("G eigenvalues: min %.6e max %.6f  #neg %d  sum neg %.6e  ||G_-||_F %.6e" % (
    ev.min(), ev.max(), (ev < 0).sum(), ev[ev < 0].sum(), np.sqrt((ev[ev < 0] ** 2).sum())))
print("Tr G = sum_k ||X_k||_F^2 (exact) = %.6f" % np.trace(G))
# naive centered lower bound sum ||X||_*^2 >= sum ||X||_F^2 = Tr G
print("=> centered exact Lambda_2 >= Tr(G)/4 = %.4f (trivial Frobenius bound)" % (np.trace(G) / 4))

# current factorization: Tr X stats
if len(sys.argv) > 1:
    w, Wid, edges, words = RF.load_submission(sys.argv[1])
    u_all = RF.decode(words / 64.0, edges)
    m = RF.metrics(u_all, w, Wid, ref, detail=True)
    X = m["X"]
    R, C = Wid.shape
    trX = np.einsum("rcpp->rc", X)
    print("current: sum TrX^2 = %.6f (exact would be %.6f)" % ((trX ** 2).sum(), dGd))
    # at perfect centering for the current X:
    h1c = h + np.einsum("rc,rcpq->pq", trX, X)
    lc = np.linalg.eigvalsh(h1c)
    Ec_cur = const + np.abs(lc).sum() - lc.sum() + 0.5 * (trX ** 2).sum()
    nuc = np.array([[np.abs(np.linalg.eigvalsh(X[r, c])).sum() for c in range(C)] for r in range(R)])
    L2c = 0.25 * (nuc ** 2).sum()
    print("current X, perfect centering: E_gap %.6f Lambda_1 %.6f Lambda_2 %.6f Lambda %.6f" % (
        Ec_cur, np.abs(lc).sum(), L2c, np.abs(lc).sum() + L2c))
    if Ec_cur > 0:
        print("   -> lambda_eff would be %.6f" % np.sqrt(Ec_cur * (2 * (np.abs(lc).sum() + L2c) - Ec_cur)))
    print("current: Lambda_2 = %.6f; centered part 1/4 sum ||X||_*^2 = %.6f; extra from |w_B| = %.6f" % (
        m["Lambda_2"], L2c, m["Lambda_2"] - L2c))
    print("current: sum |w_B| = %.4f, sum ||X||_* = %.4f" % (np.abs(m["wB"]).sum(), nuc.sum()))
