"""r2_rotate -- is the rotation-invariant lower bound on the wrong-sign (copy) tax attainable by copy rotations?

For a group core G = W W^T the two-body one-norm in a copy basis W O is  1/4 sum_c l_c^2,  l_c = ||(W O)_c||_1, and
    1/4 sum_c l_c^2 = 1/4 1^T G 1 + 1/2 tax(O),      tax(O) = 1/2 sum_c (l_c^2 - s_c^2) >= sum_ij (-G_ij)_+ + PSD term
(1^T G 1 = sum_c s_c^2 = sum_c (tr X^{rc})^2 is fixed by the model tensor: the irreducible part).
This script minimises tax(O) over O in O(C) for every group (smoothed |x|, L-BFGS on the Lie algebra, several
starts) and compares with the invariant bound (entrywise part + Astra's PSD correction).

usage: python r2_rotate.py BASIN [BASIN ...]
"""
import sys

import tlab as T
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def bound(G):
    neg = float(np.sum(np.maximum(-G, 0.0)))
    ev, V = np.linalg.eigh(np.abs(G))
    mneg = ev < -1e-12 * max(ev.max(), 1e-300)
    corr = 0.0
    if mneg.any():
        Pn = V[:, mneg] @ V[:, mneg].T
        top = float((Pn - np.diag(np.diag(Pn))).max())
        if top > 1e-14:
            corr = (1.0 - 1e-9) / top * float(-ev[mneg].sum()) / 2.0
    return neg, corr


def tax(Wr):
    l = np.abs(Wr).sum(0)
    s = Wr.sum(0)
    return 0.5 * float(np.sum(l * l - s * s))


def rotate(W, seed, starts=4):
    C = W.shape[1]
    iu = np.triu_indices(C, 1)
    rng = np.random.default_rng(seed)
    best = (tax(W), W)
    for st in range(starts):
        Wc = W.copy() if st == 0 else W @ np.linalg.qr(rng.normal(size=(C, C)))[0]
        for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            for _ in range(6):
                def fg(a, Wc=Wc, eps=eps):
                    A = np.zeros((C, C))
                    A[iu] = a
                    A -= A.T
                    X = Wc @ expm(A)
                    ab = np.sqrt(X * X + eps * eps)
                    l = ab.sum(0)
                    f = 0.5 * float(np.sum(l * l))
                    gX = l[None, :] * (X / ab)                   # d f / d X
                    # first-order gradient at A = 0 (re-centred every outer pass): d/dA tr(gX^T Wc A)
                    M_ = Wc.T @ gX
                    return f, (M_ - M_.T)[iu]
                # gradient is exact only at a = 0, so take short re-centred steps
                f0, g0 = fg(np.zeros(len(iu[0])))
                step = 1.0
                for _ls in range(30):
                    a = -step * g0 / max(np.linalg.norm(g0), 1e-300) * 0.3
                    A = np.zeros((C, C))
                    A[iu] = a
                    A -= A.T
                    Xn = Wc @ expm(A)
                    ln = np.sqrt(Xn * Xn + eps * eps).sum(0)
                    if 0.5 * float(np.sum(ln * ln)) < f0:
                        Wc = Xn
                        break
                    step *= 0.5
                else:
                    break
            # polish at this eps with L-BFGS over a full exponential chart (numerical gradient-free safeguard)
        t = tax(Wc)
        if t < best[0]:
            best = (t, Wc)
    return best


def rotate_lbfgs(W, seed, starts=3):
    """Riemannian L-BFGS by repeated re-centring: minimise over skew A the smoothed objective of W expm(A)."""
    C = W.shape[1]
    iu = np.triu_indices(C, 1)
    rng = np.random.default_rng(seed)
    best = (tax(W), W)
    for st in range(starts):
        Wc = W.copy() if st == 0 else W @ np.linalg.qr(rng.normal(size=(C, C)))[0]
        for eps in (3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5):
            for _ in range(4):
                def fg(a, Wc=Wc, eps=eps):
                    A = np.zeros((C, C))
                    A[iu] = a
                    A -= A.T
                    E = expm(A)
                    X = Wc @ E
                    ab = np.sqrt(X * X + eps * eps)
                    l = ab.sum(0)
                    f = 0.5 * float(np.sum(l * l))
                    # exact gradient through expm by the first-order integral is costly; use the projected form
                    # d f = <gX, Wc E dOmega>, dOmega skew in the body frame: accurate for the small steps we take
                    Gm = (Wc @ E).T @ (l[None, :] * (X / ab))
                    return f, (Gm - Gm.T)[iu]
                res = minimize(fg, np.zeros(len(iu[0])), jac=True, method="L-BFGS-B",
                               options={"maxiter": 60, "maxcor": 20}, bounds=[(-0.3, 0.3)] * len(iu[0]))
                A = np.zeros((C, C))
                A[iu] = res.x
                A -= A.T
                Wn = Wc @ expm(A)
                if tax(Wn) < tax(Wc) - 1e-12 or eps > 1e-4:
                    Wc = Wn
                else:
                    break
        t = tax(Wc)
        if t < best[0]:
            best = (t, Wc)
    return best


out = {}
for name in sys.argv[1:]:
    z = np.load(T.CACHE / (f"{name[4:]}.npz" if name.startswith("tab:") else f"basin_{name}.npz"))
    W = z["W"]
    tot = {"stored": 0.0, "rotated": 0.0, "entry": 0.0, "psd": 0.0, "irreducible_quarter_1G1": 0.0}
    for r in range(W.shape[0]):
        G = W[r] @ W[r].T
        ne, co = bound(G)
        t_best, Wb = rotate_lbfgs(W[r], seed=r)
        assert np.abs(Wb @ Wb.T - G).max() < 1e-8 * np.abs(G).max()
        tot["stored"] += tax(W[r])
        tot["rotated"] += t_best
        tot["entry"] += ne
        tot["psd"] += co
        tot["irreducible_quarter_1G1"] += 0.25 * float(G.sum())
    tot["bound"] = tot["entry"] + tot["psd"]
    tot["rotated_over_bound"] = tot["rotated"] / max(tot["bound"], 1e-300)
    tot["lambda2_like_after_rotation"] = tot["irreducible_quarter_1G1"] + 0.5 * tot["rotated"]
    tot["e_cont"] = float(z["e_mHa"]) if "e_mHa" in z else float("nan")
    out[name] = tot
    print(name, {k: round(v, 4) for k, v in tot.items()}, flush=True)
    T.dump("r2_rotate.json", out)
