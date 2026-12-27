"""t08 -- in-the-loop dead cells: tree-structured group lasso on the subtree amplitudes.

An angle of the Givens tree is an exact don't-care iff its incoming amplitude is exactly zero.  The penalty
    tau * sum_d sum_nodes sqrt(mass_node(u_d) + eps^2),     mass_node = sum of u_p^2 over the leaves of the node
(nodes = internal tree nodes and leaves) drives whole subtrees to zero during training.  Afterwards subtrees with
mass < thr are set to exactly zero, the support is frozen and the fit is polished without penalty.

Reports: continuous e2, fraction of dead angles (incoming amplitude 0), fraction of exactly on-grid split angles.
Saves cache/basin_{design}_sp{tau}.npz.

usage: python t08_deadcells.py DESIGN seconds seed tau1,tau2,...
"""
import sys

import tlab as T
import numpy as np

name, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
taus = [float(k) for k in sys.argv[4].split(",")]
m = T.load_m(24)
n = 24
tie = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}[name]
ch = T.Chart(T.balanced_tree(n), 7)
# node membership: internal node k (edge k) covers the leaves whose path contains edge k; plus the n leaves
memb = np.array([(ch.decode(ch.encode(np.eye(n)[p:p + 1]))[1][0] ** 2 > 0.5) for p in range(n)]).T.astype(float)  # (n-1, n)
nodes = np.vstack([memb, np.eye(n)])                                                                                # (2n-1, n)
EPS = 1e-3


CREG = 0.01 * (np.pi / 32) ** 2 / 12.0        # noise-aware weight (kappa = 0.01 in 6-bit units), always on


def ProbUSparse(model, tau, mask=None):
    return T.ProbUReg(model, ch, c=CREG, tau=tau, mask=mask, eps=EPS)


def census(U):
    mass = (U * U) @ memb.T                                    # incoming mass of every angle
    dead = mass < 1e-24
    th = ch.encode(U)
    grid = np.abs(th / (np.pi / 2) - np.rint(th / (np.pi / 2))) < 1e-9
    return float(dead.mean()), float((grid & ~dead).mean()), float(np.mean(np.sum(U * U > 1e-24, axis=1)))


out = {"design": name, "seconds": secs, "seed": seed, "rows": []}
md = T.Model(m, tie, 15)
U0, W0 = md.random_init(1000 * seed + 17)
for tau in taus:
    P = ProbUSparse(md, tau)
    x, _ = T.plbfgs(P, P.join(U0, W0), 10 ** 7, tmax=secs)
    U, W = P.split(x)
    U, W = U.copy(), W.copy()
    e_pen = md.e2(U, W)
    row = {"tau": tau, "e_soft": e_pen}
    for thr in ((1e-3,) if tau else (0.0,)):
        mass = (U * U) @ nodes.T                                # (N, 2n-1)
        small = (mass < thr).astype(float)
        mask = ((small @ nodes) < 0.5).astype(float)            # leaf dead if any covering node is small
        Um = T.unit(U * mask)
        e_cut = md.e2(Um, W)
        Pm = ProbUSparse(md, 0.0, mask)
        x, f = T.plbfgs(Pm, Pm.join(Um, W), 10 ** 7, tmax=secs / 3)
        Uf, Wf = Pm.split(x)
        dead, exact, supp = census(Uf)
        row.update({"thr": thr, "e_cut": e_cut, "e_polished": md.e2(Uf, Wf), "dead_angle_frac": dead,
                    "exact_split_frac": exact, "mean_support": supp})
        np.savez(T.CACHE / f"basin_{name}_sp{tau:g}.npz", U=Uf, W=Wf, tie=tie, e_mHa=row["e_polished"])
    out["rows"].append(row)
    print({k: round(float(v), 4) for k, v in row.items()}, flush=True)
    T.dump(f"t08_deadcells_{name}_s{seed}.json", out)
print("done")
