# SPDX-License-Identifier: Apache-2.0
"""First-order KKT test of a factorization at fixed angle words.

Variables: w (split wp, wn >= 0) and w_B (split bp, bn >= 0), W = w_B - sum_b w.
Checks whether grad(lambda_eff^2) lies in the cone of the active constraint gradients
(error_1, error_2, E_gap) and active bounds.  Reports the best multipliers and the
residual of the projected stationarity condition, and the first-order predicted gain
of a feasible step along the projected direction.
"""
import sys
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402
from torchmet import Metric  # noqa: E402

sub = sys.argv[1]
brot = int(sys.argv[2]) if len(sys.argv) > 2 else 7
w0, W0, edges, words = RF.load_submission(sub)
u_all = RF.decode(words / (1 << (brot - 1)), edges)
R, B, C = w0.shape
met = Metric(u_all[RF.N:].reshape(R, B, RF.N), u_all[:RF.N])
dev = met.dev
nw, nb = R * B * C, R * C
wB0 = W0 + w0.sum(axis=1)
x0 = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(),
                     np.maximum(wB0, 0).ravel(), np.maximum(-wB0, 0).ravel()])


def unpack_x(x):
    wp, wn = x[:nw].view(R, B, C), x[nw:2 * nw].view(R, B, C)
    bp, bn = x[2 * nw:2 * nw + nb].view(R, C), x[2 * nw + nb:].view(R, C)
    w = wp - wn
    wB = bp - bn
    return w, wB - w.sum(dim=1), (wp + wn).sum(dim=1), bp + bn


grads = {}
vals = {}
for name in ("leff2", "e1", "e2", "Eg", "Lam"):
    x = torch.tensor(x0, device=dev, requires_grad=True)
    w, W, l1, awB = unpack_x(x)
    d, _ = met.all(w, W, l1=l1, abswB=awB)
    d[name].backward()
    grads[name] = x.grad.detach().cpu().numpy()
    vals[name] = float(d[name])
print({k: v for k, v in vals.items()})
gf = grads["leff2"]
# constraint gradients (inequality g <= 0): e1 - eps, e2 - eps, floor - Eg
Gc = np.stack([grads["e1"], grads["e2"], -grads["Eg"]], axis=1)
at0 = x0 <= 0.0
free = ~at0
print("variables", len(x0), "at bound", int(at0.sum()))


def resid(mu):
    r = gf + Gc @ mu
    rr = r.copy()
    rr[at0] = np.minimum(r[at0], 0.0)  # at a zero bound, r_j >= 0 is allowed (nu_j = r_j)
    return rr


# minimize ||P(gf + Gc mu)|| over mu >= 0: iterate NNLS on free set + active-negative set
mu = np.zeros(3)
for _ in range(50):
    r = gf + Gc @ mu
    rows = free | (at0 & (r < 0))
    A = Gc[rows]
    b = -gf[rows]
    mu_new, _ = nnls(A, b)
    if np.allclose(mu_new, mu, rtol=1e-12, atol=1e-15):
        break
    mu = mu_new
rr = resid(mu)
print("multipliers mu (e1, e2, -Eg):", mu)
print("|grad f| = %.6e   |projected residual| = %.6e   ratio %.4e" % (
    np.linalg.norm(gf), np.linalg.norm(rr), np.linalg.norm(rr) / np.linalg.norm(gf)))
# breakdown of residual by block
blk = {"wp": slice(0, nw), "wn": slice(nw, 2 * nw), "bp": slice(2 * nw, 2 * nw + nb), "bn": slice(2 * nw + nb, None)}
for k, s in blk.items():
    print("  residual block %s: %.4e (grad f block %.4e)" % (k, np.linalg.norm(rr[s]), np.linalg.norm(gf[s])))
# first-order gain estimate along d = -rr projected to null space of active constraint grads
# (restricted to free + allowed directions)
d = -rr
# remove components along constraint gradients (keep first-order feasibility)
Q, _ = np.linalg.qr(Gc)
d = d - Q @ (Q.T @ d)
d[at0] = np.maximum(d[at0], 0.0)
print("directional derivative of leff2 along normalized feasible d: %.6e per unit step" % (gf @ d / np.linalg.norm(d)))
print("constraint derivatives along d:", (Gc.T @ d) / np.linalg.norm(d))
