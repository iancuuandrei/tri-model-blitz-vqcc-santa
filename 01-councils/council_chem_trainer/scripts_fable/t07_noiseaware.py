"""t07 -- noise-aware (stiffness-regularised) basins: minimise  f + kappa * (D^2/12) * T(U, W),

    T = 4 sum_d ||a_d||^2 A(u_d),   A(u) = sum_p u_p^2 depth_p   (tree action; Round-1 prefix-code identity)

i.e. kappa times the EXPECTED first-order error of independent rounding at step D.  kappa = 1 would be the full
naive rounding noise; coordinated quantisers leave ~1 % of it, so kappa ~ 0.003..0.1 is the interesting range.
Saves cache/basin_{design}_k{kappa}.npz for the quantisation lab.

usage: python t07_noiseaware.py DESIGN bits seconds seed kappa1,kappa2,...
"""
import sys

import tlab as T
import numpy as np

name, bits, secs, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
kappas = [float(k) for k in sys.argv[5].split(",")]
m = T.load_m(24)
tie = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}[name]
ch = T.Chart(T.balanced_tree(24), bits)
depth = np.array([np.sum(ch.decode(ch.encode(np.eye(24)[p:p + 1]))[1] ** 2) for p in range(24)])
print("leaf depths", depth.astype(int).tolist(), flush=True)


class ProbUReg(T.ProbU):
    def __init__(self, model, c):
        super().__init__(model)
        self.c = c

    def reg(self, U, W, cache):
        md = self.md
        Z, P, Y, _ = cache
        R, B, C = md.R, md.B, md.C
        Y3 = Y.reshape(R, C, md.npair)
        Acar = md.carriers(W, Y)
        a2 = np.sum(Acar * Acar, axis=1)
        Ad = (U * U) @ depth
        val = 4.0 * float(np.sum(a2 * Ad))
        GQ = (md.scat.T @ (8.0 * Ad[:, None] * Acar)).reshape(R, B, md.npair)
        gW = np.matmul(GQ, Y3.transpose(0, 2, 1))
        gY3 = np.matmul(W.transpose(0, 2, 1), GQ)
        gW += np.matmul(P, gY3.transpose(0, 2, 1))
        gZ = md.scat @ np.matmul(W, gY3).reshape(R * B, md.npair)
        gU = md.pull(gZ, U) + 8.0 * a2[:, None] * U * depth[None, :]
        gU -= U * np.sum(gU * U, axis=1, keepdims=True)
        return val, gU, gW

    def fg(self, x):
        f, g, cache = super().fg(x)
        if self.c == 0.0:
            return f, g, cache
        U, W = self.split(x)
        val, gU, gW = self.reg(U, W, cache)
        return f + self.c * val, g + self.c * self.join(gU, gW), cache


out = {"design": name, "bits": bits, "seconds": secs, "seed": seed, "rows": []}
md = T.Model(m, tie, 15)
U0, W0 = md.random_init(1000 * seed + 17)
# finite-difference check of the regulariser gradient
Pc = ProbUReg(md, 1.0)
xc = Pc.join(U0, W0 * 3)
_, _, cc = T.ProbU.fg(Pc, xc)
v0, gU0, gW0 = Pc.reg(*Pc.split(xc), cc)
rng = np.random.default_rng(1)
d = rng.normal(size=xc.size)
dU, dW = Pc.split(d)
dU -= Pc.split(xc)[0] * np.sum(dU * Pc.split(xc)[0], axis=1, keepdims=True)
d = Pc.join(dU, dW)


def regval(x):
    _, _, c2 = T.ProbU.fg(Pc, x)
    return Pc.reg(*Pc.split(x), c2)[0]


num = (regval(Pc.retract(xc, 1e-6 * d)) - regval(Pc.retract(xc, -1e-6 * d))) / 2e-6
print(f"regulariser gradient FD: analytic {Pc.join(gU0, gW0) @ d:.8e} numeric {num:.8e}", flush=True)

for kappa in kappas:
    P = ProbUReg(md, kappa * ch.step ** 2 / 12.0)
    x, _ = T.plbfgs(P, P.join(U0, W0), 10 ** 7, tmax=secs)
    U, W = P.split(x)
    U, W = U.copy(), W.copy()
    e = md.e2(U, W)
    _, _, cache = T.ProbU.fg(P, x)
    tval = P.reg(U, W, cache)[0]
    q_pred = 1e3 * np.sqrt(ch.step ** 2 / 12.0 * tval)
    th = ch.encode(U)
    Uq, _ = ch.decode(ch.snap(th))
    e_near = md.e2(Uq, W)
    Wn, fr, _ = md.w_solve(Uq, W, sweeps=300, tol=1e-12)
    e_ref = 1e3 * np.sqrt(fr)
    row = {"kappa": kappa, "e_cont": e, "pred_naive_q": q_pred, "nearest": e_near, "nearest_refit": e_ref,
           "sum_a2": float(np.sum(md.carriers(W, cache[2]) ** 2)), "l1_w": float(np.abs(W).sum())}
    out["rows"].append(row)
    print({k: round(v, 4) for k, v in row.items()}, flush=True)
    np.savez(T.CACHE / f"basin_{name}_k{kappa:g}.npz", U=U, W=W, tie=tie, e_mHa=e)
    T.dump(f"t07_noiseaware_{name}_b{bits}_s{seed}.json", out)
print("done")
