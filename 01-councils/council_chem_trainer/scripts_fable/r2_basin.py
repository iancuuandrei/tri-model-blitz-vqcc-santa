"""r2_basin -- Round 2 continuous basins (block-preconditioned L-BFGS, noise-aware objective, tied from step 0).

usage: python r2_basin.py DESIGN kappa seconds seed TAG [--cone [--cone-diag]] [--neg RHO] [--init BASIN]

DESIGN  U (6,40,15) | S2 | S3 | U3 (3,40,30 private, 120 rows) | U2 (2,40,40 private, 80 rows)
kappa   weight of the expected-rounding-noise term kappa*(D6^2/12)*T  (D6 = pi/32, as in Round 1)
--cone  W = V*V entrywise (non-negative weights: every group core completely positive, zero wrong-sign tax)
--neg   add RHO * sum_r sum_ij smooth(-G_ij)_+ , G_r = W_r W_r^T  (gauge-invariant price of negative core entries;
        sum_ij (-G_ij)_+ is the entrywise part of Astra's rotation-invariant lower bound on the copy term)

Saves cache/basin_{TAG}.npz and results/r2_basin_{TAG}.json with: e_c, sum ||a_d||^2, ||W||_1, negative core mass,
Astra's PSD correction, and the copy tax 1/2 sum_c (l_c^2 - s_c^2) in the stored gauge.
"""
import sys

import tlab as T
import numpy as np

name, kappa, secs, seed, tag = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cone = "--cone" in sys.argv
rho = float(sys.argv[sys.argv.index("--neg") + 1]) if "--neg" in sys.argv else 0.0
m = T.load_m(24)
DES = {"U": (T.unshared(6, 40), 15), "S2": (T.subset2(6, 40), 15), "S3": (T.subset3(6, 40), 15),
       "U3": (T.unshared(3, 40), 30), "U2": (T.unshared(2, 40), 40)}
tie, C = DES[name]
ch = T.Chart(T.balanced_tree(24), 6)
md = T.Model(m, tie, C)


class ProbR2(T.ProbUReg):
    def __init__(self, model, chart, c, rho, cone, eps_h=1e-5):
        super().__init__(model, chart, c=c)
        self.rho, self.cone, self.eps_h = rho, cone, eps_h

    def w_of(self, V):
        return V * V if self.cone else V

    def fg(self, x):
        U, V = self.split(x)
        W = self.w_of(V)
        f, g, cache = super().fg(self.join(U, W))
        gU, gW = self.split(g)
        gW = gW.copy()
        if self.rho:
            G = np.matmul(W, W.transpose(0, 2, 1))
            rt = np.sqrt(G * G + self.eps_h ** 2)
            f += self.rho * 0.5 * float(np.sum(rt - G))
            gW += self.rho * 2.0 * np.matmul(0.5 * (G / rt - 1.0), W)
        if self.cone:
            gW = 2.0 * V * gW
        return f, self.join(gU, gW), cache

    def metric(self, x, cache, kron=True):
        U, V = self.split(x)
        if not self.cone:
            return super().metric(x, cache, kron)
        if "--cone-diag" in sys.argv:
            dU, dW = self.md.diag_gn(U, V * V, cache)
            dg = self.join(np.maximum(dU, 1e-12 * float(dU.max())), 4.0 * V * V * dW + 1e-6 * float(dW.max()))
            return (lambda v: dg * v), (lambda v: v / dg)
        # Kronecker metric of the W-space problem, pulled back through W = V*V (dW = 2 V dV), regularised near V = 0
        W = V * V
        dU = self.md.diag_gn(U, W, cache)[0]
        mfw, miw = T.kron_metric(self.md, self, W, cache, np.maximum(dU, 1e-12 * float(dU.max())), None)
        sc = 2.0 * np.abs(V) + 1e-2 * float(np.mean(np.abs(V)))

        def mf(v):
            a, w = self.split(v)
            return mfw(self.join(a, w * sc)) * self.join(np.ones_like(a), sc)

        def mi(v):
            a, w = self.split(v)
            return miw(self.join(a, w / sc)) * self.join(np.ones_like(a), 1.0 / sc)
        return mf, mi

    def retract(self, x, s):
        U, V = self.split(x + s)
        return self.join(T.unit(U), V)


def core_stats(W):
    neg = tot = corr = tax = l2 = 0.0
    for r in range(W.shape[0]):
        G = W[r] @ W[r].T
        neg += float(np.sum(np.maximum(-G, 0.0)))
        tot += float(np.sum(np.abs(G)))
        ev, V = np.linalg.eigh(np.abs(G))
        mneg = ev < -1e-12 * max(ev.max(), 1e-300)
        if mneg.any():
            Pn = (V[:, mneg]) @ V[:, mneg].T
            off = Pn - np.diag(np.diag(Pn))
            top = float(off.max())
            if top > 1e-14:
                corr += (1.0 - 1e-9) / top * float(-ev[mneg].sum()) / 2.0
        l = np.abs(W[r]).sum(0)
        s = W[r].sum(0)
        tax += 0.5 * float(np.sum(l * l - s * s))
        l2 += 0.25 * float(np.sum(l * l))
    return {"neg_mass": neg, "abs_mass": tot, "neg_fraction": neg / tot, "psd_correction": corr,
            "bound_entry_plus_psd": neg + corr, "copy_tax_stored_gauge": tax, "lambda2_like": l2}


P = ProbR2(md, ch, kappa * ch.step ** 2 / 12.0, rho, cone)
U0, W0 = md.random_init(1000 * seed + 17)
if "--init" in sys.argv:                                    # warm start from a stored basin (same design)
    z0 = np.load(T.CACHE / f"basin_{sys.argv[sys.argv.index('--init') + 1]}.npz")
    U0, W0 = z0["U"], z0["W"]
x0 = P.join(U0, np.sqrt(np.abs(W0)) if cone else W0)
h = []
x, _ = T.plbfgs(P, x0, 10 ** 7, tmax=secs, hist=h)
U, V = P.split(x)
U, W = U.copy(), P.w_of(V).copy()
e = md.e2(U, W)
_, _, cache = T.ProbU.fg(P, P.join(U, W))
row = {"tag": tag, "design": name, "kappa": kappa, "seconds": secs, "seed": seed, "cone": cone, "rho": rho,
       "iterations": len(h), "e_cont": e, "T_noise": P.noise_T(U, W, cache, grad=False),
       "sum_a2": float(np.sum(md.carriers(W, cache[2]) ** 2)), "l1_w": float(np.abs(W).sum())}
row["pred_naive_q_b7"] = 1e3 * float(np.sqrt((np.pi / 64) ** 2 / 12.0 * row["T_noise"]))
row.update(core_stats(W))
print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
np.savez(T.CACHE / f"basin_{tag}.npz", U=U, W=W, tie=tie, e_mHa=e)
T.dump(f"r2_basin_{tag}.json", row)
