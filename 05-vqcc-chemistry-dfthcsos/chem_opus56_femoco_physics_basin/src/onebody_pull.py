# SPDX-License-Identifier: Apache-2.0
"""One-body rows with a pull toward the eigenvectors while there is still freedom to spare.

Merit of a relaxation: || sum e_j r_j r_j' - h ||^2 + mu * sum_j |e_j|^q |r_j - v_j|^2.
Usage: onebody_pull.py <tree,tree,...> <mu:q,mu:q,...> [share] [target: r15 | exact]
"""
import guard
import trees

import importlib.util
import json
import math
import sys
import time

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
F64 = torch.float64


class Pulled(tr.OneBody):
    def __init__(self, h, edges, brot, mu, q):
        super().__init__(h, edges, brot)
        self.v = self.k.rows(self.theta, False)[0]  # the eigenvectors
        self.pull = mu * self.ev.abs() ** q

    def total(self, th):
        u = self.k.rows(th, False)[0]
        r = self.ev @ self.k.project(u) - self.h
        return float(r @ r + self.pull @ (u - self.v).square().sum(1)), r

    def step(self):
        val, r = self.total(self.theta)
        u, T = self.k.rows(self.theta)
        free = ~self.frozen
        A = torch.cat([self.ev[j] * self.k.dproject(u[j:j + 1], T[j][free[j]]) for j in range(76)])
        a2 = (T * T).sum(2)
        p = (self.pull[:, None] * a2)[free]
        g = A @ r - (self.pull[:, None] * torch.bmm(T, self.v.unsqueeze(2)).squeeze(2))[free]
        wide, old = len(A) > tr.D, 1.0
        for _ in range(10):
            d = p + self.damp
            if wide:
                s = d.rsqrt()
                A.mul_((s / old)[:, None])  # scaled in place to save memory
                old = s
                G = A.T @ A
                G.diagonal().add_(1.0)
                L, bad = torch.linalg.cholesky_ex(G)
                del G
                y = s * g
                x = -s * (y - A @ torch.cholesky_solve((A.T @ y)[:, None], L)[:, 0])
            else:
                G = A @ A.T
                G.diagonal().add_(d)
                L, bad = torch.linalg.cholesky_ex(G)
                x = -torch.cholesky_solve(g[:, None], L)[:, 0]
            if int(bad) == 0:
                x = torch.zeros(76, 75, dtype=F64).masked_scatter_(free, x)
                v = u + torch.bmm(x.unsqueeze(1), T).squeeze(1)
                th = torch.where(self.frozen, self.theta, self.k.angles(v / v.norm(dim=1, keepdim=True)))
                got = self.total(th)[0]
                if got < val:
                    self.theta, self.damp = th, max(self.damp * 0.2, 1e-10)
                    return val - got > 1e-3 * val
            self.damp = min(self.damp * 10.0, 10.0)
        return False


if __name__ == "__main__":
    ham = np.load(guard.WORK / "hamiltonian.npz")
    base = ham["base"]
    target = sys.argv[4] if len(sys.argv) > 4 else "r15"
    if target == "exact":
        h = base + tr.unpack(ham["M"] @ ham["dens"])
    else:
        z = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
        w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
        h = base - tr.unpack((np.asarray(z["H2_I"], float) - w.sum(1)).ravel() @ tr.factors(u, w))
    share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    named = {"default": np.array(tr.DEFAULT_TREE), "starter": trees.starter()}
    for tree in sys.argv[1].split(","):
        for rule in sys.argv[2].split(","):
            mu, q = map(float, rule.split(":"))
            t0 = time.time()
            one = Pulled(h, named[tree] if tree in named else np.load(guard.WORK / f"{tree}.npy"), 7, mu, q)
            a = 1e3 * one.run(share)
            t1 = time.time()
            dev = 1 - (one.rows() * one.v.numpy()).sum(1) ** 2
            b = 1e3 * one.polish()
            row = dict(target=target, tree=tree, mu=mu, q=q, share=share, locked=a, polished=b, median_deviation=float(np.median(dev)), seconds=time.time() - t0)
            print(f"{target} {tree} mu {mu:.0e} q {q} share {share}: locked {a:7.3f} polished {b:7.3f} mHa  median deviation {np.median(dev):.4f} [{t1 - t0:.0f}+{time.time() - t1:.0f}s]", flush=True)
            print(f"   peak commit {guard.peak_gib():.2f} GiB", flush=True)
            with open(guard.WORK / "onebody_pull.jsonl", "a") as o:
                o.write(json.dumps(row) + "\n")
