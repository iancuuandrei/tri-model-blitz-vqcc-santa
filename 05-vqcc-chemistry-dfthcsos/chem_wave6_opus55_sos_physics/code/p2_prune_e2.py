# SPDX-License-Identifier: Apache-2.0
"""Minimum error_2 reachable with a SUBSET of the public 7-bit two-body words.

Drops the k least important vectors per rho (importance = sum_c |w_b^rc|) and/or the m
smallest copies per rho, then minimizes ||V V^T - G||_F over the remaining continuous
weights only (words fixed -> no requantization).  No Lambda/structure constraints: this is
a LOWER bound on the error_2 any fixed-word refit of that subset can reach.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False


def min_e2(Pk, w0, wmask, G64, iters=1500, log=print, tag=""):
    dev = Pk.device
    idx = torch.tensor(np.flatnonzero(wmask.ravel()), device=dev)
    R, B, C = w0.shape
    x0 = w0.ravel()[np.flatnonzero(wmask.ravel())].copy()

    def Vm(x):
        w = torch.zeros(R * B * C, device=dev, dtype=x.dtype).index_put((idx,), x).view(R, B, C)
        return torch.einsum("rbp,rbc->prc", Pk, w).reshape(Pk.shape[-1], -1)

    st = {}

    def anchor(xnp):
        with torch.no_grad():
            V0 = Vm(torch.tensor(xnp, device=dev))
            st["V0_64"], st["V0"], st["F0"] = V0, V0.float(), (V0 @ V0.T - G64).float()

    def fg(xnp):
        x = torch.tensor(xnp, device=dev, requires_grad=True)
        V = Vm(x)
        D = (V - st["V0_64"]).float()
        F = st["F0"] + D @ st["V0"].T + st["V0"] @ D.T + D @ D.T
        f = (F.double() ** 2).sum() * 1e4  # scale: e2^2 ~ 4e-4
        f.backward()
        return float(f.detach()), x.grad.detach().cpu().numpy()

    x = x0
    t0 = time.time()
    for rnd in range(max(1, iters // 300)):
        anchor(x)
        res = minimize(fg, x, jac=True, method="L-BFGS-B", options=dict(maxiter=300, maxcor=30, ftol=1e-16, gtol=1e-14))
        x = res.x
        with torch.no_grad():
            V = Vm(torch.tensor(x, device=dev))
            e2 = float(torch.linalg.norm(V @ V.T - G64))
        log("  %s round %d  e2 %.6f mHa  (%.0fs)" % (tag, rnd, e2 * 1e3, time.time() - t0))
    w = np.zeros(R * B * C)
    w[np.flatnonzero(wmask.ravel())] = x
    return e2, w.reshape(R, B, C)


def main():
    sub = sys.argv[1]
    configs = [tuple(int(v) for v in c.split(":")) for c in sys.argv[2].split(",")]  # kdrop:mdrop
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    out = sys.argv[4] if len(sys.argv) > 4 else str(RF.ROOT / "runs" / "p2_prune_e2")
    ref = RF.load()
    w0, W0, edges, words = RF.load_submission(sub)
    u_all = RF.decode(words / 64.0, edges)
    R, B, C = w0.shape
    u = u_all[RF.N:].reshape(R, B, RF.N)
    dev = torch.device("cuda")
    Pk = torch.tensor(RF.pack(u), device=dev)
    G64 = torch.tensor(ref["G"], device=dev)
    imp = np.abs(w0).sum(axis=2)
    l1c = np.abs(w0).sum(axis=1)
    logf = open(out + ".log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    results = []
    for k, m in configs:
        bmask = np.ones((R, B), bool)
        cmask = np.ones((R, C), bool)
        for r in range(R):
            if k:
                bmask[r, np.argsort(imp[r])[:k]] = False
            if m:
                cmask[r, np.argsort(l1c[r])[:m]] = False
        wmask = bmask[:, :, None] & cmask[:, None, :]
        log("=== drop %d vectors/rho (B=%d), %d copies/rho (C=%d)" % (k, B - k, m, C - m))
        e2, w = min_e2(Pk, w0, wmask, G64, iters=iters, log=log, tag="k%d_m%d" % (k, m))
        results.append(dict(kdrop=k, mdrop=m, B=B - k, C=C - m, min_e2=e2))
        np.savez(out + "_k%d_m%d.npz" % (k, m), w=w, bmask=bmask, cmask=cmask)
        json.dump(results, open(out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
