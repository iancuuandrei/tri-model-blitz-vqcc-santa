# SPDX-License-Identifier: Apache-2.0
"""Angle quantization as a closest-vector problem on the Gauss-Newton curvature.

With H = J^T J in the angles (weights eliminated), rounding to a grid of step D costs
  naive       D^2/12 * tr H
  sequential  D^2/12 * sum_i R_ii^2     (Babai: round a few, re-solve everything still free)
  ideal       n D^2/(2 pi e) * exp(mean log eig H)   (sphere bound, reverse water-filled)
R_ii depends on the order, the product of all R_ii^2 does not, so a flat R profile is best.
"""
import femoco as f
import gn
import guard

import json
import sys
import time

import numpy as np

F4 = np.float32


def orders(diag, seed=0):
    n = diag.size
    flat = diag.ravel()
    rng = np.random.default_rng(seed)
    return {
        "random": rng.permutation(n),
        "stiff first": np.argsort(-flat),
        "soft first": np.argsort(flat),
        "naive": None,
    }


def babai(prob, diag, order, step, stages, seed=1, itmax=30, sizes=None):
    """Sequential rounding on the linear model with uniform rounding errors. Returns errors (Ha)."""
    R, B, C = prob.shape
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-0.5, 0.5, diag.size).astype(F4) * step
    x_t = np.zeros(diag.size, F4)
    x_w = np.zeros((R, B, C), F4)
    free = np.ones(diag.size, bool)
    wfac = prob.weight_factors()
    mt = 1e-7 * float(diag.mean())
    mw = 1e-7 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
    if order is None:
        order, stages = np.arange(diag.size), 1
    track = []
    for part in np.array_split(order, stages):
        x_t[part] += noise[part]
        free[part] = False
        gt, gw = prob.curvature(x_t.reshape(diag.shape), x_w)
        d_t, d_w, _ = gn.pcg(prob, -gt, -gw, free.reshape(diag.shape), diag, wfac, mt, mw, 0.03, itmax)
        x_t += d_t.ravel()
        x_w += d_w
        track.append(prob.step_norm(x_t.reshape(diag.shape), x_w) ** 0.5)
    return track


def spectrum(prob, diag, probes=6, steps=80, seed=2):
    """Lanczos quadrature nodes and weights for the angle curvature with weights eliminated.

    The weight block is eliminated by a preconditioned inner solve in each product.
    """
    R, B, C = prob.shape
    wfac = prob.weight_factors()
    mw = 1e-6 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
    none = np.zeros(diag.shape, bool)
    zero = np.zeros(diag.shape, F4)

    def product(v):
        gt, gw = prob.curvature(v, None)
        _, dw, _ = gn.pcg(prob, zero, -gw, none, diag, wfac, 0.0, mw, 0.02, 14)
        ht, _ = prob.curvature(None if False else zero, dw)
        return gt + ht

    rng = np.random.default_rng(seed)
    nodes, weights = [], []
    for _ in range(probes):
        q = rng.choice([-1.0, 1.0], diag.shape).astype(F4)
        q /= np.linalg.norm(q)
        Q, al, be = [q], [], []
        for j in range(steps):
            z = product(Q[-1]).astype(np.float64)
            al.append(float(np.sum(z * Q[-1])))
            for _ in range(2):
                for p in Q:
                    z -= np.sum(z * p) * p
            b = np.linalg.norm(z)
            if j == steps - 1 or b < 1e-12:
                break
            be.append(b)
            Q.append((z / b).astype(F4))
        e, v = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1))
        nodes.append(e.clip(1e-14))
        weights.append(v[0] ** 2 / probes)
    return np.concatenate(nodes), np.concatenate(weights)


def ideal(nodes, weights, n, brot):
    """Reverse water-filling with n*brot bits; a uniform angle has entropy power (2 pi)^2/(2 pi e)."""
    var = nodes * (2 * np.pi) ** 2 / (2 * np.pi * np.e)
    lo, hi = -60.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        rate = float(np.sum(weights * 0.5 * np.maximum(0, np.log2(var) - mid)))
        lo, hi = (mid, hi) if rate > brot else (lo, mid)
    return float(np.sqrt(n * np.sum(weights * np.minimum(var, 2.0**mid))))


def analyse(name, ref, stages=40, itmax=30, spectral=True):
    z = np.load(guard.WORK / f"cont-{name}.npz")
    prob = gn.Problem(ref, z["edges"])
    val, _ = prob.value(z["theta"], z["w"], grad=True)
    diag, s, a = prob.diagonal()
    step7 = 2 * np.pi / 128
    out = dict(e2_continuous=val**0.5, trace=float(diag.sum()), naive_no_refit=float(np.sqrt(step7**2 / 12 * diag.sum())))
    u = gn.kern.frames(z["theta"], z["edges"], False)[0]
    depth = f.split_depth(z["edges"])
    L = (u**2) @ depth
    out.update(sum_s2=float(np.sum(s**2)), s_max=float(s.max()), mean_depth=float(L.mean()),
               mean_depth_s2=float(np.sum(s**2 * L) / np.sum(s**2)), rank_one_share=float(1 - np.sum(4 * a**2 * s[:, None] ** 2) / diag.sum()))
    print(name, {k: round(v, 5) for k, v in out.items()}, flush=True)
    t0 = time.time()
    for label, order in orders(diag).items():
        tr = babai(prob, diag, order, step7, stages, itmax=itmax)
        out[f"sequential {label}"] = tr[-1]
        print(f"   {label:12s} 7-bit {1e3 * tr[-1]:8.3f} mHa   path {[round(1e3 * t, 2) for t in tr[:: max(1, len(tr) // 8)]]}  {time.time() - t0:.0f}s", flush=True)
    if spectral:
        nodes, weights = spectrum(prob, diag)
        n = diag.size
        out["log2_am_gm"] = float(np.log2(np.sum(weights * nodes)) - np.sum(weights * np.log2(nodes)))
        for b in (5, 6, 7, 8):
            out[f"ideal {b} bits"] = ideal(nodes, weights, n, b)
        np.savez(guard.WORK / f"spec-{name}.npz", nodes=nodes, weights=weights, n=n)
        print("   spectrum log2(AM/GM)", round(out["log2_am_gm"], 3), {k: round(1e3 * v, 3) for k, v in out.items() if k.startswith("ideal")}, f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ref = f.Ref()
    path = guard.WORK / "lattice.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name in sys.argv[1:]:
        res[name] = analyse(name, ref)
        path.write_text(json.dumps(res, indent=2))
    print("peak GiB", round(guard.peak_gib(), 2))
