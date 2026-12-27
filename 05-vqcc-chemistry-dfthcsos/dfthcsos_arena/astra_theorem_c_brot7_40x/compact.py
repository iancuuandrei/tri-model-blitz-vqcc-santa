# SPDX-License-Identifier: Apache-2.0
"""Localized initialization, PSD group refits, sphere-constrained L-BFGS."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from model import CACHE, Reference, N, D, err, phi, factors, encode, decode, unit, unpack, save_json

SHAPES = [(16, 24, 21), (15, 26, 21), (10, 36, 34), (8, 44, 42)]


def quartimax(z, steps=14):
    q = np.eye(z.shape[1])
    for _ in range(steps):
        y = z @ q
        a, _, b = np.linalg.svd(z.T @ (y*y*y), full_matrices=False)
        q = a @ b
    return (z @ q).T


def initialize(modes, r, b):
    # Distribute spatially distinct modes across groups, then pick the leading
    # eigenvectors of their per-orbital second moments.
    gram = modes @ modes.T
    strength = gram.diagonal()
    sim = gram**2 / np.outer(strength, strength)
    seeds = []
    remaining = strength.copy()
    for _ in range(r):
        k = remaining.argmax()
        seeds.append(k)
        remaining *= (1 - np.clip(sim[k], 0, 1))**2
        remaining[k] = 0
    clusters = sim[seeds].argmax(0)
    out = []
    for i, k in enumerate(seeds):
        mats = unpack(modes[clusters == i])
        moment = mats.reshape(-1, N).T @ mats.reshape(-1, N)
        _, v = np.linalg.eigh(moment)
        out.append(v[:, -b:].T)
    return np.stack(out)


def blockfit(p, c, h, start=None, sweeps=3, ridge=1e-8):
    r, b, d = p.shape
    m = np.zeros((r, b, c)) if start is None else start.copy()
    x = m.swapaxes(1, 2) @ p
    y = x.reshape(-1, d)
    f = h - y.T @ y
    l = np.linalg.cholesky(p @ p.swapaxes(-1, -2) + ridge*np.eye(b))
    a = np.linalg.solve(l, p)
    for _ in range(sweeps):
        for i in range(r):
            f += x[i].T @ x[i]
            v, q = np.linalg.eigh(a[i] @ f @ a[i].T)
            k = min(c, b)
            m[i, :, :k] = np.linalg.solve(l[i].T, q[:, -k:]*np.sqrt(np.maximum(0., v[-k:])))
            x[i] = m[i].T @ p[i]
            f -= x[i].T @ x[i]
    return m


def loss_grad(vector, shape, z):
    r, b, c = shape
    raw = vector[:r*b*N].reshape(r, b, N)
    w = vector[r*b*N:].reshape(r, b, c)
    u = unit(raw)
    p = phi(u)
    x = w.swapaxes(1, 2) @ p
    y = x.reshape(-1, D)
    g = y @ y.T
    a = y @ z
    obj = np.vdot(g, g) - 2*np.vdot(a, a)
    gx = (4*(g @ y - a @ z.T)).reshape(r, c, D)
    gw = p @ gx.swapaxes(-1, -2)
    gp = w @ gx
    gu = 2*np.einsum("abij,abj->abi", unpack(gp), u)
    gu -= u*np.sum(gu*u, axis=2, keepdims=True)
    gu /= np.linalg.norm(raw, axis=2, keepdims=True)
    return float(obj), np.r_[gu.ravel(), gw.ravel()]


def fit(ref, z, modes, shape, steps):
    r, b, c = shape
    u = initialize(modes, r, b)
    w = blockfit(phi(u), c, ref.h)
    out = {"shape": list(shape), "initial": err(factors(u, w), ref.h), "optimizations": []}
    print(out, flush=True)
    for depth, iters in ((128, steps), (340, steps)):
        result = minimize(loss_grad, np.r_[u.ravel(), w.ravel()], jac=True, args=(shape, z[:, :depth]),
                          method="L-BFGS-B", options=dict(maxiter=iters, maxcor=12, ftol=1.e-14))
        u = unit(result.x[:r*b*N].reshape(r, b, N))
        w = result.x[r*b*N:].reshape(r, b, c)
        w = blockfit(phi(u), c, ref.h, w, sweeps=2)
        out["optimizations"].append(dict(depth=depth, iterations=int(result.nit),
                                         full_error_2=err(factors(u, w), ref.h)))
        print(out, flush=True)
    for bits in (7, 5):
        words = encode(u, ref.edges, bits)
        v = decode(words, ref.edges, bits)
        fit_w = blockfit(phi(v), c, ref.h, w, sweeps=3)
        out[f"error_2_{bits}bit"] = err(factors(v, fit_w), ref.h)
        if bits == 7:
            np.savez("runs/shape_%dx%dx%d.npz" % shape, u=u, w=w, words=words, discrete_w=fit_w)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=70)
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    ref = Reference()
    with np.load(CACHE / "femoco_h2s_eigs.npz") as f:
        z = f["vecs"][:, :340].astype(float) * np.sqrt(f["eigs"][:340])
    modes = quartimax(z)
    np.savez("runs/quartimax.npz", modes=modes)
    log = {"rank340_error": err(modes, ref.h), "steps_per_stage": args.steps, "trials": []}
    for shape in SHAPES:
        log["trials"].append(fit(ref, z, modes, shape, args.steps))
        save_json("compact.json", log)
        print(log["trials"][-1], flush=True)
