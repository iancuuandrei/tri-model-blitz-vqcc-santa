# SPDX-License-Identifier: Apache-2.0
"""Real FeMoCo fixed-grid optimization in packed symmetric pair space."""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "astra_theorem_c_brot7_40x"
MOON = HERE.parents[1] / "moonshot_dfthcsos"
N = 76
i, j = np.tril_indices(N)
D = len(i)
s = np.where(i == j, 1.0, np.sqrt(2.0))


def T(a):
    return a.swapaxes(-1, -2)


norm = np.linalg.norm


def pack(u):
    # Work in blocks to avoid two R*B*D gathers.
    out = np.empty((*u.shape[:-1], D), u.dtype)
    for k in range(len(u)):
        v = u[k].T.copy()
        out[k] = (v[i] * v[j] * s.astype(u.dtype)[:, None]).T
    return out


def matrices(p):
    z = np.empty((*p.shape[:-1], N, N), p.dtype)
    z[..., i, j] = z[..., j, i] = p / s.astype(p.dtype)
    return z


def decode(t, edges, amp=False):
    a = np.zeros((*t.shape[:-1], N), dtype=t.dtype)
    a[..., 0] = 1.0
    v = np.empty_like(t)
    c = np.cos(t)
    sn = np.sin(t)
    for k, (p, q) in enumerate(edges):
        parent = a[..., p].copy()
        v[..., k] = parent
        a[..., p] = c[..., k] * parent
        a[..., q] = sn[..., k] * parent
    if amp:
        return a, (v, c, sn)
    return a


def vjp(g, tape, edges):
    v, c, sn = tape
    result = np.empty_like(v)
    g = g.copy()
    for k in reversed(range(len(edges))):
        p, q = edges[k]
        result[..., k] = v[..., k] * (c[..., k] * g[..., q] - sn[..., k] * g[..., p])
        g[..., p] = c[..., k] * g[..., p] + sn[..., k] * g[..., q]
    return result


def angles(u, edges):
    v = u.copy()
    t = np.zeros((*u.shape[:-1], N - 1))
    for k in reversed(range(len(edges))):
        p, q = edges[k]
        t[..., k] = np.arctan2(v[..., q], v[..., p])
        v[..., p] = np.hypot(v[..., p], v[..., q])
    return t


def target():
    with np.load(MOON / "femoco_eigh.npz") as z:
        return z["G_target"].astype(float)


def source(b):
    with zipfile.ZipFile(OLD / ("official_dfthcsos.zip" if b == 8 else "lean7_dfthcsos.zip")) as f:
        with np.load(io.BytesIO(f.read("dfthcsos/submission.npz"))) as a:
            d = dict(a)
    w = d["W"]
    edges = d["tree_edges"].astype(int)
    t = d["angle_words"][N:].reshape(*w.shape[:2], N - 1) * (2 * np.pi / (1 << b))
    return decode(t, edges), w, d["H2_I"] - w.sum(1), edges


def gram(x):
    y = x.reshape(-1, x.shape[-1])
    return y.T @ y


def compress(u, w, off, c):
    x = T(w) @ pack(u)
    e, v = np.linalg.eigh(x @ T(x))
    q = v[:, :, -c:]
    return w @ q, (off[:, None] @ q)[:, 0]


def merge(b, c, h):
    u, w, off, edges = source(b)
    x = T(w) @ pack(u)
    print("ZIP", b, w.shape, norm(gram(x) - h), flush=True)
    # Associate interpolation children with the common 10-bit parents.
    with np.load(HERE.parent / "island_astra_v2_sparseframe/refined.npz") as z:
        fine = decode(z["angle_words"][N:].reshape(len(w), 60, -1) * (2 * np.pi / 1024), edges)
    corr = u @ T(fine)
    idx = abs(corr).argmax(-1)
    a = np.eye(60)[idx]
    mass = norm(w @ (x @ T(x)), axis=-1) ** 0.5
    new = T(a * mass[..., None]) @ (u * np.sign(np.take_along_axis(corr, idx[..., None], -1)))
    v = norm(new, axis=-1, keepdims=True)
    new = np.where(v > 1.0e-10, new / np.maximum(v, 1.0e-10), fine)
    # Tune representative orientation towards the original high-precision seed.
    u = fine * 0.84 + 0.16 * new
    u /= norm(u, axis=-1, keepdims=True)
    p = pack(u)
    wg = np.linalg.solve(p @ T(p) + 1.0e-6 * np.eye(60), p @ T(x))
    wg, off = compress(u, wg, off, c)
    print("merged", wg.shape, norm(gram(T(wg) @ p) - h), flush=True)
    return angles(u, edges), wg, off, edges


def differential(p, w, h):
    x = T(w) @ p
    f = gram(x) - h
    # cyclic trace d||X^T X-H||^2/4 = <X(X^T X-H),dX>
    g = (x.reshape(-1, D) @ f).reshape(x.shape)
    return f, x, g, p @ T(g)


def grad_angle(u, tape, w, g, edges):
    out = np.empty_like(u)
    for r in range(len(u)):
        out[r] = 2 * (matrices(w[r] @ g[r]) @ u[r, ..., None])[..., 0]
    return vjp(out, tape, edges)


def fit(h, t, w, edges, dt, steps, penalty=None, mask=None):
    """Fixed preconditioner over one L-BFGS restart. Penalty in diagonal Hessian units."""
    u, tape = decode(t, edges, True)
    p = pack(u)
    if mask is not None:
        assert penalty is None
        p[~mask] = 0
    x = T(w) @ p
    a, frame_basis = np.linalg.eigh(p @ T(p))
    b, r = np.linalg.eigh(x @ T(x))
    scale = 1 / np.sqrt(np.maximum(a[..., None] * b[:, None, :], 0.0) + 0.00008)
    norm2 = np.sum(w * (w @ (x @ T(x))), axis=-1)
    diag = 2 * norm2[..., None] * tape[0] ** 2
    tau = 1 / np.sqrt(diag + np.maximum(1.0e-7, norm2[..., None] * 0.0007))
    joint = penalty is not None
    h32 = h.astype("f")
    p0 = p.astype("f")

    def unscale(z):
        dw = z[: w.size].reshape(w.shape)
        th = t + tau * z[w.size :].reshape(t.shape) if joint else t
        delta = frame_basis @ (scale * dw) @ T(r)
        if mask is not None:
            delta[~mask] = 0.0
        return th, w + delta

    count = 0

    def fun(z):
        nonlocal count
        th, w1 = unscale(z)
        if joint:
            v, tap = decode(th.astype("f"), edges, True)
        ww = w1.astype("f")
        f, x, g, gw = differential(pack(v) if joint else p0, ww, h32)
        value = 0.25 * float(np.vdot(f, f))
        grad = (scale * (T(frame_basis) @ gw @ r)).ravel()
        if joint:
            arg = (np.pi / dt) * th
            scale0 = penalty * (dt / np.pi) ** 2 * diag * 0.5
            value += float(np.sum(scale0 * np.sin(arg) ** 2))
            gt = grad_angle(v, tap, ww, g, edges) + np.pi / dt * scale0 * np.sin(2 * arg)
            grad = np.r_[grad, (tau * gt).ravel()]
        count += 1
        if count == 1 or count % 8 == 0:
            print("LBFGS", penalty, count, norm(f), value, flush=True)
        return value, grad

    result = minimize(
        fun,
        np.zeros(w.size + joint * t.size),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": steps, "gtol": 1.0e-10, "ftol": 1.0e-14, "maxcor": 7, "maxls": 8},
    )
    return unscale(result.x)


def rank_steps(t, w, h, edges, dt, count=320):
    """Exact sequential rank-two test using a small incremental Gram update."""
    u, tape = decode(t, edges, True)
    p = pack(u)
    f, x, g, gw = differential(p, w, h)
    deriv = grad_angle(u, tape, w, g, edges)
    curvature = 2 * np.sum(w * (w @ (x @ T(x))), axis=-1)[..., None] * tape[0] ** 2
    expected = abs(deriv) * dt - 0.5 * curvature * dt * dt
    flat = np.argsort(-expected.reshape(-1))
    ids = np.array(np.unravel_index(flat[:count], t.shape)).T
    ids = ids[expected[tuple(ids.T)] > 1.0e-14]
    if not len(ids):
        return t, 0
    # Test at most one proposal per projector so d itself stays current.
    _, id0 = np.unique(ids[:, 0] * w.shape[1] + ids[:, 1], return_index=True)
    ri, bi, ki = ids[np.sort(id0)].T
    new = t[ri, bi].copy()
    new[np.arange(len(ki)), ki] -= np.sign(deriv[ri, bi, ki]) * dt
    delta = pack(decode(new, edges)[None])[0] - p[ri, bi]
    prod = delta @ f
    # F_k = F_0 + sum(d z^T + z d^T), z = v + 0.5 alpha d
    z = np.empty_like(delta)
    n = 0
    for m, (rr, bb, k) in enumerate(zip(ri, bi, ki)):
        d = delta[m].copy()
        w0 = w[rr, bb]
        y = w0 @ x[rr] + 0.5 * (w0 @ w0) * d
        df = prod[m].copy()
        if n:
            df += (delta[:n] @ d) @ z[:n] + (z[:n] @ d) @ delta[:n]
        gain = 4 * (df @ y) + 2 * ((d @ d) * (y @ y) + (d @ y) ** 2)
        if gain < -1.0e-16:
            delta[n] = d
            z[n] = y
            x[rr] += w0[:, None] * d
            t[rr, bb, k] = new[m, k]
            n += 1
    return t, n


def run(name, b, c, base, steps):
    start = time.monotonic()
    h = target()
    dt = 2 * np.pi / (1 << b)
    t, w, off, edges = merge(base, c, h)
    hist = []

    def measure(stage, t, w, extra=None):
        value = float(norm(gram(T(w) @ pack(decode(t, edges))) - h))
        record = dict(stage=stage, error_2=value, elapsed=time.monotonic() - start, **(extra or {}))
        print(record, flush=True)
        hist.append(record)
        Path(name + ".json").write_text(json.dumps(hist, indent=2) + "\n")
        return value

    measure("rounded", np.rint(t / dt) * dt, w)
    for penalty in (0.0, 0.75, 3.0, 15.0):
        t, w = fit(h, t, w, edges, dt, steps, penalty)
        measure("qat", t, w, {"penalty": penalty})
    t = dt * np.rint(t / dt)
    measure("snapped", t, w)
    for k in range(3):
        t, w = fit(h, t, w, edges, dt, steps * 2)
        measure("weight", t, w)
        t, n = rank_steps(t, w, h, edges, dt, 640)
        measure("integer", t, w, {"accepted": n})
        np.savez(name + ".npz", words=np.rint(t / dt).astype(int) % (1 << b), w=w, off=off, bits=b)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("b", type=int)
    ap.add_argument("c", type=int)
    ap.add_argument("base", type=int)
    ap.add_argument("--steps", type=int, default=10)
    run(**vars(ap.parse_args()))
