# SPDX-License-Identifier: Apache-2.0
"""Optimize true fixed-shift SOS offsets and the copy gauge, then fit the one-body rows."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment, minimize

from fit import (
    MOON,
    OLD,
    D,
    N,
    T,
    decode,
    gram,
    i,
    j,
    matrices,
    norm,
    pack,
    s,
    source,
    target,
)

sys.path.insert(0, str(OLD))
# Read-only Apache-2.0 coordinate solver from the previous team stage.
from align import coordinate


class Physical:
    def __init__(self):
        with np.load(MOON / "femoco_cache.npz") as d:
            eta = int(d["electrons"])
            self.h1 = d["h1_thc"] - 0.5 * eta * d["S"] + float(d["beta_1"]) * np.eye(N)
            self.constant = -22140.27335 - float(d["ecore"]) + eta * float(d["beta_1"])
            self.fixed = {k: d[k] for k in ("H1_I", "Hsym_lower")}

    def h(self, x, o):
        return self.h1 - matrices((o.ravel() @ x.reshape(-1, D))[None])[0]

    def gap(self, x, o):
        e, v = np.linalg.eigh(self.h(x, o))
        sgn = np.sign(e) - 1
        g = self.constant + 0.5 * np.vdot(o, o) + np.dot(sgn, e)
        deriv = o - x @ (((v * sgn) @ v.T)[i, j] * s)
        return float(g), deriv

    def metrics(self, x, w, o, orb=None):
        h = self.h(x, o)
        ev, v = np.linalg.eigh(h)
        gap = self.gap(x, o)[0]
        lam = float(abs(ev).sum() + 0.25 * np.sum((abs(w).sum(1) + abs(o + w.sum(1))) ** 2))
        info = dict(
            E_gap=gap,
            Lambda=lam,
            lambda_eff=float(np.sqrt(gap * (2 * lam - gap))) if 0 < gap < lam else None,
        )
        if orb is not None:
            rows, cols = linear_sum_assignment(-abs(orb @ v))
            info["error_1"] = float(norm((orb[rows].T * ev[cols]) @ orb[rows] - h))
        return info

    def minimize(self, x, off, steps=80):
        def fun(z):
            val, g = self.gap(x, z.reshape(off.shape))
            return val, g.ravel()

        res = minimize(
            fun,
            off.ravel(),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=steps, ftol=1.0e-13, gtol=1.0e-8, maxcor=14),
        )
        return res.x.reshape(off.shape)


def rotate(w, o, rounds):
    # For any column pair the cost is concave in angle between coefficient
    # crossings. Test those crossings (including the identity coefficient).
    q = np.concatenate((w, (o + w.sum(1))[:, None, :]), axis=1)
    count = q.shape[-1]
    ix = np.arange(len(w))
    for sweep in range(rounds):
        for a in range(count):
            for b in range(a):
                u, v = q[:, :, a].copy(), q[:, :, b].copy()
                # t in [0,pi/2]. Crossings occur at tan(t)=v/u or -u/v.
                same = u * v >= 0
                c = np.where(same, abs(u), abs(v))
                sn = np.where(same, abs(v), abs(u))
                length = np.hypot(c, sn)
                # Ignore numerically zero crossings. Clipping the denominator
                # would turn these candidates into non-orthogonal scalings.
                length = np.where(length < 1.0e-20, 1.0, length)
                c, sn = c / length, sn / length
                order = np.argsort(sn, axis=1)

                def gather(x):
                    return np.take_along_axis(x, order, axis=1)

                c, sn = gather(c), gather(sn)
                su, sv = (
                    np.where(u == 0, np.sign(v), np.sign(u)),
                    np.where(v == 0, -np.sign(u), np.sign(v)),
                )
                change = (u != 0) & (v != 0)

                def signed(z, sign, flip):
                    t = z * sign
                    return t.sum(1, keepdims=True) - 2 * gather(t * (flip & change)).cumsum(1)

                l1 = c * signed(u, su, ~same) + sn * signed(v, su, ~same)
                l2 = c * signed(v, sv, same) - sn * signed(u, sv, same)
                cost = np.where(c * c + sn * sn > 0.99, l1 * l1 + l2 * l2, np.inf)
                pick = cost.argmin(1)
                ca, sa = c[ix, pick, None], sn[ix, pick, None]
                left, right = ca * u + sa * v, ca * v - sa * u
                better = (
                    abs(left).sum(1) ** 2 + abs(right).sum(1) ** 2
                    < abs(u).sum(1) ** 2 + abs(v).sum(1) ** 2
                ) & (ca[:, 0] ** 2 + sa[:, 0] ** 2 > 0.99)
                q[better, :, a] = left[better]
                q[better, :, b] = right[better]
        print("jacobi", sweep, 0.25 * np.sum(abs(q).sum(1) ** 2), flush=True)
    wt = q[:, :-1].copy()
    np.testing.assert_allclose(wt @ T(wt), w @ T(w), atol=1.0e-11, rtol=1.0e-11)
    return wt, q[:, -1] - wt.sum(1)


def finish(src, name, sweeps, goal=0.01995):
    h = target()
    ph = Physical()
    with np.load(src) as z:
        words, w, off, bits = z["words"], z["w"], z["off"], int(z["bits"])
    _, _, _, edges = source(8)
    u = decode(words * (2 * np.pi / (1 << bits)), edges)
    x = T(w) @ pack(u)
    g = gram(x)
    f = g - h
    error = float(norm(f))
    print("initial", error, ph.metrics(x, w, off), flush=True)
    if error >= 0.020:
        raise ValueError("Two-body fit not feasible")
    off = ph.minimize(x, off)
    print("min-gap", ph.metrics(x, w, off), flush=True)
    # Exact interval in squared global scale for the desired Frobenius ball.
    a, b, c = np.vdot(g, g), np.vdot(g, f), np.vdot(f, f)
    room = max(0.0, goal**2 - c)
    upper = float(np.sqrt(1 + (np.sqrt(b * b + a * room) - b) / a))
    target_gap = 3.91535

    def fun(z):
        return ph.gap(x * z, off)[0] - target_gap

    scale = 1.0
    if fun(1.0) > 0:
        scale = upper if fun(upper) > 0 else brentq(fun, 1.0, upper)
    w *= scale
    x *= scale
    off = ph.minimize(x, off)
    gap, grad = ph.gap(x, off)
    if gap < target_gap:
        val, v = np.linalg.eigh(x @ T(x))
        direction = v[:, :, 0] * np.sign((grad * v[:, :, 0]).sum(1)[:, None] + 1.0e-14)
        direction /= norm(direction)
        step = brentq(
            lambda z: ph.gap(x, off + z * direction)[0] - target_gap,
            0.0,
            np.sqrt(2 * (target_gap - gap)) + 0.001,
        )
        off += step * direction
    w, off = rotate(w, off, sweeps)
    x = T(w) @ pack(u)
    h1 = ph.h(x, off)
    one, orb = coordinate(h1, edges, bits, sweeps=9)
    metrics = ph.metrics(x, w, off, orb)
    metrics["error_2"] = float(norm(gram(x) - h))
    print(metrics, flush=True)
    result = dict(
        metrics=metrics,
        scale=scale,
        shape=list(w.shape),
        bits=bits,
        active=int((norm(w, axis=-1) > 0).sum() + N),
    )
    Path(name + ".json").write_text(json.dumps(result, indent=2) + "\n")
    assert (
        max(metrics["error_1"], metrics["error_2"]) <= 0.020
        and 3.914898 < metrics["E_gap"] < 0.05 * metrics["Lambda"]
        and metrics["Lambda"] > 49.0
    )
    np.savez(
        name + ".npz",
        angle_words=np.vstack((one, words.reshape(-1, N - 1))),
        bits=bits,
        U=u,
        W=w,
        H2_I=off + w.sum(1),
        tree_edges=edges,
        **ph.fixed,
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("name")
    ap.add_argument("--sweeps", type=int, default=5)
    ap.add_argument("--goal", type=float, default=0.01995)
    finish(**vars(ap.parse_args()))
