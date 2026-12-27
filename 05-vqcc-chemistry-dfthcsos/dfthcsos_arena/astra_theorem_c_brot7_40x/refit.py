# SPDX-License-Identifier: Apache-2.0
"""Damped Gauss-Newton on decoded projectors, with separable preconditioning."""
import argparse
import time
from pathlib import Path
import numpy as np
from model import Reference, decode, factors, phi, err, save_json, D


def apply_j(x, change):
    g = x.reshape(-1, D).T @ change.reshape(-1, D)
    return g + g.T


def apply_adj(p, x, f):
    h = (x.reshape(-1, D) @ (f + f.T)).reshape(x.shape)
    return p @ h.swapaxes(1, 2)


def solve(ref, words, w, off, bits, steps, rounds, damping, stem, lengths=None):
    u = decode(words, ref.edges, bits)
    start = time.monotonic()
    p = np.empty((*w.shape[:2], D), np.float32)
    for i, block in enumerate(u):
        p[i] = phi(block)
        if lengths is not None:
            p[i, lengths[i]:] = 0.
            assert not np.any(w[i, lengths[i]:])
    gp = p @ p.swapaxes(-1, -2)
    a, q = np.linalg.eigh(gp.astype(float))
    a = np.maximum(a, 0)
    q = q.astype(np.float32)
    history = []
    x64 = factors(u, w)
    print("initial", ref.metrics(x64, w, off))
    for cycle in range(rounds):
        x = x64.astype(np.float32)
        h = x64.reshape(-1, D)
        f = (h.T @ h - ref.h).astype(np.float32)
        b, v = np.linalg.eigh(x64 @ x64.swapaxes(-1, -2))
        v = v.astype(np.float32)
        denom = (1 / (damping + 2 * a[:, :, None] * b[:, None, :])).astype(np.float32)

        def precondition(r):
            return q @ ((q.swapaxes(1, 2) @ r @ v) * denom) @ v.swapaxes(1, 2)

        delta = np.zeros_like(w, dtype=np.float32)
        r = -apply_adj(p, x, f)
        search = precondition(r)
        rz = float(np.vdot(r, search))
        for t in range(steps):
            z = apply_j(x, search.swapaxes(1, 2) @ p)
            alpha = rz / (float(np.vdot(z, z)) + damping * float(np.vdot(search, search)))
            delta += alpha * search
            f += alpha * z
            r -= alpha * (apply_adj(p, x, z) + damping * search)
            d = precondition(r)
            new = float(np.vdot(r, d))
            search = d + (new / rz) * search
            rz = new
            val = float(np.linalg.norm(f))
            print(cycle, t+1, val, float(np.linalg.norm(delta)), round(time.monotonic()-start, 2), flush=True)
            if val < 0.0186 or rz < 1e-16:
                break
        # The linearized problem omits the second-order Gram term. Check the
        # actual nonlinear loss and explicitly backtrack in double precision.
        best = err(x64, ref.h)
        dx = factors(u, delta.astype(float))
        for step in (1., 0.5, 0.25, 0.125):
            xt = x64 + step * dx
            if err(xt, ref.h) < best:
                w = w + step * delta.astype(float)
                x64 = xt
                break
        metrics = ref.metrics(x64, w, off)
        history.append(metrics)
        print(cycle, metrics, flush=True)
        extra = {} if lengths is None else dict(lengths=lengths)
        checkpoint = Path(stem + ".tmp.npz")
        np.savez(checkpoint, words=words, w=w, off=off, bits=bits, **extra)
        checkpoint.replace(stem + ".npz")
        save_json(stem + ".json", history)
        if metrics["error_2"] < .01965:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--steps", type=int, default=13)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--damping", type=float, default=1e-5)
    parser.add_argument("--stem")
    args = parser.parse_args()
    with np.load(args.source) as d:
        solve(Reference(), d["words"], d["w"], d["off"], int(d["bits"]),
              args.steps, args.rounds, args.damping, args.stem or str(Path(args.source).with_suffix("")) + "_cg",
              d["lengths"] if "lengths" in d else None)


if __name__ == "__main__":
    main()
