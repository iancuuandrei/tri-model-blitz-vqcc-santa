# SPDX-License-Identifier: Apache-2.0
"""Trim and reoptimize a certified frame with sensitivity-aware rank and row budgets."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fit import (
    D,
    T,
    angles,
    compress,
    decode,
    fit,
    grad_angle,
    gram,
    norm,
    pack,
    rank_steps,
    source,
    target,
)


def cut(w, u, off, cap, leverage=False):
    # Projector influence, then restricted least squares within each group.
    p = pack(u)
    x = T(w) @ p
    influence = norm(w @ x, axis=-1)
    if leverage:
        # Leave-one-out projector residual after optimal compensation by all other rows.
        used = norm(w, axis=-1) > 0
        pg = p * used[:, :, None]
        gi = np.linalg.inv(pg @ T(pg) + 0.0001 * np.eye(w.shape[1]))
        influence /= np.sqrt(np.diagonal(gi, axis1=1, axis2=2))
    keep = np.argsort(-influence.ravel(), kind="stable")[:cap]
    q = np.zeros_like(influence, dtype=bool)
    q.ravel()[keep] = True
    out = np.zeros_like(w)
    for r in range(len(w)):
        ix = np.nonzero(q[r])[0]
        a = p[r, ix]
        out[r, ix] = np.linalg.solve(
            a @ a.T + 1.0e-5 * np.eye(len(ix)), a @ x[r].T + 1.0e-5 * w[r, ix]
        )
    return out


def clean(t, w):
    order = np.argsort(-norm(w, axis=2), kind="stable")
    ii = np.arange(len(w))[:, None]
    return t[ii, order], w[ii, order]


def sweep(t, w, h, edges, dt, rng, rounds):
    # Large batches of disjoint projected integer steps, backtracked on the Gram norm.
    h32 = h.astype("f")
    w32 = w.astype("f")
    proposal = t
    best = float("inf")
    rate = 0.3
    for step in range(rounds + 1):
        u, tape = decode(proposal.astype("f"), edges, True)
        p = pack(u)
        x = T(w32) @ p
        f = gram(x) - h32
        error = float(norm(f))
        if error < best:
            t = proposal
            best = error
            if step == rounds:
                break
            g = (x.reshape(-1, D) @ f).reshape(x.shape)
            grad = grad_angle(u, tape, w32, g, edges)
            curvature = 2 * np.sum(w32 * (w32 @ (x @ T(x))), axis=-1)[..., None] * tape[0] ** 2
            move = np.where(abs(grad) > 0.505 * dt * curvature + 1.0e-13, -np.sign(grad), 0)
            rate = min(0.45, rate * 1.12)
        else:
            rate *= 0.52
        if rate < 0.003:
            break
        proposal = t + dt * move.astype(float) * (rng.random(t.shape) < rate)
        if step % 5 == 0:
            print("sweep", step, error, best, rate, flush=True)
    return t


def train(name, c, cap, cycles, steps, rounds, src=None, leverage=False):
    rng = np.random.default_rng(216)
    start = time.monotonic()
    h = target()
    dt = np.pi / 128.0
    u, w, off, edges = source(8)
    if src:
        with np.load(src) as z:
            w = z["w"]
            off = z["off"]
            u = decode(z["words"] * dt, edges)
    w = cut(w, u, off, cap, leverage)
    # Pack away zeros, keep shape for the archive.
    t, w = clean(dt * np.rint(angles(u, edges) / dt), w)
    active = norm(w, axis=-1) > 0
    size = active.sum(1).max()
    t, w = t[:, :size], w[:, :size]
    active = active[:, :size]
    u = decode(t, edges)
    if c < w.shape[2]:
        w, off = compress(u, w, off, c)
    print("trim", size, active.sum(), w.shape, time.monotonic() - start, flush=True)
    hist = []
    best = np.inf

    def save(stage):
        nonlocal best
        value = float(norm(gram(T(w) @ pack(decode(t, edges))) - h))
        rec = dict(error_2=value, stage=stage, elapsed=time.monotonic() - start)
        print(rec, flush=True)
        hist.append(rec)
        Path(name + ".json").write_text(json.dumps(hist, indent=2) + "\n")
        if value < best:
            best = value
            words = np.pad(np.rint(t / dt).astype(int) % 256, ((0, 0), (0, 132 - size), (0, 0)))
            ww = np.pad(w, ((0, 0), (0, 132 - size), (0, 0)))
            np.savez(name + ".tmp.npz", words=words, w=ww, off=off, bits=8, lengths=active.sum(1))
            Path(name + ".tmp.npz").replace(name + ".npz")

    save("initial")
    for q in range(cycles):
        t, w = fit(h, t, w, edges, dt, steps, mask=active)
        save("weight")
        t = sweep(t, w, h, edges, dt, rng, rounds)
        save("sweep")
        t, accepted = rank_steps(t, w, h, edges, dt, 800)
        save("rank2:" + str(accepted))
        if best < 0.01958:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("c", type=int)
    ap.add_argument("cap", type=int)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--src")
    ap.add_argument("--leverage", action="store_true")
    train(**vars(ap.parse_args()))
