# SPDX-License-Identifier: Apache-2.0
"""Joint integer coordinate descent and damped one-body offset alignment."""
import argparse
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from model import Reference, encode, decode, match, factors, pack, unpack, save_json, N, D


def coordinate(h, edges, bits, words=None, sweeps=6):
    eig, v = np.linalg.eigh(h)
    if words is None:
        words = encode(v.T, edges, bits)
    else:
        words = words.copy()
    rows = decode(words, edges, bits)
    lam, residual = match(h, rows)
    circle = 1 << bits
    theta = np.arange(circle) * (2*np.pi / circle)
    c, s = np.cos(theta), np.sin(theta)
    moves = np.array([0, -1, 1, -2, 2])
    for sweep in range(sweeps):
        previous = np.linalg.norm(residual)
        snapshot = words.copy()
        for row in np.argsort(-np.abs(lam)):
            weight = lam[row]
            if abs(weight) < .00015:
                continue
            y = rows[row].copy()
            env = residual - weight*np.outer(y, y)
            w = words[row]
            # Backward pass gives the unit suffixes of each of the two branches.
            # A change in the current angle only affects this two-dimensional plane.
            basis = np.eye(N)
            branches = np.empty((N-1, 2, N))
            for k in reversed(range(N-1)):
                lhs, rhs = edges[k]
                branches[k, 0] = basis[lhs]
                branches[k, 1] = basis[rhs]
                basis[lhs] = c[w[k]]*basis[lhs] + s[w[k]]*basis[rhs]
            prefix = np.zeros(N)
            prefix[0] = 1.
            env_y = env @ y
            transformed = (branches.reshape(-1, N) @ env).reshape(branches.shape)
            quadratic = np.sum(transformed * branches, axis=2)
            mixed = 2*np.sum(transformed[:, 0] * branches[:, 1], axis=1)
            choices = (w[:, None] + moves) % circle
            dc = c[choices] - c[w, None]
            ds = s[choices] - s[w, None]
            quad = dc**2 * quadratic[:, 0, None] + ds**2 * quadratic[:, 1, None] + dc*ds*mixed[:, None]
            for k, (lhs, rhs) in enumerate(edges):
                amp = prefix[lhs]
                if abs(amp) < 1.e-14:
                    continue
                a, b = branches[k] @ env_y
                idx = int(np.argmin(weight*amp*(2*a*dc[k] + 2*b*ds[k] + amp*quad[k])))
                if idx:
                    delta = amp*np.array([dc[k, idx], ds[k, idx]])
                    y += delta @ branches[k]
                    env_y += delta @ transformed[k]
                    w[k] = choices[k, idx]
                prefix[lhs] = amp*c[w[k]]
                prefix[rhs] = amp*s[w[k]]
            rows[row] = y
            residual = env + weight*np.outer(y, y)
        rows = decode(words, edges, bits)
        lam, residual = match(h, rows)
        if np.linalg.norm(residual) >= previous - 1.e-12:
            words = snapshot
            rows = decode(words, edges, bits)
            break
    return words, rows


def gap_val_grad(ref, x, off):
    h = ref.one(x, off)
    ev, v = np.linalg.eigh(h)
    gap = ref.g0 + .5*np.vdot(off, off) + np.sum(np.abs(ev)-ev)
    grad = off - x @ pack((v*(np.sign(ev)-1.)) @ v.T)
    return float(gap), grad


def tune_gap(ref, x, off, goal=3.925):
    # Shift along a weak pooled direction to minimize disturbance of h1_prime.
    gap, grad = gap_val_grad(ref, x, off)
    if gap > goal:
        for _ in range(35):
            if gap < goal+.0002:
                break
            def objective(alpha):
                value, g = gap_val_grad(ref, x, off - alpha*grad)
                return value, -float(np.vdot(grad, g))
            hi = 1.
            if objective(hi)[1] > 0.:
                hi = brentq(lambda a: objective(a)[1], 0., hi)
            if objective(hi)[0] < goal:
                hi = brentq(lambda a: objective(a)[0]-goal, 0., hi)
            off = off - hi*grad
            gap, grad = gap_val_grad(ref, x, off)
        return off
    a, q = np.linalg.eigh(x @ x.swapaxes(-1, -2))
    direction = q[:, :, 0] * np.sign((grad*q[:, :, 0]).sum(1)[:, None]+1.e-15)
    direction /= np.linalg.norm(direction)
    scale = brentq(lambda t: gap_val_grad(ref, x, off + t*direction)[0]-goal, 0., np.sqrt(2*(goal-gap))+1.e-6)
    return off + scale*direction


def align(ref, x, w, off, bits, iterations, ridge, target=.01940):
    off = tune_gap(ref, x, off)
    h = ref.one(x, off)
    data, rows = coordinate(h, ref.edges, bits, sweeps=7)
    a = x.reshape(-1, D)
    history = []
    ch = None
    for i in range(iterations+1):
        err = match(h, rows)[1]
        gap = gap_val_grad(ref, x, off)[0]
        history.append(dict(iteration=i, error_1=float(np.linalg.norm(err)), E_gap=float(gap)))
        print(history[-1], flush=True)
        if history[-1]["error_1"] <= target or i == iterations:
            break
        if ch is None:
            ch = cho_factor(a @ a.T + ridge*np.eye(len(a)))
        d = -cho_solve(ch, a @ pack(err)).reshape(off.shape)
        off = off + d
        if gap_val_grad(ref, x, off)[0] <= 3.916:
            off = tune_gap(ref, x, off, goal=3.920)
        h = ref.one(x, off)
        data, rows = coordinate(h, ref.edges, bits, words=data, sweeps=2)
    return data, rows, off, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--ridge", type=float, default=.0015)
    parser.add_argument("--iters", type=int, default=9)
    args = parser.parse_args()
    ref = Reference()
    with np.load(args.source) as d:
        words, w, off, bits = d["words"], d["w"], d["off"], int(d["bits"])
    u = decode(words, ref.edges, bits)
    x = factors(u, w)
    data, rows, off, history = align(ref, x, w, off, bits, args.iters, args.ridge)
    metrics = ref.metrics(x, w, off, rows)
    print(metrics, flush=True)
    save_json(args.output+".json", dict(history=history, metrics=metrics, bits=bits, shape=list(w.shape)))
    if not (metrics["error_1"] <= .020 and metrics["error_2"] <= .020 and
            3.914898 < metrics["E_gap"] < .05*metrics["Lambda"] and metrics["Lambda"] > 49.):
        raise ValueError("Coefficient gates failed")
    np.savez(args.output+".npz", U=u, W=w, H2_I=off+w.sum(1), tree_edges=ref.edges,
             bits=bits, angle_words=np.vstack([data, words.reshape(-1, N-1)]), **ref.shifts)


if __name__ == "__main__":
    main()
