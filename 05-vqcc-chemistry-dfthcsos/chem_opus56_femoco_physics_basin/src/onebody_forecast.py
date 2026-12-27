# SPDX-License-Identifier: Apache-2.0
"""What a tree does to the one-body rows. h1' has 2,850 reachable equations (pairs of eigenvectors) and
5,700 angles; the stiffest 2,850 angles can be rounded for free, the softest 2,850 pay.

forecast^2 = step^2 / 12 * sum of the squared distances of each of the last angles' columns from the span
of the columns locked after it (exact linear algebra on the first-order model, no search).
"""
import femoco as f
import guard
import trees

import json
import sys
import time

import numpy as np

N, E = 76, 75


def eig(h):
    ev, vec = np.linalg.eigh(h)
    return ev, vec.T


def tangents(rows, edges):
    import kern
    th = f.angles_of(rows, edges)
    return kern.frames(th, np.asarray(edges))[1]  # (76, 75, 76)


def forecast(ev, rows, edges, brot=7):
    T = tangents(rows, edges)
    a2 = (T**2).sum(2)
    H = 2.0 * ev[:, None] ** 2 * a2
    # In the eigenbasis row j's tangent k has component T_jk . r_i on the pair (i, j).
    comp = T @ rows.T  # (76, 75, 76)
    I, J = np.tril_indices(N, -1)
    pair = np.zeros((N, N), int)
    pair[I, J] = pair[J, I] = np.arange(len(I))
    order = np.argsort(H, axis=None, kind="stable")  # softest first = locked last
    Q = np.zeros((len(I), len(I)))
    r, tot, used = 0, 0.0, 0
    for s in range(0, len(order), 64):
        idx = order[s : s + 64]
        A = np.zeros((len(I), len(idx)))
        for c, x in enumerate(idx):
            j, k = divmod(int(x), E)
            v = np.sqrt(2.0) * ev[j] * comp[j, k]
            o = np.arange(N) != j
            A[pair[j, o], c] = v[o]
        n0 = np.linalg.norm(A, axis=0)
        for _ in range(2):
            A -= Q[:, :r] @ (Q[:, :r].T @ A)
        for c in range(A.shape[1]):
            d = np.linalg.norm(A[:, c])
            if d > 1e-7 * max(n0[c], 1e-30) and d > 1e-12 and r < len(I):
                tot += d * d
                q = A[:, c] / d
                Q[:, r] = q
                r += 1
                A[:, c + 1 :] -= np.outer(q, q @ A[:, c + 1 :])
        used = s + len(idx)
        if r >= len(I):
            break
    step = 2 * np.pi / 2**brot
    soft = np.sort(H, axis=None)
    return dict(forecast=1e3 * (step**2 / 12 * tot) ** 0.5, columns=used, rank=r, sum_soft=float(soft[:2850].sum()), log_soft=float(np.log2(soft[:2850] + 1e-12).mean()),
                log_all=float(np.log2(H + 1e-12).mean()), naive=1e3 * (step**2 / 12 * H.sum()) ** 0.5)


if __name__ == "__main__":
    from numpy import load
    z = load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
    base = np.load(guard.WORK / "base.npy")
    w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
    W = np.asarray(z["H2_I"], float) - w.sum(1)
    h = base - f.unpack(W.ravel() @ f.make_y(u, w))
    ev, rows = eig(h)
    out = {}
    for tag, e in (("starter", trees.starter()), ("own (sat, 15,127,28)", z["tree_edges"]), ("default (pow, pooled)", load(guard.WORK / "tree-default.npy")),
                   ("rate cold43", load(guard.WORK / "tree-rate-cold43.npy") if (guard.WORK / "tree-rate-cold43.npy").exists() else None), ("guarded", f.load_table(f.TABLES["guarded"])["edges"]), ("hub43", f.load_table(f.TABLES["cold43"])["edges"])):
        if e is None:
            continue
        t0 = time.time()
        out[tag] = forecast(ev, rows, np.asarray(e))
        print(f"{tag:24s}", {k: round(v, 3) for k, v in out[tag].items()}, f"{time.time() - t0:.0f}s", flush=True)
    (guard.WORK / "onebody_forecast.json").write_text(json.dumps(out, indent=1))
