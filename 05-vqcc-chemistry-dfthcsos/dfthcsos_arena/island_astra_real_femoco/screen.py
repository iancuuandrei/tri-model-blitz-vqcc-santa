# SPDX-License-Identifier: Apache-2.0
"""Candidate screening with the packed official integrals. These are not simulator scores."""

from collections import deque
import json
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from model import load_sample, get_reference, N, decode, approx_error, energy, HERE
from refine import gauged


def trees(u, w, original):
    mass = np.sum(np.square(w), axis=2)
    a = abs(u.reshape(-1, N)) * np.sqrt(mass.reshape(-1, 1))
    cov = a.T @ a
    lengths = np.sqrt(np.diag(cov))
    dist = 1.0 - cov / np.outer(lengths, lengths)
    mst = abs(minimum_spanning_tree(np.maximum(dist, 1e-12)).toarray())
    mst += mst.T
    result = []
    queue = deque([0])
    seen = {0}
    while queue:
        p = queue.popleft()
        for c in np.argsort(dist[p]):
            if c in seen or mst[p, c] == 0:
                continue
            seen.add(c)
            result.append((p, c))
            queue.append(c)
    assert len(result) == N - 1
    order = [0] + [int(c) for _, c in result]
    by_mass = [0] + [int(c) for c in np.argsort(-lengths) if c != 0]
    yield "balanced", original
    yield "correlation_MST", np.array(result)
    yield "balanced_MST_order", np.array(order)[original]
    yield "balanced_mass_order", np.array(by_mass)[original]


def run():
    t, h0, g0 = get_reference()
    u, w, h, tree = load_sample()
    report = []

    def test(name, v, ww, hh, bits):
        err = float(approx_error(t, v, ww))
        gap, lam, _, _ = energy(h0, g0, v, ww, hh)
        row = dict(name=name, rbc=list(ww.shape), bits=bits, error_2=err, E_gap=gap, Lambda=lam)
        report.append(row)
        print(row, flush=True)
        (HERE / "runs/geometry.json").write_text(json.dumps(report, indent=2) + "\n")

    for name, e in trees(u, w, tree):
        v = decode(gauged(u, e, 11), e, 11).reshape(u.shape)
        test(name, v, w, h, 11)
    p = np.load("runs/angle11.npz")
    v = decode(p["words"], tree, 11).reshape(u.shape)
    m = w @ w.swapaxes(1, 2)
    g = (v @ v.swapaxes(1, 2)) ** 2
    bnorm = np.diagonal(m @ g @ m, axis1=-1, axis2=-2)
    norms = np.linalg.norm(w.swapaxes(1, 2) @ g @ w, axis=(1, 2))
    keep = np.argsort(-norms)[:-1]
    test("drop_weakest_group", v[keep], w[keep], h[keep], 11)
    for count in (1, 2, 4):
        # Regress discarded projectors on the remaining within-group dictionary.
        keep = np.argsort(-bnorm, axis=1)[:, :-count]
        selected = np.take_along_axis(v, keep[:, :, None], axis=1)
        gram = np.square(selected @ selected.swapaxes(1, 2))
        rhs = np.square(selected @ v.swapaxes(1, 2)) @ w
        ww = np.linalg.solve(gram + np.eye(gram.shape[-1]) * 1e-9, rhs)
        test("project_and_drop_" + str(count), selected, ww, h - w.sum(1) + ww.sum(1), 11)


if __name__ == "__main__":
    run()
