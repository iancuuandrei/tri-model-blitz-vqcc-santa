# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Separate forced interior pivot tests, outside the benchmark distribution."""

import argparse
import json

import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as official
from stress import load_circuit, simulate, syndromes


def weights(gf, xs, target):
    """Solve the small Vandermonde system for the first four residues e_j*x_j."""
    rows = [[gf.pow(x, i) for x in xs] + [v] for i, v in enumerate(target)]
    for i, row in enumerate(rows):
        if not row[i]:
            r = next(k for k in range(i + 1, len(xs)) if rows[k][i])
            rows[i], rows[r] = rows[r], rows[i]
            row = rows[i]
        scale = gf.invert(row[i])
        row[:] = [gf.mul(x, scale) for x in row]
        for j, other in enumerate(rows):
            if i != j:
                c = other[i]
                other[:] = [x ^ gf.mul(c, y) for x, y in zip(other, row)]
    return [gf.div(row[-1], x) for row, x in zip(rows, xs)]


def probe(c, digest):
    spec = official.ProblemSpecDQI.benchmark_instance()
    gf = km.GF2Field(spec.degree)
    seed = 261225
    rng = np.random.default_rng(seed)
    n = 256
    masks = rng.integers(0, 4096, (n, spec.m), dtype=np.int64)
    h, expected = [], []
    for shot in range(n):
        weight = 4 + shot // 8
        while True:
            pos = [int(x) for x in rng.choice(spec.m, size=weight + 1, replace=False)]
            beta = gf.pow(gf.primitive_element, pos.pop())
            constant = int(rng.integers(1, 4096))
            target = [gf.mul(constant, gf.pow(beta, i)) for i in range(5)]
            xs = [gf.pow(gf.primitive_element, j) for j in pos[:4]]
            errors = dict(zip(pos[4:], map(int, rng.integers(1, 4096, size=weight - 4))))
            tail = syndromes(spec, gf, errors)
            chosen = weights(gf, xs, [a ^ b for a, b in zip(target[:4], tail)])
            if not all(chosen):
                continue
            errors.update(zip(pos[:4], chosen))
            sy = syndromes(spec, gf, errors)
            assert sy[:4] == target[:4]
            if sy[4] != target[4]:
                break
        h.append(sy)
        expected.append(sum((v & int(masks[shot, j])).bit_count() for j, v in errors.items()) % 2)
    checks = simulate(c, spec, np.asarray(h, dtype=np.int64), masks, expected, 8752)
    failure = np.logical_or.reduce(list(checks.values()))
    return dict(
        sha256=digest,
        seed=seed,
        shots=n,
        shots_per_weight=8,
        weight_min=4,
        weight_max=35,
        failures=int(failure.sum()),
        errors={key: int(value.sum()) for key, value in checks.items()},
        failures_by_weight={
            str(i + 4): int(row.sum()) for i, row in enumerate(failure.reshape(32, 8))
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", nargs="?", default="dqi_gen4_grand_hybrid.kmb")
    print(json.dumps(probe(*load_circuit(ap.parse_args().file)), indent=2))
