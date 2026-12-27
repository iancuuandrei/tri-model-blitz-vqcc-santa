# SPDX-License-Identifier: Apache-2.0
"""Consecutive zero Hankel minors across the entire full-weight CF trajectory."""

import json
import sys
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from stress import simulate, syndromes, load_circuit
from interior_probes import weights


def force(gf, spec, rng, r):
    # With k distinct points, Cauchy-Binet complementary minors take
    # r to k-r-3 under w_i -> 1/(w_i * L'(x_i)^2), w_i=e_i*x_i.
    # This lets us force even the last pair of missing pivots.
    k = spec.max_errors
    dual = r > (k - 3) // 2
    b = k - r - 3 if dual else r
    count = 2 * b + 2
    while True:
        where = list(map(int, rng.choice(spec.m, size=k + b, replace=False)))
        pos = where[:k]
        src = dict(zip(where[k:], map(int, rng.integers(1, spec.q, size=b))))
        base = syndromes(spec, gf, src)
        rest = dict(zip(pos[count:], map(int, rng.integers(1, spec.q, size=k - count))))
        tail = syndromes(spec, gf, rest)
        xs = [gf.pow(gf.primitive_element, j) for j in pos]
        chosen = weights(gf, xs[:count], [v ^ z for v, z in zip(base[:count], tail)])
        if not all(chosen):
            continue
        rest.update(zip(pos[:count], chosen))
        v = syndromes(spec, gf, rest)
        if v[count] == base[count]:
            continue
        if dual:
            for j, x in zip(pos, xs):
                a = x
                for y in xs:
                    if y != x:
                        a = gf.mul(a, x ^ y)
                rest[j] = gf.invert(gf.mul(rest[j], gf.mul(a, a)))
        return rest


def missing(gf, h, t):
    # Direct determinant test via the rank profile of the leading squares.
    a = [h[i : i + t] for i in range(t)]
    idx = []
    for i in range(t):
        k = next((k for k in range(i, t) if a[k][i]), None)
        if k is None:
            raise AssertionError("not full weight")
        if k != i:
            a[i], a[k] = a[k], a[i]
            if k == i + 2:
                idx.append(i)
        inv = gf.invert(a[i][i])
        for k in range(i + 1, t):
            z = gf.mul(a[k][i], inv)
            for x in range(i + 1, t):
                a[k][x] ^= gf.mul(z, a[i][x])
    return idx


def run(c, sha, per=4, reverse=False):
    spec = official.ProblemSpecDQI.benchmark_instance()
    gf = km.GF2Field(spec.degree)
    seed = 78143
    rng = np.random.default_rng(seed)
    n = 33 * per
    masks = rng.integers(0, spec.q, (n, spec.m), dtype=np.int64)
    h, expected = [], []
    for i in range(n):
        r = i // per
        while True:
            err = force(gf, spec, rng, r)
            sy = syndromes(spec, gf, err)
            # A drop by two has a 3x3 anti-triangular pivot block.
            # Its first transposition is (r,r+2).
            if r in missing(gf, sy, spec.max_errors):
                break
        if reverse:
            err = {
                (-j) % spec.m: gf.mul(v, gf.pow(gf.primitive_element, (spec.n + 1) * j % spec.m))
                for j, v in err.items()
            }
            assert sy[::-1] == syndromes(spec, gf, err)
            sy.reverse()
        h.append(sy)
        expected.append(sum((v & int(masks[i, j])).bit_count() for j, v in err.items()) % 2)
    checks = simulate(c, spec, np.array(h, dtype=np.int64), masks, expected, 9872)
    fail = np.logical_or.reduce(list(checks.values()))
    return dict(
        sha256=sha,
        seed=seed,
        shots=n,
        weight=35,
        per_degree=per,
        reverse=reverse,
        failures=int(fail.sum()),
        errors={k: int(v.sum()) for k, v in checks.items()},
        failures_by_degree=list(map(int, fail.reshape(33, per).sum(axis=1))),
    )


if __name__ == "__main__":
    c, sha = load_circuit(sys.argv[1])
    print(json.dumps([run(c, sha), run(c, sha, reverse=True)], indent=2))
