# SPDX-License-Identifier: Apache-2.0
"""Force gaps in the fixed projective coordinates, then map them back."""

import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from stress import simulate, syndromes
from depth import force, missing


def targeted(c, sha, per=4):
    """Apply the inverse projective transform to hidden two-pivot drops."""
    spec = official.ProblemSpecDQI.benchmark_instance()
    gf = km.GF2Field(spec.degree)
    seed = 123974
    rng = np.random.default_rng(seed)
    n = 33 * per
    masks = rng.integers(0, spec.q, (n, spec.m), dtype=np.int64)
    index = {gf.pow(gf.primitive_element, j): j for j in range(spec.m)}
    h, expected = [], []
    for i in range(n):
        r = i // per
        while True:
            err = force(gf, spec, rng, r)
            if 0 not in err:
                break
        sy = syndromes(spec, gf, err)
        assert r in missing(gf, sy, spec.max_errors)
        phys = {}
        for pos, v in err.items():
            y = gf.pow(gf.primitive_element, pos)
            x = gf.div(y, y ^ 1)
            phys[index[x]] = gf.mul(v, gf.pow(y ^ 1, spec.n))
        mapped = syndromes(spec, gf, phys)
        tmp = mapped.copy()
        for d in (1, 2, 4, 8, 16, 32, 64):
            for j in range(spec.n):
                if (spec.n - 1 - j) & d:
                    tmp[j] ^= tmp[j + d]
        assert tmp == sy
        h.append(mapped)
        expected.append(sum((v & int(masks[i, j])).bit_count() for j, v in phys.items()) % 2)
    checks = simulate(c, spec, np.array(h, dtype=np.int64), masks, expected, 9872)
    fail = np.logical_or.reduce(list(checks.values()))
    return dict(
        sha256=sha,
        seed=seed,
        shots=n,
        weight=35,
        per_degree=per,
        failures=int(fail.sum()),
        errors={k: int(v.sum()) for k, v in checks.items()},
        failures_by_degree=list(map(int, fail.reshape(33, per).sum(axis=1))),
    )
