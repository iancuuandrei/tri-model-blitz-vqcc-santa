# SPDX-License-Identifier: Apache-2.0
"""Independent scaled gate tests and full-width smoke check."""

import io
import json
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
from projective import RandomizedDecoder as Decoder
from stress import simulate, syndromes, load_circuit


def execute(m, t, n, seed, c=None, engine=None):
    if c is None:
        out = io.StringIO()
        d = (engine or Decoder)(m, t, out.write)
        d.run()
        c = km.Circuit(out.getvalue())
        out.close()
        assert c.operation_statistics().num_toffoli_like == sum(d.cost.values())
    spec = official.ProblemSpecDQI.benchmark_instance(m=(1 << m) - 1, degree=m, n=2 * t)
    gf = km.GF2Field(m)
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 1 << m, (n, spec.m), dtype=np.int64)
    h, expected = [], []
    for i in range(n):
        k = i % (t + 1)
        err = dict(
            zip(
                map(int, rng.choice(spec.m, size=k, replace=False)),
                map(int, rng.integers(1, 1 << m, size=k)),
            )
        )
        h.append(syndromes(spec, gf, err))
        expected.append(sum((v & int(masks[i, j])).bit_count() for j, v in err.items()) % 2)
    checks = simulate(c, spec, np.array(h, dtype=np.int64), masks, expected, 4321)
    bad = np.flatnonzero(np.logical_or.reduce(list(checks.values())))
    return dict(
        code=[spec.m, spec.m - 2 * t, 2 * t + 1],
        seed=seed,
        shots=n,
        Q=c.num_qubits,
        T=c.operation_statistics().num_toffoli_like,
        errors={k: int(x.sum()) for k, x in checks.items()},
        failures=len(bad),
        first_failing_syndromes=[h[i] for i in bad[:4]],
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        c, sha = load_circuit(sys.argv[1])
        result = [dict(sha256=sha, **execute(12, 35, 64, 51521, c))]
    else:
        result = [execute(m, t, 4096, 51521) for m, t in [(4, 3), (6, 5)]]
    print(json.dumps(result, indent=2))
    if any(row["failures"] for row in result):
        raise SystemExit(1)
