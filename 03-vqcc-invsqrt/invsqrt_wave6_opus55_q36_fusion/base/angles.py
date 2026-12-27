# SPDX-License-Identifier: Apache-2.0
"""Regenerate the uncomplemented reference fit used by tune.py."""

from numeric import load, main, ROOT, np
from hsearch import spec
from rotation_lp import fit, charge
from scale import CODE
import json

BASE = [1 << (i + 28) for i in range(26)] + [(1 << (i + 54)) - (1 << (i + 28)) for i in range(7)]


def correction():
    return spec(8, 13, 4, -5, 0)


def record():
    k, q, P, target, tol = load()
    P[:255] ^= np.array(CODE)[k[:255] - 7]
    u = 2 * P + correction()[(P >> 7) + 2048]
    y, _ = main(q, u)
    assert y.min() >= 1 << 25 and y.max() < 1 << 26
    w = y << k
    v = w | (w >> 26)
    A = np.empty((33, len(P)), np.int8)
    for i in range(33):
        A[i] = (v >> i) & 1
    e = (((w + ((w >> 26) & ~127)).astype(np.uint64) << 28) - target).view(np.int64)
    result, ix = fit(A, e, tol, stop_if_infeasible=True)
    assert result["margin"] > 0
    result.update(
        codes=CODE,
        complement=False,
        charge=charge(33, result["margin"]),
        angles=[a + d for a, d in zip(BASE, result["delta"])],
    )
    (ROOT / "analysis" / "angles_0132n.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    record()
