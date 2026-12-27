# SPDX-License-Identifier: Apache-2.0
"""Check all legal inputs under both clean builds and compare with the integer model."""

from certificate import B, N, ROOT, sha
from numeric import load, main
from scale import CODE, correction
import numpy as np
import json


def compare():
    par = json.loads((ROOT / "analysis/oriented135.json").read_text())
    k, q, p, target, tol = load()
    p = p ^ np.array(CODE, dtype=np.int64)[np.maximum(0, k - 7)]
    u = 2 * p + correction()[(p >> 7) + 2048]
    y, _ = main(q, u)
    assert np.min(y) >= 1 << 25 and np.max(y) < 1 << 26
    w = y << k
    features = w | (w >> 26)
    ideal_phase = (w + ((w >> 26) & ~127)).astype(np.uint64) << 28
    err = (ideal_phase - target).view(np.int64)
    err += par["bias"]
    for j, d in enumerate(par["delta"]):
        err += d * ((features >> j) & 1)
    slack = tol - np.abs(err)
    assert np.min(slack) == par["margin"] and int(slack.argmin()) + 1 == par["worst_x"]
    reports = []
    for folder in ("output", "q35b"):
        file = ROOT / folder / "invsqrt.kmx"
        ops, h, x, nq = B.load(file)
        sim = B.BitSim(ops, num_qubits=nq, x_qubits=x, outcome="zero")
        picks = {}
        for i, op in enumerate(ops):
            if op.code != B.C_ZPOW or op.angle % (1 << 61) == 0:
                continue
            u0 = op.angle if op.angle < 1 << 63 else op.angle - (1 << 64)
            j = par["angles"].index(abs(u0))
            assert (u0 < 0) == par["mask"][j]
            picks[i] = j
        assert sorted(picks.values()) == list(range(33))

        def capture(i, s):
            j = picks[i]
            assert ops[i].cond < 0 and s.act is None
            expected = ((features >> j) & 1) ^ int(par["mask"][j])
            observed = B.unpack_bits(s.q[ops[i].q[0]], s.n)
            assert np.array_equal(expected, observed), (
                folder,
                j,
                np.flatnonzero(expected != observed)[:3],
            )

        sim.run(snaps=list(picks), on_snap=capture)
        assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
        actual = (sim.phase_units() - target).view(np.int64)
        assert np.array_equal(actual, err)
        branch = json.loads((file.parent / "measurement_proof.json").read_text())
        assert branch["kmx_sha256"] == sha(file) and branch["domain"] == N
        reports.append(
            dict(
                qubits=nq,
                observables=len(picks),
                rows=N,
                mask_mismatches=0,
                phase_mismatches=0,
                measured_variables=branch["measurements"],
                kmx=sha(file),
            )
        )
    result = dict(
        widths=reports,
        worst_x=int(slack.argmin()) + 1,
        margin=int(slack.min()),
        model="folded P and tapered final quotient",
    )
    print(result, flush=True)
    (ROOT / "analysis/widths.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    compare()
