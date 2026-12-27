# SPDX-License-Identifier: Apache-2.0
"""Direct arbitrary-target checks on actual FeMoCo words."""

import os
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.scoreinfra.circuits import register_layout
from qroam import batch_rows, compile_batch


def check(rows, bits, j, mode, repeats=3):
    circ, stats = compile_batch(rows, bits, j, mode)
    print(stats, flush=True)
    layout = register_layout([circ])
    size = len(rows) * repeats
    sim = km.Simulator(batch_size=size, debug_print=False, seed=994123, counting_operations=True)
    sim.use_same_registers_as(circ)
    address = np.tile(np.arange(len(rows)), repeats)
    abits = ((address[None, :] >> np.arange(len(layout.selection))[:, None]) & 1).astype(bool)
    sim.write_across_shots(layout.selection, abits)
    tgt = km.array([q for word in layout.words for q in word])
    z = np.random.default_rng(311).integers(0, 2, size=(j * bits, size), dtype=np.int8).astype(bool)
    sim.write_across_shots(tgt, z)
    delta = np.tile(
        np.array([[(v >> i) & 1 for i in range(j * bits)] for v in rows], dtype=bool).T, repeats
    )
    scratch = km.array([km.q(i) for i in range(circ.num_qubits) if i not in layout.public_qubits])
    for result in (z ^ delta, z):
        sim.do(circ)
        assert np.array_equal(sim.read_across_shots(tgt), result)
        assert not sim.read_phase_flipped_across_shots().any()
        assert np.array_equal(sim.read_across_shots(layout.selection), abits)
        assert not sim.read_across_shots(scratch).any()
    assert "Z_POW" not in str(circ)
    print("passed arbitrary target forward + reverse", flush=True)
    return stats


if __name__ == "__main__":
    words = np.load(Path(os.environ["SAMPLE"]) / "submission.npz")["angle_words"]
    rows = next(batch_rows(words, 12, 4))
    for mode in ("differential", "clean_2swap", "unary"):
        check(rows, 12, 4, mode)
