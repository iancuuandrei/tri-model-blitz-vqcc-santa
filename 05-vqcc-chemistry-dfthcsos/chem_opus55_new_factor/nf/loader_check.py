# SPDX-License-Identifier: Apache-2.0
"""Independent full-XOR check of ANGLE_k circuits with kickmix (arbitrary target words)."""
from __future__ import annotations

import numpy as np
import kickmix as km


def check_full_xor(circuit, delta, brot, shots=8, seed=1, zero_too=True):
    """Every address, `shots` random target words (+ the zero word): out == z ^ delta,
    selection kept, workspace clean, no phase. Returns static Toffoli count."""
    A, J = delta.shape
    regs = circuit.register_data
    sel = regs["selection"]
    words = [regs[f"word_{j}"] for j in range(J)]
    rng = np.random.default_rng(seed)
    reps = shots + (1 if zero_too else 0)
    sim = km.Simulator(batch_size=A * reps, debug_print=False, seed=seed, counting_operations=True)
    sim.use_same_registers_as(circuit)
    addr = np.tile(np.arange(A), reps)
    abits = ((addr[None, :] >> np.arange(len(sel))[:, None]) & 1).astype(bool)
    sim.write_across_shots(sel, abits)
    z = rng.integers(0, 1 << brot, size=(A * reps, J))
    if zero_too:
        z[:A] = 0
    pv = np.int64(1) << np.arange(brot)
    for j in range(J):
        zb = ((z[:, j][None, :] >> np.arange(brot)[:, None]) & 1).astype(bool)
        sim.write_across_shots(words[j], zb)
    sim.do(circuit)
    if np.any(sim.read_phase_flipped_across_shots()):
        raise AssertionError("phase flipped")
    if not np.array_equal(sim.read_across_shots(sel), abits):
        raise AssertionError("selection changed")
    public = {q.id for r in (sel, *words) for q in r}
    work = [km.q(i) for i in range(circuit.num_qubits) if i not in public]
    if work and np.any(sim.read_across_shots(km.array(work))):
        raise AssertionError("workspace dirty")
    out = np.stack([pv @ sim.read_across_shots(words[j]).astype(np.int64) for j in range(J)], axis=1)
    exp = z ^ np.tile(delta, (reps, 1))
    bad = np.flatnonzero((out != exp).any(axis=1))
    if len(bad):
        raise AssertionError(f"wrong output on {len(bad)} shots, e.g. address {addr[bad[0]]}")
    st = circuit.operation_statistics()
    return int(st.num_toffoli_like), int(circuit.num_qubits)
