# SPDX-License-Identifier: Apache-2.0
"""Tiny simulation harness: write words, run, read words, check clean ancillas and phase."""
from __future__ import annotations

import numpy as np
import kickmix as km


def bits_of(vals, deg):
    vals = np.asarray(vals, dtype=np.int64)
    return ((vals[None, :] >> np.arange(deg)[:, None]) & 1) == 1


def run(circuit, inputs: dict, outputs: list, deg: int, shots: int, seed: int = 1):
    """inputs: list of (reg_array, list_of_ints); outputs: list of reg arrays."""
    sim = km.Simulator(batch_size=shots, seed=seed)
    sim.use_same_registers_as(circuit)
    if isinstance(inputs, dict):
        inputs = list(inputs.items())
    for reg, vals in inputs:
        sim.write_across_shots(reg, bits_of(vals, deg))
    sim.do(circuit)
    outs = []
    for reg in outputs:
        b = sim.read_across_shots(reg).astype(np.int64)
        outs.append(np.sum(b << np.arange(len(reg))[:, None], axis=0))
    return outs, sim


def ancilla_junk(sim, circuit, io_qubits):
    io = set(io_qubits)
    anc = [km.q(k) for k in range(circuit.num_qubits) if km.q(k) not in io]
    if not anc:
        return 0
    return int(sim.read_across_shots(km.array(anc)).any(axis=0).sum())
