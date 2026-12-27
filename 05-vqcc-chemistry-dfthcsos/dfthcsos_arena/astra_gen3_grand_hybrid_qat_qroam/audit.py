# SPDX-License-Identifier: Apache-2.0
"""All-address audit with independent word variables and independent HMR phases."""

import numpy as np


def mask(v):
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


def inspect(c, expected, bits):
    regs = c.register_data
    select = [q.id for q in regs["selection"]]
    n = 1 << len(select)
    assert len(expected) == n
    dst = [q.id for j in range(expected.shape[1]) for q in regs["word_" + str(j)]]
    assert len(dst) == expected.shape[1] * bits
    vals = [0] * c.num_qubits
    for bit, q in enumerate(select):
        vals[q] = mask((np.arange(n) >> bit) & 1)
    # Model each arbitrary public word bit as a separate formal affine variable.
    for bit, q in enumerate(dst):
        vals[q] = 1 << (n + bit)
    reference = vals.copy()
    for bit, q in enumerate(dst):
        reference[q] ^= mask((expected[:, bit // bits] >> (bit % bits)) & 1)
    all_states = (1 << n) - 1
    phase = {}
    toff = 0
    for line in str(c).splitlines():
        toks = line.split()
        if not toks:
            continue
        op = toks[0]
        if op in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        if op == "HMR":
            q = int(toks[1][1:])
            assert toks[2] not in phase and vals[q] <= all_states
            phase[toks[2]] = vals[q]
            vals[q] = 0
        elif op in ("Z", "CZ", "NEG"):
            assert toks[-2] == "if"
            v = all_states
            for arg in toks[1:-2]:
                value = vals[int(arg[1:])]
                assert value <= all_states
                v &= value
            phase[toks[-1]] ^= v
        elif op in ("X", "CX", "CCX"):
            assert "if" not in toks
            d = int(toks[-1][1:])
            if op == "X":
                vals[d] ^= all_states
            elif op == "CX":
                vals[d] ^= vals[int(toks[1][1:])]
            else:
                a, b = (vals[int(t[1:])] for t in toks[1:3])
                assert (a | b) <= all_states
                vals[d] ^= a & b
                toff += 1
        else:
            raise AssertionError(op)
    assert vals == reference, [q for q, (v, z) in enumerate(zip(vals, reference)) if v != z]
    assert not any(phase.values())
    assert toff == c.operation_statistics().num_toffoli_like
    return dict(
        toffoli=toff, measurements=len(phase), qubits=c.num_qubits, ops=len(c), Z_POW=0, addresses=n
    )
