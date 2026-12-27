# SPDX-License-Identifier: Apache-2.0
"""Four-address packed lookup using the two-bit Boolean expansion of each block."""

import kickmix as km
from quadratic import emit_quadratic, interpolate, load_packed
from qroam import berry, column_basis


def compile_four_lane(rows, bits, j):
    n = (len(rows) - 1).bit_length()
    width = bits * j
    high = n - 2
    if len(rows) % 4:
        rows = rows + [rows[-1]] * (-len(rows) % 4)
    reduced, pivots, ops, _ = column_basis(rows, width)
    rank = len(pivots)
    differences = []
    for i in range(0, len(rows), 4):
        a, b, c, d = reduced[i : i + 4]
        differences.append((a ^ b) | ((a ^ c) << rank) | ((a ^ b ^ c ^ d) << (2 * rank)))

    available = 128 - n - width
    m = min(3 * rank, available - (high - 4))
    if m <= 0 or available - m < 2:
        raise ValueError("insufficient scratch space for the four-lane plan")
    polys = []
    if m < 3 * rank:
        _, polys = interpolate(differences, m, high, 0)
        if len(polys) != 3 * rank - m:
            raise ValueError("degenerate difference column")

    builder = km.CircuitBuilder()
    selection = list(builder.create_quantum_register(n, "selection"))
    targets = [q for i in range(j) for q in builder.create_quantum_register(bits, f"word_{i}")]
    active = [targets[i] for i in pivots]
    lane = list(builder.alloc_qubits(m))
    packed = [a | ((b & ((1 << m) - 1)) << width) for a, b in zip(rows[::4], differences)]
    stats = load_packed(builder, selection[2:], targets + lane, packed)

    for i, k in ops:
        builder.cx(targets[i], targets[k])
    conjunction = builder.alloc_qubits(1)
    builder.init_and(selection[0], selection[1], conjunction[0])
    controls = selection[:2] + [conjunction[0]]
    measured = list(builder.alloc_bits(3 * rank))
    for k, q in enumerate(lane):
        builder.ccx(controls[k // rank], q, active[k % rank])
    if polys:
        temporary = builder.alloc_qubits(1)
        for k, poly in enumerate(polys, m):
            emit_quadratic(builder, selection[2:] + lane, poly, temporary[0])
            builder.ccx(controls[k // rank], temporary[0], active[k % rank])
            builder.hmr(temporary[0], measured[k])
        builder.free(temporary)
    builder.del_and(selection[0], selection[1], conjunction[0])
    builder.free(conjunction)
    for i, k in ops:
        builder.cx(targets[i], targets[k])
    builder.hmr(lane, measured[:m])
    builder.free(lane)
    h = berry(builder, selection[2:], differences, measured, available)
    circuit = builder.finish_circuit()
    assert circuit.num_qubits <= 128
    stats.update(
        mode="four_lane",
        width=width,
        rank=rank,
        loaded=m,
        berry_bits=h,
        products=[len(p[2]) for p in polys],
        qubits=circuit.num_qubits,
        toffoli=circuit.operation_statistics().num_toffoli_like,
        ops=len(circuit),
    )
    return circuit, stats
