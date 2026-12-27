# SPDX-License-Identifier: Apache-2.0
"""Recover extra address derivatives by low-rank quadratic interpolation over GF(2)."""

import numpy as np
import kickmix as km
from qroam import indices, column_basis, berry, build_tree, pmh_section, assignments


def interpolate(rows, m, n, extra):
    # rows: each high-address row carries all independent odd/even differences.
    # m low columns are physically loaded. n is the high-address width.
    count = len(rows)

    def packed(xs):
        return int.from_bytes(
            np.packbits(np.fromiter(xs, dtype=np.uint8, count=count), bitorder="little").tobytes(),
            "little",
        )

    addr = [packed((i >> k) & 1 for i in range(count)) for k in range(n)]
    diffs = [packed((r >> k) & 1 for r in rows) for k in range(max(rows).bit_length())]
    f = addr + diffs[:m]
    assert len(f) == m + n
    # Extra lift coordinates are exact ANDs of disjoint derivative features.
    enrich = []
    for q in range(extra):
        i = n + 2 * q
        enrich.append((i, i + 1))
        f.append(f[i] & f[i + 1])
    d = len(f)
    pivots = [None] * count
    terms = []

    def add(col, poly):
        key = 1 << len(terms)
        terms.append(poly)
        while col:
            lead = col.bit_length() - 1
            prev = pivots[lead]
            if prev is None:
                pivots[lead] = col, key
                return
            col ^= prev[0]
            key ^= prev[1]

    add((1 << count) - 1, (-1, -1))
    for i in range(d):
        add(f[i], (i, i))
    for i in range(d):
        for j in range(i + 1, d):
            add(f[i] & f[j], (i, j))
        if all(p is not None for p in pivots):
            break
    outputs = []
    for col in diffs[m:]:
        sol = 0
        while col:
            prev = pivots[col.bit_length() - 1]
            if prev is None:
                raise ValueError("insufficient interpolation span")
            col ^= prev[0]
            sol ^= prev[1]
        linear = 0
        mat = [0] * d
        for term in indices(sol):
            i, j = terms[term]
            if i < 0:
                continue
            if i == j:
                linear ^= 1 << i
            else:
                mat[i] ^= 1 << j
                mat[j] ^= 1 << i
        # Symplectic Gaussian elimination. One AND deletes two pivots.
        # Since x_i^2 = x_i in the Boolean ring, diagonal terms correct the linear part.
        products = []
        for i in range(d):
            if not mat[i]:
                continue
            j = (mat[i] & -mat[i]).bit_length() - 1
            a, b = mat[i], mat[j]
            products.append((a, b, i, j))
            linear ^= a & b
            for k in indices(a):
                mat[k] ^= b
            for k in indices(b):
                mat[k] ^= a
        assert not any(mat)
        outputs.append((sol & 1, linear, products))
    return enrich, outputs


def emit_quadratic(builder, regs, poly, dst):
    const, linear, products = poly
    if const:
        builder.x(dst)
    for k in indices(linear):
        builder.cx(regs[k], dst)
    for a, b, i, j in products:
        # Row i contains j but not i, and conversely. Parity pivots commute.
        li = list(indices(a ^ (1 << j)))
        lj = list(indices(b ^ (1 << i)))
        for k in li:
            builder.cx(regs[k], regs[j])
        for k in lj:
            builder.cx(regs[k], regs[i])
        builder.ccx(regs[i], regs[j], dst)
        for k in lj:
            builder.cx(regs[k], regs[i])
        for k in li:
            builder.cx(regs[k], regs[j])


def load_packed(builder, sel, tgt, table):
    """Streaming QROM. Recompute the first two prefix ANDs around each subtree,
    and hit output pivots directly at the final split. n-4 ancillary wires.
    """
    n = len(sel)
    tmp = list(builder.alloc_qubits(n - 4))
    stats = {"pmh_pairs": 0, "pruned": 0}

    def fan(ctrl, mask):
        if mask:
            builder.cx(ctrl, km.array([tgt[i] for i in indices(mask)]))

    def emit(node, ctrl, depth, parent, masked=0, section=False):
        k, left, r, y, no = node
        now = (parent | y) & ~no
        ops = []
        if not section and k == 2:
            ops = pmh_section(assignments(node, parent), len(tgt))
            stats["pmh_pairs"] += len(ops)
            for i, j in ops:
                builder.cx(tgt[i], tgt[j])
                masked |= 1 << j
            section = True
        if k == 0:
            # One multi-target CCX via conjugation. No leaf ancilla needed.
            base = left[3]
            fan(ctrl, (base ^ parent) & ~masked)
            toggles = list(indices((r[3] ^ base) & ~masked))
            if toggles:
                pivot = tgt[toggles[0]]
                others = km.array([tgt[t] for t in toggles[1:]])
                if len(toggles) > 1:
                    builder.cx(pivot, others)
                builder.ccx(ctrl, sel[0], pivot)
                if len(toggles) > 1:
                    builder.cx(pivot, others)
        else:
            fan(ctrl, (now ^ parent) & ~masked)
            if k > 0:
                x = sel[k]
                z = tmp[depth]
                builder.x(x)
                builder.init_and(ctrl, x, z)
                builder.x(x)
                emit(left, z, depth + 1, now, masked, section)
                builder.cx(ctrl, z)
                emit(r, z, depth + 1, now, masked, section)
                builder.del_and(ctrl, x, z)
        for i, j in reversed(ops):
            builder.cx(tgt[i], tgt[j])

    # Three prefix flags: (a b), (a b c), (a b c d). During lower work only
    # the last remains. Freed prefix wires are reused by the subtree.
    k = n - 4
    a, b, c, d = sel[-1], sel[-2], sel[-3], sel[-4]
    x, y, z = tmp[1], tmp[2], tmp[0]

    def make():
        builder.init_and(a, b, x)
        builder.init_and(x, c, y)

    def clear():
        builder.del_and(x, c, y)
        builder.del_and(a, b, x)

    def mids(prefix):
        # x = a AND b; c is inverted for the first child.
        builder.x(c)
        builder.init_and(x, c, y)
        for h in range(2):
            if h:
                builder.x(c)
                builder.cx(x, y)
            builder.x(d)
            builder.init_and(y, d, z)
            for g in range(2):
                if g:
                    builder.x(d)
                    builder.cx(y, z)
                start = (prefix + 2 * h + g) << k
                if start < len(table):
                    clear()
                    data = table[start : start + (1 << k)]
                    tree = build_tree(data, k)
                    stats["pruned"] += len(data) - (len(assignments(tree)) + 1) // 2
                    emit(tree, z, 1, 0)
                    make()
            builder.del_and(y, d, z)
        builder.del_and(x, c, y)

    builder.x(a)
    for top in range(2):
        if top:
            builder.x(a)
        builder.x(b)
        builder.init_and(a, b, x)
        mids(top * 8)
        builder.x(b)
        builder.cx(a, x)
        mids(top * 8 + 4)
        builder.del_and(a, b, x)
    builder.free(tmp)
    return stats


def compile_quadratic(rows, bits, j):
    width = bits * j
    n = (len(rows) - 1).bit_length()
    if len(rows) % 2:
        rows = rows + [rows[-1]]
    delta = [a ^ b for a, b in zip(rows[::2], rows[1::2])]
    reduced, pivots, ops, offset = column_basis(delta, width)
    available = 128 - n - width
    m = available - (n - 1 - 4)
    rank = len(pivots)
    assert 0 < rank - m <= 12
    enrich, polys = interpolate(reduced, m, n - 1, available - m - 1)
    assert len(polys) == rank - m
    builder = km.CircuitBuilder()
    sel = list(builder.create_quantum_register(n, "selection"))
    target = [q for i in range(j) for q in builder.create_quantum_register(bits, f"word_{i}")]
    active = [target[i] for i in pivots]
    lane = list(builder.alloc_qubits(m))
    packed = [a | ((d & ((1 << m) - 1)) << width) for a, d in zip(rows[::2], reduced)]
    stats = load_packed(builder, sel[1:], target + lane, packed)
    for i, k in ops:
        builder.cx(target[i], target[k])
    for a, b in zip(lane, active):
        builder.ccx(sel[0], a, b)
    extra = list(builder.alloc_qubits(len(enrich)))
    regs = sel[1:] + lane + extra
    for dst, (i, k) in zip(extra, enrich):
        builder.init_and(regs[i], regs[k], dst)
    measured = list(builder.alloc_bits(rank))
    temp = builder.alloc_qubits(1)
    for idx, poly in enumerate(polys, m):
        emit_quadratic(builder, regs, poly, temp[0])
        builder.ccx(sel[0], temp[0], active[idx])
        builder.hmr(temp[0], measured[idx])
    builder.free(temp)
    for dst, (i, k) in zip(extra, enrich):
        builder.del_and(regs[i], regs[k], dst)
    builder.free(extra)
    for i, k in ops:
        builder.cx(target[i], target[k])
    for i in indices(offset):
        builder.cx(sel[0], target[i])
    builder.hmr(lane, measured[:m])
    builder.free(lane)
    h = berry(builder, sel[1:], reduced, measured, available)
    circ = builder.finish_circuit()
    assert circ.num_qubits <= 128
    stats.update(
        mode="quadratic",
        width=width,
        rank=rank,
        loaded=m,
        berry_bits=h,
        products=[len(p[2]) for p in polys],
        qubits=circ.num_qubits,
        toffoli=circ.operation_statistics().num_toffoli_like,
        ops=len(circ),
    )
    return circ, stats
