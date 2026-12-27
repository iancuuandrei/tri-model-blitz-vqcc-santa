# SPDX-License-Identifier: Apache-2.0
"""Clifford + Toffoli XOR loaders, including arbitrary incoming targets.
All callback invocations use a true quantum control except the unconditional root.
"""

import math
import numpy as np
import kickmix as km


def indices(word):
    while word:
        bit = word & -word
        yield bit.bit_length() - 1
        word -= bit


def batch_rows(words, bits, j):
    rows = np.asarray(words)
    assert rows.ndim == 2 and rows.min() >= 0 and rows.max() < (1 << bits)
    prev = [0] * len(rows)
    for k in range(0, rows.shape[1], j):
        now = [sum(int(x) << (bits * i) for i, x in enumerate(row)) for row in rows[:, k : k + j]]
        yield [a ^ b for a, b in zip(now, prev)]
        prev = now


def column_basis(rows, width):
    """GF(2) elimination. Return basis rows, output pivots, reconstruction CNOTs and affine constant."""
    offset = rows[0]
    centered = [x ^ offset for x in rows]
    basis = []
    elim = {}
    ops = []
    for i in range(width):
        vec = int.from_bytes(
            np.packbits(
                np.fromiter(((x >> i) & 1 for x in centered), dtype=np.uint8, count=len(rows)),
                bitorder="little",
            ).tobytes(),
            "little",
        )
        rep = 0
        while vec:
            lead = vec.bit_length() - 1
            if lead not in elim:
                break
            v, mask = elim[lead]
            vec ^= v
            rep ^= mask
        if vec:
            elim[lead] = (vec, rep ^ (1 << i))
            basis.append(i)
        else:
            ops.extend((k, i) for k in indices(rep))
    values = [sum(((row >> i) & 1) << k for k, i in enumerate(basis)) for row in centered]
    return values, basis, ops, offset


def build_tree(rows, n):
    """Reduced ordered decision tree, with a bitwise minimum-transition assignment.
    Missing high addresses are don't cares. Each subtree is (level,left,right,
    forced1,forced0). Coalesce identical decisions and skip constant subtrees.
    """

    def rec(k, start):
        if k < 0:
            x = rows[start]
            return (-1, None, None, x, ~x)
        left = rec(k - 1, start)
        mid = start + (1 << k)
        if mid >= len(rows):
            return left
        right = rec(k - 1, mid)
        if left == right:
            return left
        l1, l0 = left[3:]
        r1, r0 = right[3:]
        return (k, left, right, (l1 & ~r0) | (r1 & ~l0), (l0 & ~r1) | (r0 & ~l1))

    return rec(n - 1, 0)


def assignments(tree, parent=0):
    k, left, r, y, n = tree
    x = (parent | y) & ~n
    if k < 0:
        return [x ^ parent]
    return [x ^ parent] + assignments(left, x) + assignments(r, x)


def pmh_section(masks, width):
    """Group columns with identical local control patterns, as in PMH section elimination.
    Conjugating both sides costs two CXs, so require a saving of at least one.
    """
    groups = {}
    ops = []
    for col in range(width):
        pattern = sum(((x >> col) & 1) << i for i, x in enumerate(masks))
        count = pattern.bit_count()
        if count <= 2:
            continue
        if pattern in groups:
            ops.append((groups[pattern], col))
        else:
            groups[pattern] = col
    return ops


def branch(builder, reg, scratch, level, ctrl, depth, visit_left, visit_right):
    x = reg[level]
    if ctrl is None:
        builder.x(x)
        visit_left(x, depth)
        builder.x(x)
        visit_right(x, depth)
    else:
        tmp = scratch[depth]
        builder.x(x)
        builder.init_and(ctrl, x, tmp)
        builder.x(x)
        visit_left(tmp, depth + 1)
        builder.cx(ctrl, tmp)
        visit_right(tmp, depth + 1)
        builder.del_and(ctrl, x, tmp)


def lookup(builder, sel, targets, rows, stats):
    n = len(sel)
    tree = build_tree(rows, n)
    scratch = list(builder.alloc_qubits(max(0, n - 1)))
    stats["pruned"] += len(rows) - (len(assignments(tree)) + 1) // 2

    def emit(node, ctrl, depth, parent, masked=0, section=False):
        k, left, r, y, no = node
        now = (parent | y) & ~no
        ops = []
        if not section and k <= 2 and k >= 1:
            ops = pmh_section(assignments(node, parent), len(targets))
            section = True
            stats["pmh_pairs"] += len(ops)
            for i, j in ops:
                builder.cx(targets[i], targets[j])
                masked |= 1 << j
        changes = (now ^ parent) & ~masked
        if changes:
            out = km.array([targets[i] for i in indices(changes)])
            if ctrl is None:
                builder.x(out)
            else:
                builder.cx(ctrl, out)
        if k >= 0:
            branch(
                builder,
                sel,
                scratch,
                k,
                ctrl,
                depth,
                lambda c, d: emit(left, c, d, now, masked, section),
                lambda c, d: emit(r, c, d, now, masked, section),
            )
        for i, j in reversed(ops):
            builder.cx(targets[i], targets[j])

    emit(tree, None, 0, 0)
    if scratch:
        builder.free(scratch)


def parity_bits(builder, rows, meas):
    # A small classical XOR circuit. Enumerate only subsets used by some row.
    # A block of 5 measurements has at most 31 distinct nonzero parities.
    phase = list(builder.alloc_bits(len(rows)))
    builder.bit_store(phase, False)
    for i in range(0, len(meas), 5):
        sets = {}
        for j, row in enumerate(rows):
            pattern = (row >> i) & 31
            if pattern:
                sets.setdefault(pattern, []).append(phase[j])
        for pat, outputs in sets.items():
            src = [meas[i + p] for p in indices(pat)]
            if len(src) == 1 or len(outputs) <= 2:
                for q in src:
                    builder.push_condition(q)
                    builder.x(km.array(outputs))
                    builder.pop_condition()
            else:
                bit = builder.alloc_bits(1)
                builder.bit_store(bit, False)
                for q in src:
                    builder.push_condition(q)
                    builder.x(bit)
                    builder.pop_condition()
                builder.push_condition(bit[0])
                builder.x(km.array(outputs))
                builder.pop_condition()
                builder.free(bit)
    return phase


def berry(builder, sel, rows, meas, available):
    """Measurement phase unlookup on the actual source address.
    Form all multilinear low-address monomials, then use an upper-address
    unary iteration with conditional CZ for each nonconstant coefficient.
    """
    n = len(sel)
    h = min(
        (k for k in range(1, n) if (1 << k) - 1 - k + (n - k - 1) <= available),
        key=lambda k: (1 << k) - 1 - k + max(0, math.ceil(len(rows) / (1 << k)) - 2),
    )
    length = 1 << h
    groups = math.ceil(len(rows) / length)
    t = list(rows) + [0] * (groups * length - len(rows))
    # GF(2) subset Moebius transform before taking the dot product with outcomes.
    for i in range(h):
        bit = 1 << i
        for j in range(len(t)):
            if j & bit:
                t[j] ^= t[j ^ bit]
    phase = parity_bits(builder, t, meas)
    builder.free(meas)
    low = {1 << i: sel[i] for i in range(h)}
    work = list(builder.alloc_qubits(length - 1 - h))
    gates = []
    for mask in range(1, length):
        if mask in low:
            continue
        one = mask & -mask
        args = (low[one], low[mask ^ one], work[len(gates)])
        gates.append(args)
        builder.init_and(*args)
        low[mask] = args[-1]
    high = sel[h:]
    tmp = list(builder.alloc_qubits(len(high) - 1))

    def visit(k, a, ctrl, depth):
        if k < 0:
            base = a * length
            for mask in range(length):
                if not t[base + mask]:
                    continue
                q = phase[base + mask]
                if not mask:
                    builder.cz(ctrl, q)
                else:
                    builder.ccz(ctrl, low[mask], q)
            return
        other = a + (1 << k)
        if other >= groups:
            visit(k - 1, a, ctrl, depth)
        else:
            branch(
                builder,
                high,
                tmp,
                k,
                ctrl,
                depth,
                lambda c, d: visit(k - 1, a, c, d),
                lambda c, d: visit(k - 1, other, c, d),
            )

    visit(len(high) - 1, 0, None, 0)
    for args in reversed(gates):
        builder.del_and(*args)
    if tmp:
        builder.free(tmp)
    if work:
        builder.free(work)
    builder.free(phase)
    return h


def compile_batch(rows, bits, j, mode="auto"):
    """Build the same XOR truth table with the selected compiler backend."""
    if mode == "four_lane":
        from four_lane import compile_four_lane

        return compile_four_lane(rows, bits, j)
    if mode == "quadratic":
        from quadratic import compile_quadratic

        return compile_quadratic(rows, bits, j)
    width = bits * j
    n = (len(rows) - 1).bit_length()
    if n + width > 128:
        raise ValueError("public register overflow")
    builder = km.CircuitBuilder()
    sel = list(builder.create_quantum_register(n, "selection"))
    target = [q for i in range(j) for q in builder.create_quantum_register(bits, f"word_{i}")]
    available = 128 - n - width
    if len(rows) % 2:
        rows = rows + [rows[-1]]
    delta = [a ^ b for a, b in zip(rows[::2], rows[1::2])]
    basis_inputs = rows if mode == "clean_2swap" else delta
    reduced, pivots, ops, offset = column_basis(basis_inputs, width)
    rank = len(pivots)
    if mode == "auto":
        mode = "differential" if rank + n - 2 <= available else "unary"
    stats = dict(mode=mode, width=width, rank=rank, pmh_pairs=0, pruned=0, berry_bits=0)

    def conjugate():
        for i, j in ops:
            builder.cx(target[i], target[j])

    if mode == "unary":
        if n - 1 > available:
            raise ValueError("unary tree overflow")
        lookup(builder, sel, target, rows, stats)
    else:
        if mode not in ("clean_2swap", "differential") or rank + n - 2 > available:
            raise ValueError("invalid plan or SelectSwap scratch overflow")
        lane = list(builder.alloc_qubits(rank))
        active = [target[i] for i in pivots]
        if mode == "differential":
            # F(2h+l) = F(2h) xor l * D(h). Only D has to be measured.
            packed = [a | (d << width) for a, d in zip(rows[::2], reduced)]
            lookup(builder, sel[1:], target + lane, packed, stats)
            conjugate()
            for a, b in zip(lane, active):
                builder.ccx(sel[0], a, b)
            conjugate()
            for i in indices(offset):
                builder.cx(sel[0], target[i])
            phase_rows = reduced
            phase_sel = sel[1:]
        else:
            conjugate()
            for a, b in zip(active, lane):
                builder.cswap(sel[0], a, b)
            packed = [a | (b << rank) for a, b in zip(reduced[::2], reduced[1::2])]
            lookup(builder, sel[1:], active + lane, packed, stats)
            for a, b in zip(active, lane):
                builder.cswap(sel[0], a, b)
            conjugate()
            for i in indices(offset):
                builder.x(target[i])
            phase_rows = [reduced[i ^ 1] for i in range(len(rows))]
            phase_sel = sel
        if rank:
            measured = list(builder.alloc_bits(rank))
            builder.hmr(lane, measured)
            builder.free(lane)
            stats["berry_bits"] = berry(builder, phase_sel, phase_rows, measured, available)
    circ = builder.finish_circuit()
    assert circ.num_qubits <= 128
    stats.update(
        qubits=circ.num_qubits, toffoli=circ.operation_statistics().num_toffoli_like, ops=len(circ)
    )
    return circ, stats
