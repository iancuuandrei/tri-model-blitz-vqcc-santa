# SPDX-License-Identifier: Apache-2.0
"""Clean SelectCopy competitor with GF(2) coding and bilinear measurement-phase repair."""

import numpy as np

from paired import Program


def gf2(a):
    """Return left, right with a = left @ right modulo 2, using independent columns."""
    pivots = []
    b = a.copy()
    rows = []
    for k in range(a.shape[1]):
        ix = np.flatnonzero(b[:, k])
        if not len(ix):
            continue
        row = b[ix[0]].copy()
        pivots.append(b[:, k].copy())
        rows.append(row)
        b[ix] ^= row
    left = np.array(pivots, dtype=np.uint8).reshape(-1, len(a)).T
    right = np.array(rows, dtype=np.uint8).reshape(-1, a.shape[1])
    return left, right


def mobius(a):
    x = a.copy()
    block = 1
    while block < len(a):
        s = x.reshape(-1, 2 * block, *x.shape[1:])
        s[:, block:] ^= s[:, :block]
        block *= 2
    return x


def complete(values, live):
    """Interpolate the low half and its Boolean derivative on the required rows."""
    if live.all():
        return values, live
    if not live.any():
        return np.zeros_like(values), live
    a, b = np.split(values, 2)
    s, t = np.split(live, 2)
    d, db = complete(a ^ b, s & t)
    u, ub = complete(np.where(s[:, None], a, b ^ d), s | t)
    return np.vstack((u, u ^ d)), np.r_[ub, db]


def monomials(p, controls, work, visit, basis=None):
    """Depth-first conjunctions with product phases erased while both controls live."""

    def walk(start, q, m, depth):
        visit(m, q)
        for k in range(start, len(controls)):
            mask = m | (1 << k)
            if basis is not None and not basis[mask]:
                continue
            if q is None:
                walk(k + 1, controls[k], mask, depth)
            else:
                z = work[depth]
                p.gate("CCX", q, controls[k], z)
                walk(k + 1, z, mask, depth + 1)
                p.clear(q, controls[k], z)

    walk(0, None, 0, 0)


def repair(p, high, work, coeff, flags):
    cut = len(high) // 2
    while cut and (1 << cut) - 1 - cut + max(0, len(high) - cut - 1) > len(work):
        cut -= 1
    first = [None] * (1 << cut)
    log = []
    for i in range(1, len(first)):
        k = i.bit_length() - 1
        rem = i ^ (1 << k)
        if not rem:
            first[i] = high[k]
        else:
            q = work[len(log)]
            triple = (first[rem], high[k], q)
            log.append(triple)
            p.gate("CCX", *triple)
            first[i] = q

    def phase(j, q):
        for i, v in enumerate(first):
            used = np.flatnonzero(coeff[(j << cut) + i])
            if not len(used):
                continue
            wires = [z for z in (q, v) if z is not None]
            gate = ("NEG", "Z", "CZ")[len(wires)] + "".join(f" q{z}" for z in wires)
            for k in used:
                p.lines.append(f"{gate} if b{flags[k]}")

    monomials(p, high[cut:], work[len(log) :], phase)
    for gates in reversed(log):
        p.clear(*gates)


def chunk(p, sel, dst, work, data, care, fold):
    lam = 1 << fold
    n = len(sel) - fold
    live = care.reshape(-1, lam)
    bank = data.reshape(len(live), lam, -1)
    base = bank[np.arange(len(live)), live.argmax(1)]
    diff = (bank ^ base[:, None, :]) & live[:, :, None]
    coded = [gf2(diff[:, k]) for k in range(1, lam)]
    load = np.hstack([base] + [left for left, right in coded])
    full, basis = complete(load, live.any(1))
    coef = mobius(full)
    assert not np.any(coef[~basis])
    m = load.shape[1] - len(dst)
    if m + max(n - 1, fold - 1) > len(work):
        raise ValueError(
            f"lambda={lam}, columns={len(dst)}, ranks={m}, ladder={max(n - 1, fold - 1)}, work={len(work)}"
        )
    regs = dst + work[:m]

    def add(i, q):
        for k in np.flatnonzero(coef[i]):
            if q is None:
                p.x(regs[k])
            else:
                p.xor(q, regs[k])

    monomials(p, sel[fold:], work[m:], add, basis)
    # Fan out each controlled product with one CCX conjugated by ordinary CX gates.
    route = []
    for k, (left, right) in enumerate(coded, 1):
        for row in right:
            route.append((k, row))

    # Use one-hot controls directly to avoid charging more than one product
    # per independent difference bit.
    def onehot(ctrl, k, lane):
        if k == fold:
            for bit, (tag, row) in enumerate(route):
                if lane != tag:
                    continue
                cols = np.flatnonzero(row)
                target = dst[cols[0]]
                for j in cols[1:]:
                    p.xor(target, dst[j])
                p.gate("CCX", ctrl, work[bit], target)
                for j in cols[1:]:
                    p.xor(target, dst[j])
            return
        z = work[m + k - 1]
        p.gate("CCX", ctrl, sel[k], z)
        p.xor(ctrl, z)
        onehot(z, k + 1, lane)
        p.xor(ctrl, z)
        onehot(z, k + 1, lane + (1 << k))
        p.clear(ctrl, sel[k], z)

    if m:
        p.x(sel[0])
        onehot(sel[0], 1, 0)
        p.x(sel[0])
        onehot(sel[0], 1, 1)
        flags = []
        for q in work[:m]:
            flags.append(p.m)
            p.lines.append(f"HMR q{q} b{p.m}")
            p.m += 1
        repair(p, sel[fold:], work, coef[:, len(dst) :], flags)
    out = np.repeat(full[:, None, : len(dst)], lam, axis=1)
    pos = len(dst)
    for k, (left, right) in enumerate(coded, 1):
        end = pos + len(right)
        out[:, k] ^= (full[:, pos:end] @ right) & 1
        pos = end
    return out.reshape(len(data), -1)


def compile_select(table, care, bits, chunks):
    import kickmix as km

    n = (len(table) - 1).bit_length()
    batch = table.shape[1]
    b = km.CircuitBuilder()
    sel = [q.id for q in b.create_quantum_register(n, "selection")]
    words = [b.create_quantum_register(bits, f"word_{k}") for k in range(batch)]
    dst = [word[i].id for word in words for i in range(bits - 1)]
    work = [q.id for q in b.alloc_qubits(128 - n - batch * bits)]
    p = Program()
    p.lines = [str(b.finish_circuit()).strip()]
    data = np.zeros((1 << n, len(dst)), np.uint8)
    data[: len(table)] = ((table[..., None] >> np.arange(bits - 1)) & 1).reshape(len(table), -1)
    mask = np.pad(care, (0, len(data) - len(care)))
    actual = np.zeros_like(data)
    start = 0
    for fold, width in chunks:
        end = start + width
        actual[:, start:end] = chunk(p, sel, dst[start:end], work, data[:, start:end], mask, fold)
        start = end
    assert start == len(dst) and np.array_equal(actual[mask], data[mask])
    realized = actual.reshape(len(data), batch, bits - 1) @ (1 << np.arange(bits - 1))
    return km.Circuit("\n".join(p.lines)), realized
