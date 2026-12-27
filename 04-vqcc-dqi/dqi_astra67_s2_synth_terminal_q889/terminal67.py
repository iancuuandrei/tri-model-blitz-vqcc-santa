# SPDX-License-Identifier: Apache-2.0
"""Terminal return with ten retained coordinates and contracted phase masks.

Uses the existing #55 GF64 lift, reduced17 and field arithmetic.  The 25
products have a two-wire cut after the twelfth one.  The two released
coordinates are paid in phase using the recovered word and the retained
norm.  No external table, samples or oracle are needed.
"""
from functools import cache
from itertools import combinations
import kickmix as km
from field_tensor import apply_linear, invert_binary_columns, parity_pivot
from tower_inverse import (apply_inplace_linear as change, rows_from_columns,
    kernel, norm_columns, quadratic_basis, init_norm, erase_norm)
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms, gf64_lift_data
from reduced17 import reduced17
from half_search import rowrep, rref, lin
from scalar_inverse_phase import phase_inverse_six

F = km.GF2Field(12)


def extend(basis, candidates):
    out = list(basis)
    for x in candidates:
        if rowrep(x, out) is None:
            out.append(x)
    return tuple(out)


def coordinates(x, basis):
    q = rowrep(x, basis)
    assert q is not None
    return q[0]


def indices(bits):
    while bits:
        lo = bits & -bits
        yield lo.bit_length() - 1
        bits ^= lo


def measure(b, q):
    mask = b.alloc_bits(len(q))
    b.hmr(q, mask)
    return mask


def vec(*words):
    return km.array([x for word in words for x in word])


@cache
def plan():
    ld = gf64_lift_data()
    assert ld['raw_rank'] == 5
    order = (*range(10), 11, 12, 10, 13, 14, *range(15, 25))
    terms = [ld['pair_terms'][i] for i in order]
    first, last = terms[:12], terms[12:]
    # The five initial raw columns and first twelve products occupy ten
    # directions. Choose coordinates that start with the actual raw wires.
    raw = [apply_linear(ld['M_rows'], 1 << j) for j in range(5)]
    out = extend(raw, (w for a, c, w in first))
    assert len(out) == 10
    units = tuple(1 << j for j in range(12))
    out = extend(out, units)
    to = invert_binary_columns(out)
    cols = [apply_linear(to, x) for x in ld['lin_a_cols'] + ld['lin_b_cols']]
    xspace = rref([m & 4095 for l, r, _ in last for m in (l, r)])
    assert len(xspace) == 10
    # z = conj(u) * N(z). Select four coordinates L of z and a
    # right inverse G so that six columns of the two GF64 products
    # lie in im G. The other columns are projected by I + G L.
    products = [(a, d, w << sh) for sh in (0, 6) for a, d, w in kernel(6)]
    for g0, g1 in combinations(range(10), 2):
        G = extend((), (w for j, (_, _, w) in enumerate(products) if j // 3 in (g0, g1)))
        if len(G) != 4:
            continue
        ev = extend((), (apply_linear(G, x) for x in xspace))
        if len(ev) == 4:
            break
    else:
        raise ArithmeticError('no projection')
    dual = [apply_linear(G, x) for x in xspace]
    L = tuple(lin(xspace, coordinates(1 << k, dual)) for k in range(4))
    assert [apply_linear(L, x) for x in G] == [1, 2, 4, 8]
    basis = extend(extend(L, xspace), units)
    assert len(basis) == 12
    # Remaining affine pieces in the last two coordinates use only xspace.
    tail = [coordinates(row, basis[:10]) for row in rows_from_columns(cols)[10:]]
    part1 = [(l, r, apply_linear(to, w)) for l, r, w in first]
    assert all(w < 1024 for _, _, w in part1)

    def convert(mask):
        return coordinates(mask & 4095, basis[:10]) | ((mask >> 12) << 10)

    part2 = [(convert(l), convert(r), apply_linear(to, w)) for l, r, w in last]
    residues = [(a, d, w ^ lin(G, apply_linear(L, w)), i // 15)
                for i, (a, d, w) in enumerate(products)]
    assert sum(bool(w) for a, d, w, h in residues) == 24
    return basis, G, cols, part1, tail, part2, rows_from_columns(out), residues


def repay_coordinates(b, u, n, rows, masks):
    """Return sign of measured rows of z, using z=conj(u)*n in tower basis."""
    b.cx(u[6:], u[:6])
    for sh in (0, 6):
        for a, d, w in kernel(6):
            coeff = apply_linear(rows, w << sh)
            if not coeff:
                continue
            word = u[sh:sh+6]
            l = parity_pivot(b, word, a)
            r = parity_pivot(b, n, d)
            for i in indices(coeff):
                b.ccz(masks[i], l, r)
            parity_pivot(b, n, d)
            parity_pivot(b, word, a)
    b.cx(u[6:], u[:6])
    b.free(masks)


def invert_and_hold(b, z):
    """Write u=inv0(z) over z and retain N(z), Lz with 22 clean qubits."""
    from tower_inverse import erase_norm
    start = b.num_allocated_qubits
    info = quadratic_basis(12)
    ld = gf64_lift_data()
    basis, G, cols, part1, tail, part2, mix, _ = plan()
    change(b, z, info['to_tower'])
    bank = b.alloc_qubits(11)
    n = bank[:6]
    for part, c in zip((z[:6], z[6:]), norm_columns(6, info['delta'])):
        xor_linear(b, part, n, c)
    emit_mixed_terms(b, z, bank, ld['norm_terms_r'])
    v = reduced17(b, n)
    acc = vec(bank[6:], b.alloc_qubits(5))
    assert b.num_allocated_qubits == start + 22
    xor_linear(b, z, acc, cols)
    emit_mixed_terms(b, vec(z, v), acc, part1)
    change(b, z, basis)
    old2 = measure(b, z[10:])
    xor_linear(b, z[:10], z[10:], [apply_linear(tail, 1 << j) for j in range(10)])
    out = vec(acc, z[10:])
    emit_mixed_terms(b, vec(z[:10], v), out, part2)
    change(b, out, mix)
    b.cx(out[6:], out[:6])
    # At zero the two norm identities still hold.
    erase_norm(b, out[:6], out[6:], v, info['delta'])
    b.free(v)
    repay_coordinates(b, out, n, basis[10:], old2)
    old6 = measure(b, z[4:10])
    repay_coordinates(b, out, n, basis[4:10], old6)
    b.swap(z[:10], acc)
    b.free(acc[4:])
    change(b, z, info['from_tower'])
    assert b.num_allocated_qubits == start + 10
    return n, acc[:4]


@cache
def phase_columns(w):
    alpha = apply_linear(quadratic_basis(12)['from_tower'], w)
    return tuple(tuple(indices(F.mul(1 << j, alpha))) for j in range(12))


def charge(b, p, w, pairs):
    """p times the sign from w * (the measured multipliers)."""
    mask = b.alloc_bits(1)
    b.bit_store(mask, False)
    for word, m in pairs:
        for i, subset in enumerate(phase_columns(w)):
            for j in subset:
                b.cx(m[j], mask[0])
            b.ccz(mask[0], p, word[i])
            b.bit_store(mask, False)
    b.free(mask)


def pay_group(b, u, held, pairs):
    """Apply the two masked z*word signs with 24 ANDs, including at z=0."""
    n, kept = held
    _, G, *_, residues = plan()
    for p, w in zip(kept, G):
        charge(b, p, w, pairs)
    info = quadratic_basis(12)
    change(b, u, info['to_tower'])
    b.cx(u[6:], u[:6])
    tmp = b.alloc_qubits(1)
    for a, d, w, side in residues:
        if w:
            x = u[6*side:6*side+6]
            l, r = parity_pivot(b, x, a), parity_pivot(b, n, d)
            b.init_and(l, r, tmp[0])
            charge(b, tmp[0], w, pairs)
            b.del_and(l, r, tmp[0])
            parity_pivot(b, n, d)
            parity_pivot(b, x, a)
    b.free(tmp)
    b.cx(u[6:], u[:6])
    change(b, u, info['from_tower'])
    for _, m in pairs:
        b.free(m)


def release(b, u, held):
    """Retire the two witnesses using N(z)=inv0(N(u))."""
    n, kept = held
    info = quadratic_basis(12)
    change(b, u, info['to_tower'])
    repay_coordinates(b, u, n, plan()[0][:4], measure(b, kept))
    b.free(kept)
    change(b, n, quadratic_basis(6)['to_tower'])
    measured = measure(b, n)
    b.free(n)
    v = init_norm(b, u[:6], u[6:], info['delta'])
    phase_inverse_six(b, v, measured)
    b.free(measured)
    erase_norm(b, u[:6], u[6:], v, info['delta'])
    b.free(v)
    change(b, u, info['from_tower'])


def fanout(b, h, top, mid, low):
    """Add h * top to mid and its delta multiple to low."""
    from monic_forney import add_scaled
    add_scaled(b, mid, low, 2048)
    b.ccx(h, top, mid)
    add_scaled(b, mid, low, 2048)


def restore_escrow(b, control, d, x, y):
    """On control, map A, X, Y to X, A+X+Y, A+X using three shears."""
    from monic_forney import add_scaled
    a = vec(d[0], d[2])
    b.cx(d[1], d[0])
    add_scaled(b, d[1], d[2], 2048)
    b.ccx(control, y, a)
    b.ccx(control, a, x)
    b.cx(a, y)
    b.ccx(control, x, a)
    b.cx(a, y)
    add_scaled(b, d[1], d[2], 2048)
    b.cx(d[1], d[0])


def zero20(b, word, z):
    """XOR [word == 0] into z using 20 helpers and two measured triples."""
    assert len(word) == 24
    b.x(word)
    triples = b.alloc_qubits(2)
    for i, t in enumerate(triples):
        x, y, a = word[3*i:3*i+3]
        q = b.alloc_qubits(1)
        b.init_and(x, y, q[0])
        b.init_and(q[0], a, t)
        b.del_and(x, y, q[0])
        b.free(q)
    tail = vec(triples, word[6:])
    work = b.alloc_qubits(18)
    b.init_and(tail[0], tail[1], work[0])
    for i in range(1, 18):
        b.init_and(work[i-1], tail[i+1], work[i])
    b.ccx(work[-1], tail[-1], z)
    for i in reversed(range(1, 18)):
        b.del_and(work[i-1], tail[i+1], work[i])
    b.del_and(tail[0], tail[1], work[0])
    b.free(work)
    mask = measure(b, triples)
    b.free(triples)
    for i, m in enumerate(mask):
        b.push_condition(m)
        b.ccz(*word[3*i:3*i+3])
        b.pop_condition()
    b.free(mask)
    b.x(word)
