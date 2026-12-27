# SPDX-License-Identifier: Apache-2.0
"""Strike 5: 77-Toffoli GF(2^12) quotient phase (upgrades phase6's 79-T phase by -2 T x 17 = -34 T!).

Replaces the 21-T inverse_six_keep_child inside phase6.py with a 19-T fresh19_keep_child
(using Agniv Banerjee's clean-room 6+3+10 GF(64) Boolean certificate from inverse19.py),
keeping the 3-bit GF(8) reciprocal norm w = inv0(N_3(N_6)) live through pair25 and erasing
the entry norm immediately at 0 T!

Peak width: Q_entry + 6 (norm) + 13 (fresh19_keep_child) = Q_entry + 19 <= 889 for Q_entry <= 870.
Gracefully falls back to 79-T phase6 if Q_entry + 19 > width.
Static count: 15 (norm+raw) + 19 (fresh19_keep_child) + 25 (pair25) + 15 (old norm) + 3 (inv3) = 77 T!
"""
import kickmix as km
from tower_inverse import (norm_columns, quadratic_basis, apply_inplace_linear,
                           phase_product, init_norm, erase_norm, kernel)
from quantum_reciprocal import xor_linear
from field_tensor import parity_pivot
from phase_lift import bits, pivots
from neon_kernels import gf64_lift_data, emit_mixed_terms
import inverse19
import phase6

calls77 = 0
calls79 = 0


def fresh19_keep_child(b, x):
    """Preserve 6-bit x and return (inv0(x), w = inv0(N_3(x))) in 19 T and 13 peak helpers.
    w is returned in the GF(8)[h] basis (h^2 = h + k) of inverse19.geometry().
    """
    import nested_norm_inverse as nni
    to, fr, raw, ncols, rm, post, known, gates, k = inverse19.geometry()
    apply_inplace_linear(b, x, to)
    p = b.alloc_qubits(6)
    emit_mixed_terms(b, x, p, [(l, r << 3, 1 << i) for i, (l, r) in enumerate(raw)])  # 6 T
    w = b.alloc_qubits(3)
    xor_linear(b, km.array([*x, *p]), w, ncols)
    nni.inverse_three(b, w)                                                           # 3 T
    apply_inplace_linear(b, p, rm)
    aux = p[:4]
    target = km.array([*p[4:], *b.alloc_qubits(4)])
    signals = km.array([*x, *aux, *w])
    for i, pat in enumerate(known):
        for j, q in enumerate(signals):
            if pat >> j & 1:
                b.cx(q, target[i])
    emit_mixed_terms(b, signals, target, gates)                                       # 10 T
    masks = b.alloc_bits(4)
    b.hmr(aux, masks)
    b.free(aux)
    for i, (l, r) in enumerate(raw):
        a = parity_pivot(b, x[:3], l)
        c = parity_pivot(b, x[3:], r)
        for j, row in enumerate(rm[:4]):
            if row >> i & 1:
                b.ccz(masks[j], a, c)
        parity_pivot(b, x[3:], r)
        parity_pivot(b, x[:3], l)
    b.free(masks)
    apply_inplace_linear(b, target, post)
    # Keep w live (do NOT erase w here); return target in original GF(64) polynomial basis!
    apply_inplace_linear(b, target, fr)
    apply_inplace_linear(b, x, fr)
    return target, w


def phase77(b, source, targets, base, width=889, negative=False):
    """77-T GF(2^12) quotient phase (falls back to 79-T phase6 if entry + 19 > width)."""
    global calls77, calls79
    if b.num_allocated_qubits + 19 > width:
        calls79 += 1
        return phase6.phase(b, source, targets, base, negative=negative)
    assert len(source) == 12 and targets and all(len(w) == len(m) == 12 for w, m, _ in targets)
    assert len(set([*source, *(q for w, m, _ in targets for q in w)])) == 12 * (1 + len(targets))
    calls77 += 1
    entry = b.num_allocated_qubits
    info = quadratic_basis(12)
    d = gf64_lift_data()
    to6, fr6, _, _, _, _, _, _, k6 = inverse19.geometry()

    apply_inplace_linear(b, source, info['to_tower'])
    left, right = source[:6], source[6:]

    # 1. Compute norm = N_6(source) + pay raw correction simultaneously (15 T, peak +7)
    norm = b.alloc_qubits(6)
    temp = b.alloc_qubits(1)
    for i, (l, r, w) in enumerate(d['norm_terms_r']):
        a = parity_pivot(b, source, l)
        c = parity_pivot(b, source, r)
        b.init_and(a, c, temp[0])
        for j in bits(w & 63):
            b.cx(temp[0], norm[j])
        if not (negative and i == 0):
            phase6.pay(b, temp[0], targets, d['raw_to_target'][i // 3])
        b.del_and(a, c, temp[0])
        parity_pivot(b, source, r)
        parity_pivot(b, source, l)
    b.free(temp)
    for half, cols in zip((left, right), norm_columns(6, info['delta'])):
        xor_linear(b, half, norm, cols)

    # 2. Compute z = inv0(norm) & child = inv0(N_3(norm)) preserving norm (19 T, peak +19!)
    z, child = fresh19_keep_child(b, norm)
    # Erase norm immediately against unchanged (left, right) at 0 T!
    erase_norm(b, left, right, norm, info['delta'])
    b.free(norm)

    # 3. Emit 25-T pair terms with z = inv0(norm) (25 T, peak +10)
    x = km.array([*source, *z])
    for q, w in zip(source, d['lin_a_cols'] + d['lin_b_cols'], strict=True):
        phase6.pay(b, q, targets, w)
    temp = b.alloc_qubits(1)
    for l, r, w in d['pair_terms']:
        p, q, steps = pivots(b, x, l, r)
        b.init_and(p, q, temp[0])
        phase6.pay(b, temp[0], targets, w)
        b.del_and(p, q, temp[0])
        for i, j in reversed(steps):
            b.cx(x[i], x[j])
    b.free(temp)

    # 4. HMR z in GF(8)[h] basis (to6), rebuild old norm (15 T), pay inv_mask, invert child (3 T), erase!
    apply_inplace_linear(b, z, to6)
    inv_mask = b.alloc_bits(6)
    b.hmr(z, inv_mask)
    b.free(z)
    old = init_norm(b, left, right, info['delta'])
    apply_inplace_linear(b, old, to6)
    lo, hi = old[:3], old[3:]
    b.cx(hi, lo)
    phase_product(b, lo, child, inv_mask[:3], kernel(3))
    b.cx(hi, lo)
    phase_product(b, hi, child, inv_mask[3:], kernel(3))
    b.free(inv_mask)
    base.inverse_three(b, child)
    erase_norm(b, lo, hi, child, k6)
    b.free(child)
    apply_inplace_linear(b, old, fr6)
    erase_norm(b, left, right, old, info['delta'])
    b.free(old)
    apply_inplace_linear(b, source, info['from_tower'])
    assert b.num_allocated_qubits == entry


def install(v, width=889):
    original = v.Phase.Unguarded
    assert original.phase_quotients12.__module__ == 'quotient_phase84'
    original.phase_quotients12 = lambda builder, source, targets: phase77(builder, source, targets, original, width=width)
