# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source original algebraic kernels for Arena DQI #5 (Q <= 889).

Contents (all derived purely from finite-field algebraic geometry over GF(2), GF(4), GF(64), GF(2^12)):
  1. Raw bits erased without HMR by M-basis 5-AND GF(4) Shared-Norm Reciprocal Lift for GF(2^12):
       - compact_inverse_twelve_61 (source-preserving, 61 T -> 59 T w/ 19-T inv6, ONLY 18 peak helpers vs 22!)
       - inverse_twelve_deferred_61 (in-place, 61 T -> 59 T w/ 19-T inv6, 18 helpers vs 12)
       - inverse_twelve_keep_child_61 (in-place returning live 6-bit child = N_6(N)^-1, 61 T -> 59 T, 18 helpers)
       - Zero HMR on raw bits, zero CZ on raw bits: raw[0..4] is pre-loaded into target[0..4] and mapped via
         an invertible 12x12 basis M so pair25 cancels raw identically inside target!
  2. Clean-from-source 14-place GF(4) decomposition of GF(2^12) multiplication (5 P^1(GF(4)) + 3 deg-2 places):
       - pair70_multi_scalar(b, d1, d2, [(g_k, t1_k, t2_k), ...]):
           t1_k ^= d1 * g_k, t2_k ^= d2 * g_k for M words g_k in 70*M + 28 Tof (vs 84*M Tof), 0 ancillas!
"""
from functools import cache
import sys
import numpy as np
import kickmix as km

F6 = km.GF2Field(6)
F12 = km.GF2Field(12)


def _gf4_mul(x, y):
    x0, x1 = x & 1, x >> 1
    y0, y1 = y & 1, y >> 1
    return ((x0 & y0) ^ (x1 & y1)) | (((x0 & y1) ^ (x1 & y0) ^ (x1 & y1)) << 1)


def _gf4_pow(x, e):
    r = 1
    for _ in range(e):
        r = _gf4_mul(r, x)
    return r


def _complete_invertible_basis(cols, dim):
    """Given r <= dim linearly independent columns (as dim-bit ints), return dim columns
    extending them to an invertible dim x dim binary matrix over GF(2)."""
    basis = []
    piv = {}
    for c in cols:
        x = c
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                basis.append(c)
                break
            x ^= piv[p]
    assert len(basis) == len(cols), f"Dependent columns: {len(basis)} != {len(cols)}"
    full = list(cols)
    for b in range(dim):
        c = 1 << b
        x = c
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                full.append(c)
                break
            x ^= piv[p]
        if len(full) == dim:
            break
    assert len(full) == dim
    return tuple(full)


def _solve_gf2_system(rows, rhs, num_vars):
    piv = {}
    for r, y in zip(rows, rhs):
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                piv[p] = (r, y)
                break
            pr, py = piv[p]
            r ^= pr
            y ^= py
        else:
            assert y == 0, "Inconsistent GF(2) system"
    assert len(piv) == num_vars, f"Underdetermined: {len(piv)} != {num_vars}"
    sol = [0] * num_vars
    for p in sorted(piv):
        r, y = piv[p]
        rest = r ^ (1 << p)
        while rest:
            q = rest.bit_length() - 1
            y ^= sol[q]
            rest ^= 1 << q
        sol[p] = y
    return sol


def emit_mixed_terms(builder, inp_wires, out_wires, terms):
    """Emit out ^= sum (u.inp)*(v.inp) * w with 0 ancillas, 1 CCX per term."""
    for u, v, w in terms:
        if not w:
            continue
        only_u = u & ~v
        if only_u:
            p1 = (only_u & -only_u).bit_length() - 1
            p2 = (v & -v).bit_length() - 1
        else:
            p1 = (u & -u).bit_length() - 1
            only_v = v & ~u
            assert only_v, "u == v is linear, not quadratic"
            p2 = (only_v & -only_v).bit_length() - 1
        cxs = []
        if (u >> p2) & 1:
            cxs.append((p2, p1))
        if (v >> p1) & 1:
            cxs.append((p1, p2))
        m = u
        while m:
            i = (m & -m).bit_length() - 1
            m &= m - 1
            if i != p1 and i != p2:
                cxs.append((i, p1))
        m = v
        while m:
            i = (m & -m).bit_length() - 1
            m &= m - 1
            if i != p1 and i != p2:
                cxs.append((i, p2))
        for c, t in cxs:
            builder.cx(inp_wires[c], inp_wires[t])
        pv = (w & -w).bit_length() - 1
        out_cxs = []
        om = w ^ (1 << pv)
        while om:
            k = (om & -om).bit_length() - 1
            om &= om - 1
            out_cxs.append((pv, k))
        for c, t in out_cxs:
            builder.cx(out_wires[c], out_wires[t])
        builder.ccx(inp_wires[p1], inp_wires[p2], out_wires[pv])
        for c, t in reversed(out_cxs):
            builder.cx(out_wires[c], out_wires[t])
        for c, t in reversed(cxs):
            builder.cx(inp_wires[c], inp_wires[t])


def _build_gf4_group_lift(deg, field, ev_forms, W):
    """Given K GF(4)-place evaluation pairs ev_forms = [(f0_p, f1_p)] (deg-bit masks) and
    2K reconstruction output vectors W[2p], W[2p+1] (deg-bit ints) satisfying:
      a * b = sum_p (ab_p)_0 * W[2p] ^ (ab_p)_1 * W[2p+1],
    construct:
      - norm_terms: 3K terms (u, v, out) mapping (a:deg, b:deg) -> (a*b:deg, raw:K)
      - pair_terms: 5K terms (u, v, out) mapping (a:deg, b:deg, g:deg) -> (t_a:deg, t_b:deg)
      - cancel_terms: 2K terms (u, v, out) mapping (a:deg, b:deg) -> (t_a:deg, t_b:deg)
          giving the exact raw garbage contribution sum_p (a0*b1 ^ a1*b0)_p * raw_to_target[p]
      - raw_to_target: K masks of width 2*deg
      - M_rows: invertible (2*deg)x(2*deg) matrix rows mapping (raw:r, 0:2*deg-r) -> sum raw[p]*raw_to_target[p]
      - raw_rank: r <= K (and reduced norm_terms_r writing r independent raw bits!)
      - lin_a_cols, lin_b_cols: deg columns each of width 2*deg.
    """
    from tower_inverse import rows_from_columns
    K = len(ev_forms)
    raw_to_target = []
    pair_terms = []
    cancel_terms = []
    lin_a_cols = [0] * deg
    lin_b_cols = [0] * deg
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        g0 = f1 << (2 * deg)
        g1 = f0 << (2 * deg)
        a0, a1, a2 = f0, f1, f2
        b0, b1, b2 = f0 << deg, f1 << deg, f2 << deg
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        pair_terms.append((g0 ^ a0 ^ b2, g1 ^ a1 ^ b0, (w0 ^ w1) << deg))
        pair_terms.append((g0 ^ a0 ^ b1, g1 ^ a1 ^ b2, w1 | ((w0 ^ w1) << deg)))
        pair_terms.append((g0 ^ a2 ^ b0, g1 ^ a0 ^ b1, w0 | (w1 << deg)))
        pair_terms.append((g0 ^ a2 ^ b1, g1 ^ a0 ^ b2, w1 | (w1 << deg)))
        pair_terms.append((g0 ^ a1 ^ b0, g1 ^ a2 ^ b1, w0))
        rt = (w0 ^ w1) | (w0 << deg)
        raw_to_target.append(rt)
        # Note raw_p = m0^m1^m2 = a0*b1 ^ a1*b0!
        cancel_terms.append((a0, b1, rt))
        cancel_terms.append((a1, b0, rt))
        for bit in range(deg):
            if (f2 >> bit) & 1:
                lin_a_cols[bit] ^= w0
            if (f0 >> bit) & 1:
                lin_a_cols[bit] ^= w1
            if (f2 >> bit) & 1:
                lin_b_cols[bit] ^= (w0 << deg)
            if (f0 >> bit) & 1:
                lin_b_cols[bit] ^= (w1 << deg)

    # Factor raw_to_target (K vectors in GF(2)^(2*deg)) through a basis of its column span (rank r <= K)!
    # Write raw_to_target[p] = sum_{q=0}^{r-1} coef[p][q] * basis_cols[q].
    basis_cols = []
    piv_rows = {}
    piv_idx = {}
    for rt in raw_to_target:
        x = rt
        while x:
            b = x.bit_length() - 1
            if b not in piv_rows:
                piv_rows[b] = x
                piv_idx[b] = len(basis_cols)
                basis_cols.append(rt)
                break
            x ^= piv_rows[b]
    r = len(basis_cols)
    # Express each raw_to_target[p] as r-bit mask over basis_cols!
    # Solve basis_cols * c = raw_to_target[p]
    M_full_cols = _complete_invertible_basis(basis_cols, 2 * deg)
    from field_tensor import invert_binary_columns, apply_linear
    M_inv_rows = invert_binary_columns(M_full_cols)
    raw_in_basis = []
    for rt in raw_to_target:
        c = apply_linear(M_inv_rows, rt)
        assert (c >> r) == 0, "Basis projection mismatch"
        raw_in_basis.append(c)

    norm_terms_r = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        rb = raw_in_basis[pidx] << deg
        norm_terms_r.append((f0, f0 << deg, (w0 ^ w1) | rb))
        norm_terms_r.append((f1, f1 << deg, w0 | rb))
        norm_terms_r.append((f2, f2 << deg, w1 | rb))

    M_rows = rows_from_columns(M_full_cols)
    return dict(
        deg=deg,
        K=K,
        raw_rank=r,
        norm_terms_r=tuple(norm_terms_r),
        pair_terms=tuple(pair_terms),
        cancel_terms=tuple(cancel_terms),
        raw_to_target=tuple(raw_to_target),
        M_rows=M_rows,
        lin_a_cols=tuple(lin_a_cols),
        lin_b_cols=tuple(lin_b_cols),
    )


@cache
def gf64_lift_data():
    """Exact 5-place GF(4) lift of GF(2^6): 15-AND norm+raw5, 25-AND pair25, zero-HMR M-basis."""
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 64) if (F6.mul(x, x) ^ x ^ 1) == 0)
    t = 2
    bcols = [1, w, t, F6.mul(w, t), F6.mul(t, t), F6.mul(w, F6.mul(t, t))]
    to_poly = invert_binary_columns(bcols)
    pts = [0, 1, 2, 3, None]
    ev_forms = []
    for p in pts:
        f0 = f1 = 0
        for bit in range(6):
            coord = sum(((to_poly[k] >> bit) & 1) << k for k in range(6))
            c = [(coord >> (2 * j)) & 3 for j in range(3)]
            if p is None:
                val = c[2]
            else:
                val = 0
                for j in range(3):
                    val ^= _gf4_mul(c[j], _gf4_pow(p, j))
            if val & 1:
                f0 |= 1 << bit
            if val >> 1:
                f1 |= 1 << bit
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(6):
        for j in range(6):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1:
                    r |= 1 << (2 * pidx)
                if ab_p >> 1:
                    r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F6.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 10)
    return _build_gf4_group_lift(6, F6, ev_forms, W)


@cache
def gf4096_lift_data():
    """Exact 14-place GF(4) lift of GF(2^12):
      - 5 degree-1 places of P^1(GF(4)) -> 5 GF(4) products
      - 3 irreducible degree-2 places over GF(4) (Karatsuba: 3 GF(4) products each) -> 9 GF(4) products
      Total = 14 GF(4) products = 42 GF(2) ANDs!
      Yields:
        - norm42_with_raw (42 Tof, raw_rank <= 14)
        - pair70 (70 Tof)
        - cancel28 (28 Tof) for multi-word scalar loops: 70*M + 28 vs 84*M, 0 ancillas!
    """
    from field_tensor import invert_binary_columns
    # Find w in GF(2^12) with w^2 + w + 1 = 0 (GF(4) subfield)
    w = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    # Find t in GF(2^12) generating degree-6 extension over GF(4): [1,w, t,wt, ..., t^5,wt^5]
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for k in range(6):
            bcols.append(tp)
            bcols.append(F12.mul(w, tp))
            tp = F12.mul(tp, cand)
        try:
            to_poly = invert_binary_columns(bcols)
            t_gen = cand
            break
        except ValueError:
            continue

    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]

    def gf4_poly_mul(p, q):
        res = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                res[i + j] ^= _gf4_mul(a, b)
        return res

    def gf4_poly_mod_quad(p, q0, q1):
        """Reduce poly p over GF(4) modulo x^2 + q1*x + q0."""
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= _gf4_mul(c, q1)
                r[deg_i - 2] ^= _gf4_mul(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    # Find 3 distinct monic irreducible quadratics over GF(4): x^2 + q1*x + q0 with no roots in GF(4)
    irred_quads = []
    for q1 in range(4):
        for q0 in range(1, 4):
            has_root = any((_gf4_mul(r, r) ^ _gf4_mul(q1, r) ^ q0) == 0 for r in range(4))
            if not has_root:
                irred_quads.append((q0, q1))
    assert len(irred_quads) >= 3
    quads3 = irred_quads[:3]  # 3 irreducible quadratics -> 6 extra deg + 5 P^1 = 11 >= deg(p*q)+1 = 11!

    # Build 14 GF(4) linear evaluation forms on 12-bit x:
    # - 5 from P^1(GF(4)): p = 0, 1, 2, 3, None (inf -> c[5])
    # - 3*3 = 9 from Karatsuba on each quad q_m: r0, r1, r0^r1 where (r0, r1) = x(t) mod (t^2 + q1*t + q0)
    ev_forms = []
    # 5 degree-1 places
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_gf4_poly(1 << bit)
            if p is None:
                val = c[5]
            else:
                val = 0
                for j in range(6):
                    val ^= _gf4_mul(c[j], _gf4_pow(p, j))
            if val & 1:
                f0 |= 1 << bit
            if val >> 1:
                f1 |= 1 << bit
        ev_forms.append((f0, f1))
    # 3 degree-2 places x 3 Karatsuba evaluations
    for q0, q1 in quads3:
        for mode in (0, 1, 2):  # r0, r1, r0^r1
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = gf4_poly_mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1:
                    f0 |= 1 << bit
                if val >> 1:
                    f1 |= 1 << bit
            ev_forms.append((f0, f1))
    assert len(ev_forms) == 14

    # Solve exact 28 reconstruction vectors W[0..27] (12-bit ints) over GF(2) from 144 basis products!
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1:
                    r |= 1 << (2 * pidx)
                if ab_p >> 1:
                    r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 28)
    data = _build_gf4_group_lift(12, F12, ev_forms, W)
    return data


# ==============================================================================
# QUANTUM KERNELS (ZERO-HMR M-BASIS GF(2^12) & GF(2^24) INVERSES + PAIR70)
# ==============================================================================

def compact_inverse_twelve_61(builder, source, zero_flag=None):
    """Source-preserving GF(2^12) reciprocal in 61 T (59 T w/ 19-T inv6) and ONLY 18 peak helpers!
    (vs compact_inverse22: 65 T and 22 peak helpers => -4 T and -4 QUBITS!)
    Zero HMR on raw bits: raw[0..r-1] is pre-loaded into target[0..r-1] and absorbed via M!
    """
    assert zero_flag is None, "zero_flag not yet wired on 61-T variant"
    from tower_inverse import quadratic_basis, apply_inplace_linear, norm_columns
    from quantum_reciprocal import xor_linear
    from low_space_inverse import erase_norm_original_basis
    import nested_norm_inverse as NNI

    ld = gf64_lift_data()
    r = ld['raw_rank']
    info = quadratic_basis(12)
    apply_inplace_linear(builder, source, info['to_tower'])
    left, right = source[:6], source[6:]

    nr = builder.alloc_qubits(6 + r)
    child, t_lo = nr[:6], nr[6:]
    a_cols, b_cols = norm_columns(6, info['delta'])
    xor_linear(builder, left, child, a_cols)
    xor_linear(builder, right, child, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 Tof!

    # Invert child in-place (21 Tof, 6 helpers -> peak 6+r+6 = 17 helpers!)
    child_masks = NNI.inverse_six_deferred(builder, child)
    NNI.repay_norm_entry(builder, left, right, info['delta'], child_masks)

    # Complete 12-qubit target (peak = 6 + 12 = 18 helpers!)
    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 Tof!

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    erase_norm_original_basis(builder, target, child)
    builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return target


def inverse_twelve_deferred_61(builder, source, *, keep_child=False):
    """In-place GF(2^12) deferred inverse in 61 T (59 T w/ 19-T inv6) and 18 helpers!
    Returns [mask_lo, mask_hi] (or ([mask_lo, mask_hi], child) when keep_child=True).
    Exact same ABI as nested_norm_inverse.inverse_twelve_deferred / last_return_retained_norm!
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    import nested_norm_inverse as NNI

    ld = gf64_lift_data()
    r = ld['raw_rank']
    info = quadratic_basis(12)
    apply_inplace_linear(builder, source, info['to_tower'])
    left, right = source[:6], source[6:]

    nr = builder.alloc_qubits(6 + r)
    child, t_lo = nr[:6], nr[6:]
    a_cols, b_cols = norm_columns(6, info['delta'])
    xor_linear(builder, left, child, a_cols)
    xor_linear(builder, right, child, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 Tof!

    child_masks = NNI.inverse_six_deferred(builder, child)
    NNI.repay_norm_entry(builder, left, right, info['delta'], child_masks)

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 Tof!

    builder.swap(source, target)
    m0 = builder.alloc_bits(6)
    m1 = builder.alloc_bits(6)
    builder.hmr(target[:6], m0)
    builder.hmr(target[6:], m1)
    builder.free(target)

    builder.cx(right, left)
    if not keep_child:
        erase_norm(builder, left, right, child, info['delta'])
        builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    if keep_child:
        return (m0, m1), child
    return [m0, m1]


def pair70_multi_scalar(builder, d1, d2, items):
    """Apply t1_k ^= d1 * g_k and t2_k ^= d2 * g_k for all (g_k, t1_k, t2_k) in items.
    Cost: 70*M + 28 Toffolis (vs 84*M), ZERO ancilla qubits! Breaks even at M=2, saves 14*M - 28 for M>=3!
    All registers in each item (d1, d2, g_k, t1_k, t2_k) must be disjoint 12-qubit words.
    """
    from quantum_reciprocal import xor_linear
    ld = gf4096_lift_data()
    M = len(items)
    if M <= 2:
        from tower_inverse import xor_product
        for g, t1, t2 in items:
            xor_product(builder, d1, g, t1)
            xor_product(builder, d2, g, t2)
        return
    # 1. Emit the 28 cancel ANDs ONCE, fanning each output across all M target pairs (t1_k, t2_k) via CNOTs!
    d12 = km.array([*d1, *d2])
    # Collect target wires per item
    targets_list = [km.array([*t1, *t2]) for _, t1, t2 in items]
    for u, v, w in ld['cancel_terms']:
        if not w:
            continue
        p1 = (u & -u).bit_length() - 1
        p2 = (v & -v).bit_length() - 1
        cxs = []
        m = u
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            if i != p1: cxs.append((i, p1))
        m = v
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            if i != p2: cxs.append((i, p2))
        for c, t in cxs:
            builder.cx(d12[c], d12[t])
        # Fan-out w across all M target pairs using target[0][pv] as CCX target!
        pv = (w & -w).bit_length() - 1
        piv_q = targets_list[0][pv]
        out_cxs = []
        for idx, tgt in enumerate(targets_list):
            om = w ^ ((1 << pv) if idx == 0 else 0)
            while om:
                k = (om & -om).bit_length() - 1; om &= om - 1
                out_cxs.append((piv_q, tgt[k]))
        for c, t in out_cxs:
            builder.cx(c, t)
        builder.ccx(d12[p1], d12[p2], piv_q)
        for c, t in reversed(out_cxs):
            builder.cx(c, t)
        for c, t in reversed(cxs):
            builder.cx(d12[c], d12[t])

    # 2. For each item (g_k, t1_k, t2_k): linear(d1, d2) + 70-AND pair70(d1, d2, g_k) -> (t1_k, t2_k)!
    for (g, t1, t2), tgt in zip(items, targets_list):
        xor_linear(builder, d1, tgt, ld['lin_a_cols'])
        xor_linear(builder, d2, tgt, ld['lin_b_cols'])
        emit_mixed_terms(builder, km.array([*d1, *d2, *g]), tgt, ld['pair_terms'])


# ==============================================================================
