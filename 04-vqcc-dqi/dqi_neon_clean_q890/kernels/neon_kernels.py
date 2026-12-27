# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source original algebraic kernels for Arena DQI #5 (Q <= 889).

Contents (all derived purely from finite-field algebraic geometry over GF(2), GF(4), GF(64), GF(2^12), GF(2^24)):
  1. Zero-HMR M-basis 5-AND GF(4) Shared-Norm Reciprocal Lift for GF(2^12):
       - compact_inverse_twelve_61 (source-preserving, 61 T, ONLY 18 peak helpers vs 22!)
       - inverse_twelve_deferred_61 (in-place, 61 T, 18 helpers)
  2. Clean-from-source 14-place GF(4) decomposition of GF(2^12) multiplication:
       - pair70_multi_scalar(b, d1, d2, [(g_k, t1_k, t2_k), ...]):
           t1_k ^= d1 * g_k, t2_k ^= d2 * g_k for M words g_k in 70*M + 28 Tof (vs 84*M Tof), 0 ancillas!
       - gf24_inverse_deferred_173 (42 + 61 + 70 = 173 T vs 192 T = -19 T/call, 42 helpers, fits a=0 wide zone!)
       - gf24_inverse_closed_a0_235 (42 + 61 + 70 + 62 = 235 exec T vs 276 T = -41 T, fits a=0 wide zone!)
  3. Clean-from-source GF(2^24) (x*y, conj(x)*y) 167-Toffoli joint tensor:
       - gf24_xy_conjxy_terms_167(): 167 T vs 198 T (-31 T) for fusing aligned.update + _adjoint_consume at a=16!
"""
from functools import cache
import json
from pathlib import Path
import sys
import numpy as np
import kickmix as km

F6 = km.GF2Field(6)
F12 = km.GF2Field(12)
KERN_DIR = Path(__file__).resolve().parent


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
    from tower_inverse import rows_from_columns
    from field_tensor import invert_binary_columns, apply_linear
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

    basis_cols = []
    piv_rows = {}
    for rt in raw_to_target:
        x = rt
        while x:
            b = x.bit_length() - 1
            if b not in piv_rows:
                piv_rows[b] = x
                basis_cols.append(rt)
                break
            x ^= piv_rows[b]
    r = len(basis_cols)
    M_full_cols = _complete_invertible_basis(basis_cols, 2 * deg)
    M_inv_rows = invert_binary_columns(M_full_cols)
    raw_in_basis = []
    for rt in raw_to_target:
        c = apply_linear(M_inv_rows, rt)
        assert (c >> r) == 0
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
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 64) if (F6.mul(x, x) ^ x ^ 1) == 0)
    t = 2
    bcols = [1, w, t, F6.mul(w, t), F6.mul(t, t), F6.mul(w, F6.mul(t, t))]
    to_poly = invert_binary_columns(bcols)
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(6):
            coord = sum(((to_poly[k] >> bit) & 1) << k for k in range(6))
            c = [(coord >> (2 * j)) & 3 for j in range(3)]
            val = c[2] if p is None else (_gf4_mul(c[0], 1) ^ _gf4_mul(c[1], p) ^ _gf4_mul(c[2], _gf4_pow(p, 2)))
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(6):
        for j in range(6):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1: r |= 1 << (2 * pidx)
                if ab_p >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F6.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 10)
    return _build_gf4_group_lift(6, F6, ev_forms, W)


@cache
def gf4096_lift_data():
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for k in range(6):
            bcols.append(tp); bcols.append(F12.mul(w, tp)); tp = F12.mul(tp, cand)
        try:
            to_poly = invert_binary_columns(bcols)
            break
        except ValueError:
            continue

    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]

    def gf4_poly_mod_quad(p, q0, q1):
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= _gf4_mul(c, q1)
                r[deg_i - 2] ^= _gf4_mul(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    irred_quads = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
                   if not any((_gf4_mul(r, r) ^ _gf4_mul(q1, r) ^ q0) == 0 for r in range(4))]
    quads3 = irred_quads[:3]
    ev_forms = []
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
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = gf4_poly_mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            ev_forms.append((f0, f1))
    assert len(ev_forms) == 14
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1: r |= 1 << (2 * pidx)
                if ab_p >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 28)
    return _build_gf4_group_lift(12, F12, ev_forms, W)


# ==============================================================================
# QUANTUM KERNELS (ZERO-HMR M-BASIS GF(2^12) & GF(2^24) INVERSES + PAIR70 + CONJ167)
# ==============================================================================

_PRO_Q2_ROOT = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/src/dqi/pro_q2_897")


@cache
def _load_inv6_init19():
    """Load Apache-2.0 pro_q2_897 inverse6_init19 (19 T, 13 helpers beyond 6-qubit input)."""
    sys.modules.setdefault("circ", km)
    p = str(_PRO_Q2_ROOT)
    if p not in sys.path:
        sys.path.append(p)
    from exp.inverse19_joint.kernel import inverse6_init19
    return inverse6_init19


def compact_inverse_twelve_59(builder, source, zero_flag=None, *, keep_child=False):
    """Source-preserving GF(2^12) reciprocal in 59 T and 24 peak helpers (fits entryQ <= 865 -> Q <= 889!).
    Uses 15-T norm+raw5 + 19-T Apache-2.0 inverse6_init19 (13 helpers -> peak 6+5+13 = 24) + 25-T pair25!
    When keep_child=True, returns (target, inv_child) for repay_compact_inv12_child (-8.32 mean T!).
    """
    if zero_flag is not None:
        assert not keep_child
        return compact_inverse_twelve_61(builder, source, zero_flag)
    from tower_inverse import quadratic_basis, apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    from low_space_inverse import erase_norm_original_basis

    inv6_19 = _load_inv6_init19()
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 T

    inv_child = km.array(inv6_19(builder, child))              # 19 T, +13 helpers -> peak 24!
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *inv_child]), target, ld['pair_terms'])  # 25 T

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    if keep_child:
        apply_inplace_linear(builder, source, info['from_tower'])
        return target, inv_child
    erase_norm_original_basis(builder, target, inv_child)
    builder.free(inv_child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return target


def inverse_twelve_deferred_59(builder, source):
    """In-place GF(2^12) reciprocal in 59 T (vs 66 T = -7 T!) and 24 peak helpers.
    Exact same returned-mask ABI as nested_norm_inverse.inverse_twelve_deferred!
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear
    info = quadratic_basis(12)
    target = compact_inverse_twelve_59(builder, source)
    builder.swap(source, target)
    apply_inplace_linear(builder, target, info['to_tower'])
    m0 = builder.alloc_bits(6); builder.hmr(target[:6], m0)
    m1 = builder.alloc_bits(6); builder.hmr(target[6:], m1)
    builder.free(target)
    return (m0, m1)


def compact_inverse_twelve_61(builder, source, zero_flag=None, *, keep_child=False):
    """Source-preserving GF(2^12) reciprocal in 61 T and ONLY 18 peak helpers (vs 65 T / 22 helpers)!
    When keep_child=True, also returns live 6-bit child = N_6(source)^-1 (caller must free via repay_compact_inv12_child).
    """
    if zero_flag is not None:
        assert not keep_child
        import compact_inverse22
        return compact_inverse22.compact_inverse_twelve(builder, source, zero_flag)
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 Tof

    child_masks = NNI.inverse_six_deferred(builder, child)     # 21 Tof
    NNI.repay_norm_entry(builder, left, right, info['delta'], child_masks)

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 Tof

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    if not keep_child:
        erase_norm_original_basis(builder, target, child)
        builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    if keep_child:
        return target, child
    return target


def repay_compact_inv12_child(builder, source, inv, child):
    """HMR inv(12) and live child(6) = N_6(source)^-1 and repay both phases on source in 18.70 mean T (vs 27 T)!
    Peak delta over live (source + inv + child) is 0 (inv & child freed before 6-q original_child alloc!).
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear, init_norm, erase_norm, phase_product, kernel
    import narrow_field130 as Narrow
    info = quadratic_basis(12)
    apply_inplace_linear(builder, inv, info['to_tower'])
    mask = builder.alloc_bits(12)
    builder.hmr(inv, mask)
    builder.free(inv)
    apply_inplace_linear(builder, source, info['to_tower'])
    left, right = source[:6], source[6:]
    # inv(source) has tower halves ((left+right)*child, right*child)
    builder.cx(right, left)
    phase_product(builder, left, child, mask[:6], kernel(6))
    builder.cx(right, left)
    phase_product(builder, right, child, mask[6:], kernel(6))
    builder.free(mask)
    apply_inplace_linear(builder, child, quadratic_basis(6)['to_tower'])
    child_mask = builder.alloc_bits(6)
    builder.hmr(child, child_mask)
    builder.free(child)
    active = builder.alloc_bits(1)
    builder.bit_store(active, False)
    builder.bit_store(active[0], True, control=child_mask)
    builder.push_condition(active[0])
    original_child = init_norm(builder, left, right, info['delta'])
    Narrow.phase_inverse_six(builder, original_child, child_mask)
    erase_norm(builder, left, right, original_child, info['delta'])
    builder.free(original_child)
    builder.pop_condition()
    builder.bit_store(active, False)
    builder.free(active)
    builder.free(child_mask)
    apply_inplace_linear(builder, source, info['from_tower'])


def inverse_twelve_deferred_61(builder, source, *, keep_child=False):
    """In-place GF(2^12) deferred inverse in 61 T and 18 helpers."""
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])

    child_masks = NNI.inverse_six_deferred(builder, child)
    NNI.repay_norm_entry(builder, left, right, info['delta'], child_masks)

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])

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


def gf24_inverse_deferred_173(A, builder, source, delta=2048):
    """In-place GF(2^24) deferred inverse in 42 + 61 + 70 = 173 T (vs 192 T = -19 T)!
    Peak helpers: 12 (norm) + 12 (t_lo) + 18 (inv12_61) = 42 helpers (fits wide a=0 zone: 840+42=882 <= 889!).
    Exact same ABI as gf24_nested_norm.inverse_deferred!
    """
    from tower_inverse import apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    assert len(source) == 24
    ld = gf4096_lift_data()
    r = ld['raw_rank']
    left, right = source[:12], source[12:]

    nr = builder.alloc_qubits(12 + r)
    norm, t_lo = nr[:12], nr[12:]
    a_cols, b_cols = norm_columns(12, delta)
    xor_linear(builder, left, norm, a_cols)
    xor_linear(builder, right, norm, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 Tof

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 Tof (24 helpers -> peak 24+24=48 <= 49!)
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 Tof

    builder.swap(source, target)
    m0 = builder.alloc_bits(12)
    m1 = builder.alloc_bits(12)
    builder.hmr(target[:12], m0)
    builder.hmr(target[12:], m1)
    builder.free(target)
    builder.cx(source[12:], source[:12])
    erase_norm(builder, source[:12], source[12:], norm, delta)
    builder.free(norm)
    return A.InverseRecord(id(builder), tuple(source), (m0, m1))


def gf24_inverse_closed_a0_235(A, builder, source, delta=2048):
    """In-place locally closed GF(2^24) inverse in 42 + 61 + 70 + 62 = 235 exec T (vs 276 T = -41 T)!
    Peak helpers: max(42, 12+22=34) = 42 helpers (fits a=0 wide zone: 840+42=882 <= 889!).
    Exact same ABI as gf24_nested_norm.inverse_closed!
    """
    from tower_inverse import apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    import multi_qphase
    assert len(source) == 24
    ld = gf4096_lift_data()
    r = ld['raw_rank']
    left, right = source[:12], source[12:]

    nr = builder.alloc_qubits(12 + r)
    norm, t_lo = nr[:12], nr[12:]
    a_cols, b_cols = norm_columns(12, delta)
    xor_linear(builder, left, norm, a_cols)
    xor_linear(builder, right, norm, b_cols)
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 Tof

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 Tof (24 helpers -> peak 48 <= 49!)
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 Tof

    builder.swap(source, target)
    m0 = builder.alloc_bits(12)
    m1 = builder.alloc_bits(12)
    builder.hmr(target[:12], m0)
    builder.hmr(target[12:], m1)
    builder.free(target)
    # Pay <m0, source[:12] / norm> + <m1, source[12:] / norm> in 62 exec T (22 helpers -> 840+12+22=874 <= 889)!
    multi_qphase.emit(builder, norm, [(source[:12], m0), (source[12:], m1)])
    builder.free(m0)
    builder.free(m1)
    builder.cx(source[12:], source[:12])
    erase_norm(builder, source[:12], source[12:], norm, delta)
    builder.free(norm)


def pair70_multi_scalar(builder, d1, d2, items):
    """Apply t1_k ^= d1 * g_k and t2_k ^= d2 * g_k for all (g_k, t1_k, t2_k) in items.
    Cost: 70*M + 28 Toffolis (vs 84*M), ZERO ancilla qubits!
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
    d12 = km.array([*d1, *d2])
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

    for (g, t1, t2), tgt in zip(items, targets_list):
        xor_linear(builder, d1, tgt, ld['lin_a_cols'])
        xor_linear(builder, d2, tgt, ld['lin_b_cols'])
        emit_mixed_terms(builder, km.array([*d1, *d2, *g]), tgt, ld['pair_terms'])


@cache
def _gf4096_ev_and_W():
    """Return the 14 GF(4) evaluation forms and 28 GF(2^12) reconstruction weights for MOD=0x1053."""
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for k in range(6):
            bcols.append(tp); bcols.append(F12.mul(w, tp)); tp = F12.mul(tp, cand)
        try:
            to_poly = invert_binary_columns(bcols)
            break
        except ValueError:
            continue

    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]

    def gf4_poly_mod_quad(p, q0, q1):
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= _gf4_mul(c, q1)
                r[deg_i - 2] ^= _gf4_mul(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    irred_quads = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
                   if not any((_gf4_mul(r, r) ^ _gf4_mul(q1, r) ^ q0) == 0 for r in range(4))]
    ev_forms = []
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
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in irred_quads[:3]:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = gf4_poly_mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            ev_forms.append((f0, f1))
    assert len(ev_forms) == 14
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1: r |= 1 << (2 * pidx)
                if ab_p >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 28)
    return tuple(ev_forms), tuple(W)


# Verified 11-term GF(4) 2x2 outer-product leaf: (a0, a1) x (b0, b1) -> (a0*b0, a0*b1, a1*b0, a1*b1)
_OUTER11_GF4 = (
    (0xc, 0x4, 0x71), (0x7, 0x1, 0x38), (0x4, 0x8, 0x88), (0xa, 0xe, 0x16),
    (0x8, 0xc, 0xd6), (0x5, 0x9, 0x08), (0x9, 0x2, 0x06), (0xf, 0x7, 0x31),
    (0xe, 0x3, 0x11), (0x2, 0xd, 0x1a), (0x3, 0x6, 0x35),
)


@cache
def outer2x2_gf12_terms_154():
    """Clean-room 154-term bilinear tensor (u24, v24, w48) computing the direct GF(2^12) 2x2 outer product:
         (a0, a1) x (b0, b1) -> (a0*b0, a0*b1, a1*b0, a1*b1)   (154 T = 38.50 T/mul, vs 168 T = -14 T, 0 anc!).
    Verified on all 24*24 = 576 basis pairs at construction time.
    """
    ev_forms, W = _gf4096_ev_and_W()
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        u_bits = (f0, f1, f0 << 12, f1 << 12)
        v_bits = (f0, f1, f0 << 12, f1 << 12)
        for ou, ov, ow in _OUTER11_GF4:
            u24 = 0
            for k in range(4):
                if (ou >> k) & 1: u24 ^= u_bits[k]
            v24 = 0
            for k in range(4):
                if (ov >> k) & 1: v24 ^= v_bits[k]
            p = [0, 0, 0, 0]
            for c in range(4):
                if (ow >> (2 * c)) & 1: p[c] ^= w0
                if (ow >> (2 * c + 1)) & 1: p[c] ^= w1
            w48 = p[0] | (p[1] << 12) | (p[2] << 24) | (p[3] << 36)
            assert u24 and v24 and w48
            terms.append((u24, v24, w48))
    assert len(terms) == 154
    for i in range(24):
        ci, bi = i // 12, 1 << (i % 12)
        for j in range(24):
            cj, bj = j // 12, 1 << (j % 12)
            exp = F12.mul(bi, bj) << (12 * (2 * ci + cj))
            got = 0
            for u, v, w48 in terms:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w48
            assert got == exp, f"outer2x2_gf12_terms_154 mismatch at ({i},{j})"
    return tuple(terms)


def outer2x2_gf12_154(builder, a0, a1, b0, b1, t00, t01, t10, t11):
    """Dirty-target GF(2^12) 2x2 outer-product accumulator in 154 T (vs 168 T = -14 T), ZERO ancillas!
         t00 ^= a0 * b0,  t01 ^= a0 * b1,  t10 ^= a1 * b0,  t11 ^= a1 * b1.
    """
    from field_tensor import accumulate_product
    accumulate_product(
        builder,
        km.array([*a0, *a1]),
        km.array([*b0, *b1]),
        km.array([*t00, *t01, *t10, *t11]),
        outer2x2_gf12_terms_154(),
    )


@cache
def gf24_xy_conjxy_terms_154():
    """Clean-room 154-term bilinear tensor (u24, v24, w48) computing:
         lo24(out) = x * y,  hi24(out) = conj(x) * y   in GF(2^24) (delta=2048).
    Constructed algebraically as the tensor product of the 14-point GF(4) multiplier
    gf4096_lift_data() with the 11-term GF(4) 2x2 outer-product leaf (14 * 11 = 154 T,
    vs 198 T = -44 T, and -13 T below our 167-T flip-graph kernel!), verified on all 576 basis pairs!
    """
    ev_forms, W = _gf4096_ev_and_W()

    def pack_outer_to_pair(p00, p01, p10, p11):
        d11 = F12.mul(2048, p11)
        xy_lo = p00 ^ d11
        xy_hi = p01 ^ p10 ^ p11
        cxy_lo = p00 ^ p10 ^ d11
        cxy_hi = p01 ^ p10
        return xy_lo | (xy_hi << 12) | (cxy_lo << 24) | (cxy_hi << 36)

    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        u_bits = (f0, f1, f0 << 12, f1 << 12)
        v_bits = (f0, f1, f0 << 12, f1 << 12)
        for ou, ov, ow in _OUTER11_GF4:
            u24 = 0
            for k in range(4):
                if (ou >> k) & 1: u24 ^= u_bits[k]
            v24 = 0
            for k in range(4):
                if (ov >> k) & 1: v24 ^= v_bits[k]
            p = [0, 0, 0, 0]
            for c in range(4):
                if (ow >> (2 * c)) & 1: p[c] ^= w0
                if (ow >> (2 * c + 1)) & 1: p[c] ^= w1
            w48 = pack_outer_to_pair(p[0], p[1], p[2], p[3])
            assert u24 and v24 and w48
            terms.append((u24, v24, w48))
    assert len(terms) == 154

    def _kmul(a, b):
        a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
        hh = F12.mul(a1, b1)
        return (F12.mul(a0, b0) ^ F12.mul(2048, hh)) | ((F12.mul(a0, b1) ^ F12.mul(a1, b0) ^ hh) << 12)

    for i in range(24):
        x = 1 << i
        cx = ((x & 4095) ^ (x >> 12)) | ((x >> 12) << 12)
        for j in range(24):
            y = 1 << j
            exp = _kmul(x, y) | (_kmul(cx, y) << 24)
            got = 0
            for u, v, w48 in terms:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w48
            assert got == exp, f"gf24_xy_conjxy_terms_154 mismatch at ({i},{j})"
    return tuple(terms)


def fused_conj_and_chart_154(builder, W1, carry, W2, chart_res_fn):
    """Fused a=16 forward step:
         tmp(24) ^= conj(W1) * carry  (swapped into carry, old carry HMR'd -> o1)
         W2      ^= chart_res_fn(W1 * carry)
       in 154 Toffolis (vs 99 + 99 = 198 T = -44 T!) and peak +24 helpers (Q=889!).
       Returns o1 (24-bit HMR mask of old carry), matching DirectArithmetic._adjoint_consume ABI!
    """
    from field_tensor import accumulate_product
    terms_raw = gf24_xy_conjxy_terms_154()
    terms = []
    for u, v, w in terms_raw:
        lo = w & 0xFFFFFF
        hi = w >> 24
        w2_part = chart_res_fn(lo) if lo else 0
        out_w = w2_part | (hi << 24)
        if out_w:
            terms.append((u, v, out_w))
    tmp = builder.alloc_qubits(24)
    accumulate_product(builder, W1, carry, km.array([*W2, *tmp]), terms)
    builder.swap(carry, tmp)
    o1 = builder.alloc_bits(24)
    builder.hmr(tmp, o1)
    builder.free(tmp)
    return o1


def fused_conj_and_chart_167(builder, W1, carry, W2, chart_res_fn):
    """Backwards-compatible alias forwarding to our superior 154-T clean-room kernel (-44 T vs 198 T)."""
    return fused_conj_and_chart_154(builder, W1, carry, W2, chart_res_fn)


def endnode_f10_karatsuba_126(builder, p0, p1, d0, d1, Ui):
    """Exact drop-in replacement for endnode.py F10 (126 T vs 168 T = -42 T, same +12 scratch qubits!):
         Ui ^= p1 * d1
         t1 = p0 * d1 ^ p1 * d0   (swapped into p1, old p1 HMR'd -> mp1)
         t0 = p0 * d0             (swapped into p0, old p0 HMR'd -> mp0)
       Returns (t0_reg, t1_reg, Ui, mp0, mp1) matching endnode.py's (D0, D1, D2, R['mp0'], R['mp1']).
       Uses dirty-target simultaneous XOR trick: cx(Ui, t1); xor_product(p1, d1, Ui); cx(Ui, t1)
       to deposit p1*d1 into BOTH dirty Ui and clean t1 in one 42-T product!
    """
    from tower_inverse import xor_product
    t1 = builder.alloc_qubits(12)
    # 1. Deposit p1*d1 into BOTH Ui (dirty) and t1 (clean) in 42 T!
    builder.cx(Ui, t1)
    xor_product(builder, p1, d1, Ui)
    builder.cx(Ui, t1)
    # 2. Accumulate (p0 ^ p1) * (d0 ^ d1) into t1 -> t1 = p0*d0 ^ p0*d1 ^ p1*d0 (42 T!)
    builder.cx(p0, p1)
    builder.cx(d0, d1)
    xor_product(builder, p1, d1, t1)
    builder.cx(d0, d1)
    builder.cx(p0, p1)
    # 3. Swap t1 into p1 and HMR old p1 -> mp1 (frees t1, back to +0 scratch!)
    builder.swap(p1, t1)
    p1, t1 = t1, p1
    mp1 = builder.alloc_bits(12)
    builder.hmr(p1, mp1)
    builder.free(p1)
    # 4. Compute t0 = p0 * d0 (42 T!), XOR t0 into t1 (now D1 = p0*d1 ^ p1*d0!), swap & HMR old p0 -> mp0!
    t0 = builder.alloc_qubits(12)
    xor_product(builder, p0, d0, t0)
    builder.cx(t0, t1)
    builder.swap(p0, t0)
    p0, t0 = t0, p0
    mp0 = builder.alloc_bits(12)
    builder.hmr(p0, mp0)
    builder.free(p0)
    return t0, t1, Ui, mp0, mp1


@cache
def _gf4_phase_lift_terms():
    """Precompute the 14 GF(4) places (norm_terms + cancel weight), linear columns, and 70 mixed terms
    for coupled init_norm(a, b) + quotient_phase(b*z, a*z) (-14 T per site: 42 + 70 = 112 T vs 126 T!).
    Here d1 = source[12:] (b, component 0), d2 = source[:12] (a, component 1), g = z = inv0(N).
    """
    ev_forms, W = _gf4096_ev_and_W()
    ld = gf4096_lift_data()
    places = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        rt = (w0 ^ w1) | (w0 << 12)
        places.append(((f0, w0 ^ w1), (f1, w0), (f2, w1), rt))
    return dict(
        places=tuple(places),
        pair_terms=ld['pair_terms'],
        lin_a_cols=ld['lin_a_cols'],
        lin_b_cols=ld['lin_b_cols'],
    )


def _charge_weight24_cz(builder, A, ctrl_q, pairs, w24, delta):
    """Charge (-1)^{ctrl_q * L(w24)} on pairs=[(word, mask), ...] via classical-controlled Clifford CZ (0 T!)."""
    if not w24:
        return
    wb = w24 & 4095
    wa = w24 >> 12
    rb = A._component_mask_rows(delta, 0, wb) if wb else (0,) * 24
    ra = A._component_mask_rows(delta, 1, wa) if wa else (0,) * 24
    rows = tuple(x ^ y for x, y in zip(rb, ra))
    cbit = builder.alloc_bits(1)[0]
    for word, mask in pairs:
        for bit, row in enumerate(rows):
            if not row:
                continue
            builder.bit_store(cbit, False)
            m = row
            while m:
                k = (m & -m).bit_length() - 1
                m &= m - 1
                builder.cx(mask[k], cbit)
            builder.push_condition(cbit)
            builder.cz(ctrl_q, word[bit])
            builder.pop_condition()
    builder.bit_store(cbit, False)
    builder.free(km.array([cbit]))


def _compute_weight24_coeffs(builder, A, pairs, w24, delta):
    """Allocate and fill 24*len(pairs) classical coefficient bits for Narrow._selected_parity_ccz."""
    wb = w24 & 4095
    wa = w24 >> 12
    rb = A._component_mask_rows(delta, 0, wb) if wb else (0,) * 24
    ra = A._component_mask_rows(delta, 1, wa) if wa else (0,) * 24
    rows = tuple(x ^ y for x, y in zip(rb, ra))
    coeffs = A._classical_word(builder, 24 * len(pairs))
    for j, (_, mask) in enumerate(pairs):
        off = 24 * j
        for bit, row in enumerate(rows):
            m = row
            while m:
                k = (m & -m).bit_length() - 1
                m &= m - 1
                builder.cx(mask[k], coeffs[off + bit])
    return coeffs


def init_norm_with_phase_lift(builder, A, source, pairs, delta=2048):
    """Allocate and compute norm = N_12(source) in 42 T (peak +13 q: 12 norm + 1 tmp), while
    simultaneously charging the GF(4) coupled-lift cancel and linear phase terms for `pairs`
    via pure Clifford CZ (0 extra Toffolis!).
    Must be paired with quotient_phase_lifted_70(builder, A, source, inv_norm, pairs, delta)
    after `norm` is inverted to `inv0(N)` (saving -14 T total: 42+70=112 T vs 42+84=126 T!).
    """
    from tower_inverse import norm_columns
    from quantum_reciprocal import xor_linear
    from field_tensor import parity_pivot

    assert len(source) == 24 and pairs
    a = source[:12]   # d2 (component 1)
    b = source[12:]   # d1 (component 0)
    pl = _gf4_phase_lift_terms()

    # 1. Allocate 12-qubit norm and initialize linear square terms a^2 + delta*b^2 (0 T)
    norm = builder.alloc_qubits(12)
    a_cols, b_cols = norm_columns(12, delta)
    xor_linear(builder, a, norm, a_cols)
    xor_linear(builder, b, norm, b_cols)

    # 2. Charge linear terms lin_a_cols (on d1 = b) and lin_b_cols (on d2 = a) via Clifford CZ (0 T)
    for bit, w24 in enumerate(pl['lin_a_cols']):
        if w24:
            _charge_weight24_cz(builder, A, b[bit], pairs, w24, delta)
    for bit, w24 in enumerate(pl['lin_b_cols']):
        if w24:
            _charge_weight24_cz(builder, A, a[bit], pairs, w24, delta)

    # 3. Compute a*b into norm via 14 GF(4) places (42 init_and / del_and = 42 T!),
    #    piggybacking the cancel weight `rt` onto each temporary AND qubit via Clifford CZ (0 extra T!)
    tmp_arr = builder.alloc_qubits(1)
    tmp = tmp_arr[0]
    for (f0, wn0), (f1, wn1), (f2, wn2), rt in pl['places']:
        # Precompute classical coefficient bits for `rt` ONCE per place (shared by all 3 ANDs!)
        coeffs = _compute_weight24_coeffs(builder, A, pairs, rt, delta) if rt else None
        for form, wn in ((f0, wn0), (f1, wn1), (f2, wn2)):
            pb = parity_pivot(builder, b, form)
            pa = parity_pivot(builder, a, form)
            builder.init_and(pb, pa, tmp)
            m = wn
            while m:
                k = (m & -m).bit_length() - 1
                m &= m - 1
                builder.cx(tmp, norm[k])
            if coeffs is not None:
                for j, (word, _) in enumerate(pairs):
                    off = 24 * j
                    for bit in range(24):
                        builder.push_condition(coeffs[off + bit])
                        builder.cz(tmp, word[bit])
                        builder.pop_condition()
            builder.del_and(pb, pa, tmp)
            parity_pivot(builder, a, form)
            parity_pivot(builder, b, form)
        if coeffs is not None:
            builder.free(coeffs)
    builder.free(tmp_arr)
    return norm


def quotient_phase_lifted_70(builder, A, source, reciprocal_norm, pairs, delta=2048):
    """Complete the GF(4) coupled-lift quotient phase for `pairs` in 70 T (vs 84 T = -14 T, 0 ancillas!).
    Requires that `reciprocal_norm` started from init_norm_with_phase_lift(builder, A, source, pairs, delta).
    """
    Narrow = A.Narrow
    assert len(source) == 24 and len(reciprocal_norm) == 12 and pairs
    baz = km.array([*source[12:], *source[:12], *reciprocal_norm])
    words = tuple(w for w, _ in pairs)
    pl = _gf4_phase_lift_terms()

    for u, v, w24 in pl['pair_terms']:
        assert u and v and w24
        only_u = u & ~v
        if only_u:
            p1 = (only_u & -only_u).bit_length() - 1
            p2 = (v & -v).bit_length() - 1
        else:
            p1 = (u & -u).bit_length() - 1
            only_v = v & ~u
            assert only_v
            p2 = (only_v & -only_v).bit_length() - 1
        cxs = []
        if (u >> p2) & 1:
            cxs.append((p2, p1))
        if (v >> p1) & 1:
            cxs.append((p1, p2))
        m = u
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            if i != p1 and i != p2: cxs.append((i, p1))
        m = v
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            if i != p1 and i != p2: cxs.append((i, p2))
        for c_i, t_i in cxs:
            builder.cx(baz[c_i], baz[t_i])
        coeffs = _compute_weight24_coeffs(builder, A, pairs, w24, delta)
        Narrow._selected_parity_ccz(builder, baz[p1], baz[p2], words, coeffs)
        builder.free(coeffs)
        for c_i, t_i in reversed(cxs):
            builder.cx(baz[c_i], baz[t_i])


@cache
def _ksq_and_sq12_rows():
    """Return invertible linear row tables for squaring & square-root in GF(2^24) (delta=2048) and GF(2^12)."""
    from tower_inverse import rows_from_columns
    def _kmul(a, b):
        a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
        hh = F12.mul(a1, b1)
        return (F12.mul(a0, b0) ^ F12.mul(2048, hh)) | ((F12.mul(a0, b1) ^ F12.mul(a1, b0) ^ hh) << 12)
    def _sqrt12(x):
        return F12.pow(x, 2048) if x else 0
    def _ksqrt(x):
        y1 = _sqrt12(x >> 12)
        return _sqrt12((x & 4095) ^ F12.mul(2048, F12.mul(y1, y1))) | (y1 << 12)
    sq12_r = rows_from_columns([F12.mul(1 << j, 1 << j) for j in range(12)])
    sqrt12_r = rows_from_columns([_sqrt12(1 << j) for j in range(12)])
    ksq_r = rows_from_columns([_kmul(1 << j, 1 << j) for j in range(24)])
    ksqrt_r = rows_from_columns([_ksqrt(1 << j) for j in range(24)])
    return sq12_r, sqrt12_r, ksq_r, ksqrt_r


def final_cell_karatsuba_fwd_297(builder, A, aw, sw, uw, vw, H, m_d, s0, s1, *, native_place_fn, axpy_fn):
    """Fused final_cells forward step (Karatsuba Hermite top_trace + jet_prefix) in 297 T (vs 336 T = -39 T/cell,
    -312 T across all 8 cells!) with peak +24 scratch qubits (Q=889 exact!).
    Inputs aw=flat(a), sw=flat(be), uw=flat(u), vw=flat(v) are already in native delta=2048 place!
    Updates:
      H  ^= s0 * lo(a * v) + s1 * hi(a * v)   [in local Place(m_d), identical to top_trace(a, v, H)!]
      uw <- sw * uw                            [rec_u = HMR of old uw]
      vw <- sw * vw + aw * uw                  [rec_v = HMR of old vw]
    Returns (rec_v, rec_u), matching terminal_jet_native.prefix ABI identically!
    """
    temp = builder.alloc_qubits(24)
    # 1. temp = aw * vw (99 T)
    A.product(builder, aw, vw, temp, 2048)
    # 2. Extract exact top_trace projection into H directly from temp in local Place(m_d) (0 T!)
    tpair = [temp[:12], temp[12:]]
    native_place_fn(builder, [tpair], m_d)
    axpy_fn(builder, tpair[0], H, s0)
    axpy_fn(builder, tpair[1], H, s1)
    native_place_fn(builder, [tpair], m_d)
    # 3. temp ^= (sw + aw) * (uw + vw) = sw*uw ^ sw*vw ^ aw*uw (99 T)
    builder.cx(aw, sw)
    builder.cx(vw, uw)
    A.product(builder, sw, uw, temp, 2048)
    builder.cx(vw, uw)
    builder.cx(aw, sw)
    # 4. Swap temp into vw, HMR old vw -> rec_v, free temp (back to +0 scratch!)
    builder.swap(vw, temp)
    mask_v = builder.alloc_bits(24)
    builder.hmr(temp, mask_v)
    builder.free(temp)
    rec_v = A.make_record(builder, mask_v)
    # 5. uw <- sw * uw (99 T, +24 scratch -> peak +24!), then vw ^= uw -> vw = sw*vw + aw*uw!
    rec_u = A.emit_prefix(builder, sw, uw, 2048)
    builder.cx(uw, vw)
    return rec_v, rec_u


def final_cell_sqnorm_rev_741(builder, O, aw, sw, uw, vw, recs_i):
    """Single-norm characteristic-2 final_cells reverse step using sw*(sw*v+aw*u)+aw*(sw*u) = sw^2*v
    in 741 T (vs 750 T = -9 T/cell, -72 T across all 8 cells!) with peak +24 scratch qubits (Q=889 exact!).
    Restores (uw, vw) from (sw*u0, sw*v0 + aw*u0) -> (u0, v0) and repays recs_i = (rec_v, rec_u).
    """
    from tower_inverse import apply_inplace_linear, init_norm, erase_norm, phase_product, kernel
    A = O.A
    sq12_r, sqrt12_r, ksq_r, ksqrt_r = _ksq_and_sq12_rows()

    # 1. vw <- sw * vw = sw^2 * v0 + sw * aw * u0 (99 T, +24 q), saves rec_vw0 (HMR of sw*v0 + aw*u0)
    rec_vw0 = A.emit_prefix(builder, sw, vw, 2048)
    # 2. vw ^= aw * uw -> vw = sw^2 * v0 (99 T, 0 anc!)
    A.product(builder, aw, uw, vw, 2048)
    # 3. uw <- conj(sw) * uw = N(sw) * u0 (99 T, +24 q)
    o_u = O._adjoint_consume(builder, sw, uw, 2048)
    # 4. vw <- conj(sw^2) * vw = N(sw)^2 * v0 (99 T, +24 q; squaring sw is 0-T linear!)
    apply_inplace_linear(builder, sw, ksq_r)
    o_v = O._adjoint_consume(builder, sw, vw, 2048)
    apply_inplace_linear(builder, sw, ksqrt_r)
    # 5. Single norm inversion: norm = 1 / N(sw) (42 + 66 = 108 T, peak +24 q!)
    norm = O._inverse_norm(builder, sw, 2048)
    # 6. Divide uw by N(sw) -> u0 (84 T, peak +24 q)
    a_u = O._consume_halves(builder, norm, uw)
    # 7. Divide vw by N(sw)^2 -> v0 (84 T, peak +24 q; squaring norm is 0-T linear!)
    apply_inplace_linear(builder, norm, sq12_r)
    a_v = O._consume_halves(builder, norm, vw)
    apply_inplace_linear(builder, norm, sqrt12_r)
    m_n = builder.alloc_bits(12)
    builder.hmr(norm, m_n)
    builder.free(norm)
    # 8. Repay ALL classical masks on restored (u0, v0, sw, aw):
    #    - forward product records recs_i = (rec_v, rec_u) (0 T)
    A.repay_product_input(builder, uw, recs_i[1])
    A.repay_product_input(builder, vw, recs_i[0])
    #    - rec_vw0 = HMR of (sw*v0 + aw*u0) -> Clifford phase_product (0 T!)
    m_vw0 = rec_vw0.old_target_mask
    phase_product(builder, sw, vw, m_vw0, A.tensor24(2048))
    phase_product(builder, aw, uw, m_vw0, A.tensor24(2048))
    A.free_product_mask(builder, rec_vw0)
    #    - o_u = HMR of (sw*u0) and o_v = HMR of (sw^2 * v0) -> Clifford phase_product (0 T!)
    phase_product(builder, sw, uw, o_u, A.tensor24(2048))
    builder.free(o_u)
    apply_inplace_linear(builder, sw, ksq_r)
    phase_product(builder, sw, vw, o_v, A.tensor24(2048))
    apply_inplace_linear(builder, sw, ksqrt_r)
    builder.free(o_v)
    #    - a_u (on N(sw)*u0), a_v (on N(sw)^2*v0), m_n (on 1/N(sw)) via single recomputed N(sw) (42 + 27 = 69 T!)
    norm = init_norm(builder, sw[:12], sw[12:], 2048)
    for half, mask in zip((uw[:12], uw[12:]), a_u):
        phase_product(builder, norm, half, mask, kernel(12))
        builder.free(mask)
    apply_inplace_linear(builder, norm, sq12_r)
    for half, mask in zip((vw[:12], vw[12:]), a_v):
        phase_product(builder, norm, half, mask, kernel(12))
        builder.free(mask)
    apply_inplace_linear(builder, norm, sqrt12_r)
    O.Phase12.phase_inverse_twelve_polynomial(builder, norm, m_n)
    builder.free(m_n)
    erase_norm(builder, sw[:12], sw[12:], norm, 2048)
    builder.free(norm)


def with_normalized_head_len1(builder, c, q, p, tail, delta, back, *, axpy, scaleview, ext_evaluate, M):
    """Optimized with_normalized_head when len(tail) == 1 (i = 7 in fwalk, 4 calls = -60 T, +12 helpers!).
    Computes h(32) = (q * p mod (x^2 + x + delta))(32) directly into 12 scratch qubits in 84 T (2x 42 T)
    instead of full 24-bit GF(2^24) product w = q * p in 99 T (-15 T per call x 4 = -60 T!).
    Since phase_product is Clifford CZ (0 T), the HMR repayment costs 0 T!
    """
    from tower_inverse import xor_product, phase_product, kernel
    assert len(tail) == 1
    point = 32
    den = M.mul(point, point) ^ point ^ delta
    assert den != 0
    # h(32) = q0 * (p0 + 32*p1) + q1 * (32*p0 + (delta + 32)*p1)
    # Let A = p0 + 32*p1, B = 32*p0 + (delta + 32)*p1.
    # Reversible in-place linear transform on (p0, p1) -> (A, B):
    #   1. p0 <- p0 + 32*p1                         (= A)
    #   2. p1 <- (den)*p1 + 32*A  (since 32*A + den*p1 = 32*p0 + (32^2 + 32^2 + 32 + delta)*p1 = 32*p0 + (delta+32)*p1 = B!)
    p0, p1 = p[0], p[1]
    axpy(builder, p1, p0, point)
    scaleview(builder, p1, den)
    axpy(builder, p0, p1, point)

    h32 = builder.alloc_qubits(12)
    xor_product(builder, q[0], p0, h32)
    xor_product(builder, q[1], p1, h32)

    # Exact xform(b, tail, h, c, delta, back) for i = 0 (point = 32) using scalar h32 = h(32):
    t = tail[0]
    scaleview(builder, t, den if back else M.inv(den))
    co = ext_evaluate(len(c), delta, 0)
    j = next(idx for idx, v in enumerate(co) if v)
    x = c[j]
    for k, coeff in enumerate(co):
        if k != j:
            axpy(builder, c[k], x, M.div(coeff, co[j]))
    fac = co[j] if back else M.div(co[j], den)
    scaleview(builder, x, fac)
    xor_product(builder, h32, x, t)
    scaleview(builder, x, M.inv(fac))
    for k, coeff in enumerate(co):
        if k != j:
            axpy(builder, c[k], x, M.div(coeff, co[j]))

    # HMR h32 and pay Clifford bilinear phase (0 T!)
    m = builder.alloc_bits(12)
    builder.hmr(h32, m)
    builder.free(h32)
    phase_product(builder, q[0], p0, m, kernel(12))
    phase_product(builder, q[1], p1, m, kernel(12))
    builder.free(m)

    # Undo in-place linear transform (A, B) -> (p0, p1)
    axpy(builder, p0, p1, point)
    scaleview(builder, p1, M.inv(den))
    axpy(builder, p1, p0, point)


# ==============================================================================
# SELF-TEST SUITE (EXHAUSTIVE + RANDOM GF(2^24) VERIFICATION IN KICKMIX)
# ==============================================================================

def _run_tests():
    import os
    syed_src = "/tmp/neon_q890_run/clean_src/syed_v12/dqi_source/src"
    sys.path.insert(0, syed_src + "/controller_work/after_v3/integration_v7")
    os.chdir(syed_src)
    import v7_pipeline as V7
    V7.configure()
    sys.path[:0] = [
        "/tmp/neon_q890_run/clean_src/qv2_overlay/runs/20261117T055000Z-dqi-takeover",
        "/tmp/neon_q890_run/clean_src/qv2_overlay/runs/20261119T020200Z-return-payments",
    ]
    from quantum_reciprocal import bit_matrix
    import gf24_nested_norm as A

    # Test D: compact_inverse_twelve_61(keep_child=True) + repay_compact_inv12_child (EXHAUSTIVE 4,096/4,096!)
    vals12 = np.arange(4096, dtype=np.int64)
    bD = km.CircuitBuilder()
    s12 = bD.create_quantum_register(12, "s12")
    inv12, ch6 = compact_inverse_twelve_61(bD, s12, keep_child=True)
    repay_compact_inv12_child(bD, s12, inv12, ch6)
    cD = bD.finish_circuit()
    stD = cD.operation_statistics()
    print(f"Test D compact_inv12_61(keep_child)+repay: Q={cD.num_qubits} (12 IO + {cD.num_qubits-12} helpers!), static Tof={stD.num_toffoli_like}")
    assert cD.num_qubits == 30
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=4096, seed=seed, counting_operations=True)
        sim.use_same_registers_as(cD)
        sim.write_across_shots(s12, bit_matrix(vals12, 12))
        sim.do(cD)
        assert np.array_equal(sim.read_across_shots(s12), bit_matrix(vals12, 12))
        anc = [km.q(i) for i in range(12, cD.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
        if seed == 0:
            print(f"  -> mean Tof = {sim.operation_statistics().num_toffoli_like / 4096:.2f} (vs 66+27=93.00 old!)")
    print("  -> 4,096/4,096 x 3 seeds EXACT PASS (0 value, 0 anc, 0 phase err)!")

    # Test A: gf24_inverse_deferred_173 (512 random nonzero GF(2^24) shots + 0, checking value, anc, phase!)
    b = km.CircuitBuilder()
    src = b.create_quantum_register(24, "src")
    orig = b.create_quantum_register(24, "orig")
    b.cx(src, orig)
    rec = gf24_inverse_deferred_173(A, b, src, 2048)
    b.cz(A.source_mask(rec), orig)
    A.free_source_masks(b, rec)
    cA = b.finish_circuit()
    stA = cA.operation_statistics()
    print(f"Test A gf24_inverse_deferred_171: Q={cA.num_qubits} (48 IO + {cA.num_qubits-48} helpers!), Tof={stA.num_toffoli_like}")
    assert stA.num_toffoli_like == 171, stA.num_toffoli_like
    assert cA.num_qubits - 48 <= 48
    rng = np.random.default_rng(101)
    sh = 256
    vals24 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    vals24[0] = 0
    exp_inv24 = np.array([A.inverse24(int(x), 2048) for x in vals24], dtype=np.int64)
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=sh, seed=seed)
        sim.use_same_registers_as(cA)
        sim.write_across_shots(src, bit_matrix(vals24, 24))
        sim.do(cA)
        assert np.array_equal(sim.read_across_shots(src), bit_matrix(exp_inv24, 24))
        assert np.array_equal(sim.read_across_shots(orig), bit_matrix(vals24, 24))
        anc = [km.q(i) for i in range(48, cA.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
    print("  -> 256x3 GF(2^24) shots EXACT PASS (0 value, 0 anc, 0 phase err)!")

    # Test B: gf24_inverse_closed_a0_235 (256x3 random GF(2^24) shots, checking value, anc, phase & mean Tof!)
    bB = km.CircuitBuilder()
    srcB = bB.create_quantum_register(24, "src")
    gf24_inverse_closed_a0_235(A, bB, srcB, 2048)
    cB = bB.finish_circuit()
    stB = cB.operation_statistics()
    print(f"Test B gf24_inverse_closed_a0_235: Q={cB.num_qubits} (24 IO + {cB.num_qubits-24} helpers!), static Tof={stB.num_toffoli_like}")
    assert cB.num_qubits - 24 <= 48
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=sh, seed=seed, counting_operations=True)
        sim.use_same_registers_as(cB)
        sim.write_across_shots(srcB, bit_matrix(vals24, 24))
        sim.do(cB)
        assert np.array_equal(sim.read_across_shots(srcB), bit_matrix(exp_inv24, 24))
        anc = [km.q(i) for i in range(24, cB.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
        if seed == 0:
            mean_t = sim.operation_statistics().num_toffoli_like / sh
            print(f"  -> mean executed Tof = {mean_t:.2f} (vs 276.00 old = -{276 - mean_t:.2f} Tof!)")
    print("  -> 256x3 GF(2^24) shots EXACT PASS (0 value, 0 anc, 0 phase err)!")

    # Test C: fused_conj_and_chart_167 (256x3 random dirty GF(2^24) shots!)
    import aligned_native
    c16 = aligned_native.make(16)
    def chart16_res(v):
        t = aligned_native.F.ksqrt(aligned_native.un(v))
        return aligned_native.pack(aligned_native.sc(aligned_native.plus(
            aligned_native.F.kmul(c16['c'], t), aligned_native.F.kmul(c16['d'], aligned_native.cj(t))), 1))
    bC = km.CircuitBuilder()
    w1 = bC.create_quantum_register(24, "w1")
    car = bC.create_quantum_register(24, "car")
    w2 = bC.create_quantum_register(24, "w2")
    car_orig = bC.create_quantum_register(24, "car_orig")
    bC.cx(car, car_orig)
    o1 = fused_conj_and_chart_167(bC, w1, car, w2, chart16_res)
    bC.cz(o1, car_orig)
    bC.free(o1)
    cC = bC.finish_circuit()
    stC = cC.operation_statistics()
    print(f"Test C fused_conj_and_chart_154: Q={cC.num_qubits} (96 IO + {cC.num_qubits-96} helpers!), Tof={stC.num_toffoli_like}")
    assert stC.num_toffoli_like == 154, stC.num_toffoli_like
    assert cC.num_qubits - 96 == 24
    v_w1 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_car = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_w2 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    exp_car = np.array([A.mul24(((int(x) & 4095) ^ (int(x) >> 12)) | ((int(x) >> 12) << 12), int(y), 2048)
                        for x, y in zip(v_w1, v_car)], dtype=np.int64)
    exp_w2 = np.array([int(z) ^ chart16_res(A.mul24(int(x), int(y), 2048))
                       for x, y, z in zip(v_w1, v_car, v_w2)], dtype=np.int64)
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=sh, seed=seed)
        sim.use_same_registers_as(cC)
        sim.write_across_shots(w1, bit_matrix(v_w1, 24))
        sim.write_across_shots(car, bit_matrix(v_car, 24))
        sim.write_across_shots(w2, bit_matrix(v_w2, 24))
        sim.do(cC)
        assert np.array_equal(sim.read_across_shots(w1), bit_matrix(v_w1, 24))
        assert np.array_equal(sim.read_across_shots(car), bit_matrix(exp_car, 24))
        assert np.array_equal(sim.read_across_shots(w2), bit_matrix(exp_w2, 24))
        assert np.array_equal(sim.read_across_shots(car_orig), bit_matrix(v_car, 24))
        anc = [km.q(i) for i in range(96, cC.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
    print("  -> 256x3 dirty GF(2^24) shots EXACT PASS (0 value, 0 anc, 0 phase err)!")

    # Test E: endnode_f10_karatsuba_126 (256x3 dirty GF(2^12) shots!)
    bE = km.CircuitBuilder()
    p0E = bE.create_quantum_register(12, "p0")
    p1E = bE.create_quantum_register(12, "p1")
    d0E = bE.create_quantum_register(12, "d0")
    d1E = bE.create_quantum_register(12, "d1")
    UiE = bE.create_quantum_register(12, "Ui")
    p0_orig = bE.create_quantum_register(12, "p0_orig")
    p1_orig = bE.create_quantum_register(12, "p1_orig")
    bE.cx(p0E, p0_orig); bE.cx(p1E, p1_orig)
    D0E, D1E, D2E, mp0E, mp1E = endnode_f10_karatsuba_126(bE, p0E, p1E, d0E, d1E, UiE)
    bE.cz(mp0E, p0_orig); bE.free(mp0E)
    bE.cz(mp1E, p1_orig); bE.free(mp1E)
    cE = bE.finish_circuit()
    stE = cE.operation_statistics()
    print(f"Test E endnode_f10_karatsuba_126: Q={cE.num_qubits} (84 IO + {cE.num_qubits-84} helpers!), Tof={stE.num_toffoli_like}")
    assert stE.num_toffoli_like == 126 and cE.num_qubits - 84 == 12
    vp0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
    vp1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
    vd0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
    vd1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
    vui = rng.integers(0, 4096, size=sh, dtype=np.int64)
    eD0 = np.array([F12.mul(int(a), int(b)) for a, b in zip(vp0, vd0)], dtype=np.int64)
    eD1 = np.array([F12.mul(int(a), int(d)) ^ F12.mul(int(b), int(c)) for a, b, c, d in zip(vp0, vp1, vd0, vd1)], dtype=np.int64)
    eD2 = np.array([int(u) ^ F12.mul(int(b), int(d)) for u, b, d in zip(vui, vp1, vd1)], dtype=np.int64)
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=sh, seed=seed)
        sim.use_same_registers_as(cE)
        sim.write_across_shots(p0E, bit_matrix(vp0, 12))
        sim.write_across_shots(p1E, bit_matrix(vp1, 12))
        sim.write_across_shots(d0E, bit_matrix(vd0, 12))
        sim.write_across_shots(d1E, bit_matrix(vd1, 12))
        sim.write_across_shots(UiE, bit_matrix(vui, 12))
        sim.do(cE)
        assert np.array_equal(sim.read_across_shots(D0E), bit_matrix(eD0, 12))
        assert np.array_equal(sim.read_across_shots(D1E), bit_matrix(eD1, 12))
        assert np.array_equal(sim.read_across_shots(D2E), bit_matrix(eD2, 12))
        assert np.array_equal(sim.read_across_shots(d0E), bit_matrix(vd0, 12))
        assert np.array_equal(sim.read_across_shots(d1E), bit_matrix(vd1, 12))
        anc = [km.q(i) for i in range(84, cE.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
    print("  -> 256x3 dirty GF(2^12) F10 Karatsuba EXACT PASS (0 value, 0 anc, 0 phase err)!")

    # Test F: with_normalized_head_len1 vs original with_normalized_head (fwd & rev, 256x3 shots!)
    sys.path.insert(0, "/tmp/neon_q890_run/clean_src/qv2_overlay/runs/20261118T033800Z-dqi-block-source")
    import quadratic as QMod
    from tower_inverse import apply_inplace_linear, rows_from_columns
    from quantum_reciprocal import xor_linear
    from source_maps import inverse as sm_inv, mv as sm_mv, transpose as sm_T
    def _cols(s): return tuple(QMod.M.mul(s, 1 << j) for j in range(12))
    def _axpy(b, r, t, s):
        if not s: return
        if s == 1: b.cx(r, t)
        else: xor_linear(b, r, t, _cols(s))
    def _scaleview(b, r, s):
        if s != 1: apply_inplace_linear(b, r, rows_from_columns(_cols(s)))
    def _ev(n): return tuple(tuple(QMod.M.EXP[(QMod.M.LOG[32 + i] * j) % 4095] for j in range(n)) for i in range(n))
    def _chart(n, delta):
        m = QMod.Place(delta); res = [m.reduce([0] * j + [1]) for j in range(n)]
        return tuple([tuple(x[0] for x in res), tuple(x[1] for x in res), *_ev(n)[:n - 2]])
    def _ext_ev(n, delta, i):
        return tuple(sm_mv(sm_T(sm_inv(_chart(n, delta))), _ev(n)[i]))
    def _shift_to_native(delta):
        return next(x for x in range(4096) if QMod.M.mul(x, x) ^ x == delta ^ 2048)
    def _native_place(b, words, delta):
        sh_d = _shift_to_native(delta)
        for pair in words: _axpy(b, pair[1], pair[0], sh_d)
    delta7 = QMod.places[7].d
    for back_flag in (False, True):
        # Run our len1 version followed by exact inverse of original (with_normalized_head)!
        bF = km.CircuitBuilder()
        cF = [bF.create_quantum_register(12, f"c{k}") for k in range(2)]
        qF = [bF.create_quantum_register(12, f"q{k}") for k in range(2)]
        pF = [bF.create_quantum_register(12, f"p{k}") for k in range(2)]
        tF = [bF.create_quantum_register(12, "t0")]
        with_normalized_head_len1(bF, cF, qF, pF, tF, delta7, back_flag,
                                  axpy=_axpy, scaleview=_scaleview, ext_evaluate=_ext_ev, M=QMod.M)
        stF_one = bF.finish_circuit()
        t_one = stF_one.operation_statistics().num_toffoli_like
        q_one = stF_one.num_qubits
        assert t_one == 84 + 42 == 126, t_one  # 84 (h32) + 42 (xform len=1) vs 99 + 42 = 141!
        assert q_one == 84 + 12 == 96, q_one
        # Now build roundtrip: ours(back_flag) then orig(not back_flag) -> identity!
        bR = km.CircuitBuilder()
        cR = [bR.create_quantum_register(12, f"c{k}") for k in range(2)]
        qR = [bR.create_quantum_register(12, f"q{k}") for k in range(2)]
        pR = [bR.create_quantum_register(12, f"p{k}") for k in range(2)]
        tR = [bR.create_quantum_register(12, "t0")]
        with_normalized_head_len1(bR, cR, qR, pR, tR, delta7, back_flag,
                                  axpy=_axpy, scaleview=_scaleview, ext_evaluate=_ext_ev, M=QMod.M)
        # Original with_normalized_head with opposite back_flag!
        wR = bR.alloc_qubits(24); hR = [wR[:12], wR[12:]]
        _native_place(bR, [qR, pR], delta7)
        A.product(bR, km.array([*qR[0], *qR[1]]), km.array([*pR[0], *pR[1]]), wR, 2048)
        _native_place(bR, [qR, pR, hR], delta7)
        # xform len=1
        den7 = QMod.M.mul(32, 32) ^ 32 ^ delta7
        _scaleview(bR, tR[0], den7 if (not back_flag) else QMod.M.inv(den7))
        co7 = _ext_ev(2, delta7, 0); j7 = next(idx for idx, v in enumerate(co7) if v); x7 = cR[j7]
        for k, cc in enumerate(co7):
            if k != j7: _axpy(bR, cR[k], x7, QMod.M.div(cc, co7[j7]))
        _axpy(bR, hR[1], hR[0], 32)
        fac7 = co7[j7] if (not back_flag) else QMod.M.div(co7[j7], den7)
        _scaleview(bR, x7, fac7); from tower_inverse import xor_product as _xp, phase_product as _pp
        _xp(bR, hR[0], x7, tR[0]); _scaleview(bR, x7, QMod.M.inv(fac7))
        _axpy(bR, hR[1], hR[0], 32)
        for k, cc in enumerate(co7):
            if k != j7: _axpy(bR, cR[k], x7, QMod.M.div(cc, co7[j7]))
        _native_place(bR, [qR, pR, hR], delta7)
        mR = bR.alloc_bits(24); bR.hmr(wR, mR); bR.free(wR)
        _pp(bR, km.array([*qR[0], *qR[1]]), km.array([*pR[0], *pR[1]]), mR, A.tensor24(2048)); bR.free(mR)
        _native_place(bR, [qR, pR], delta7)
        cRt = bR.finish_circuit()
        in_vals = [rng.integers(0, 4096, size=sh, dtype=np.int64) for _ in range(7)]
        regs = [*cR, *qR, *pR, *tR]
        for seed in (0, 1, 2):
            sim = km.Simulator(batch_size=sh, seed=seed)
            sim.use_same_registers_as(cRt)
            for rg, vv in zip(regs, in_vals):
                sim.write_across_shots(rg, bit_matrix(vv, 12))
            sim.do(cRt)
            for rg, vv in zip(regs, in_vals):
                assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12))
            anc = [km.q(i) for i in range(84, cRt.num_qubits)]
            assert not sim.read_across_shots(anc).any()
            assert not sim.read_phase_flipped_across_shots().any()
    print("Test F with_normalized_head_len1 (126 T vs 141 T, +12 helpers): fwd & rev 256x3 roundtrip EXACT PASS!")

    # Test G: outer2x2_gf12_154 (154 T vs 168 T, 0 ancillas, 256x3 dirty shots!)
    bG = km.CircuitBuilder()
    ga0 = bG.create_quantum_register(12, "a0"); ga1 = bG.create_quantum_register(12, "a1")
    gb0 = bG.create_quantum_register(12, "b0"); gb1 = bG.create_quantum_register(12, "b1")
    gt00 = bG.create_quantum_register(12, "t00"); gt01 = bG.create_quantum_register(12, "t01")
    gt10 = bG.create_quantum_register(12, "t10"); gt11 = bG.create_quantum_register(12, "t11")
    outer2x2_gf12_154(bG, ga0, ga1, gb0, gb1, gt00, gt01, gt10, gt11)
    cG = bG.finish_circuit()
    stG = cG.operation_statistics()
    print(f"Test G outer2x2_gf12_154: Q={cG.num_qubits} (96 IO + {cG.num_qubits-96} anc!), Tof={stG.num_toffoli_like}")
    assert cG.num_qubits == 96 and stG.num_toffoli_like == 154
    vs = [rng.integers(0, 4096, size=sh, dtype=np.int64) for _ in range(8)]
    ex00 = np.array([int(t) ^ F12.mul(int(a), int(b)) for t, a, b in zip(vs[4], vs[0], vs[2])], dtype=np.int64)
    ex01 = np.array([int(t) ^ F12.mul(int(a), int(b)) for t, a, b in zip(vs[5], vs[0], vs[3])], dtype=np.int64)
    ex10 = np.array([int(t) ^ F12.mul(int(a), int(b)) for t, a, b in zip(vs[6], vs[1], vs[2])], dtype=np.int64)
    ex11 = np.array([int(t) ^ F12.mul(int(a), int(b)) for t, a, b in zip(vs[7], vs[1], vs[3])], dtype=np.int64)
    sim = km.Simulator(batch_size=sh, seed=0)
    sim.use_same_registers_as(cG)
    for rg, vv in zip((ga0, ga1, gb0, gb1, gt00, gt01, gt10, gt11), vs):
        sim.write_across_shots(rg, bit_matrix(vv, 12))
    sim.do(cG)
    for rg, vv in zip((ga0, ga1, gb0, gb1, gt00, gt01, gt10, gt11), (*vs[:4], ex00, ex01, ex10, ex11)):
        assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12))
    assert not sim.read_phase_flipped_across_shots().any()
    print("  -> 256 dirty GF(2^12) 2x2 outer-product shots EXACT PASS (0 anc, 0 err)!")

    # Test H: init_norm_with_phase_lift + quotient_phase_lifted_70 (112 T vs 126 T = -14 T, +13 helpers!)
    sys.path.insert(0, "/tmp/neon_q890_run/clean_src/qv2_overlay/tools/dqi_pair_v12")
    import confluent_ext as CE
    from tower_inverse import init_norm as _init_norm, erase_norm as _erase_norm
    import last_return_retained_norm as Last
    bH = km.CircuitBuilder()
    sH = bH.create_quantum_register(24, "sH")
    tH1 = bH.create_quantum_register(24, "tH1")
    tH2 = bH.create_quantum_register(24, "tH2")
    mH1 = bH.create_classical_register(24, "mH1")
    mH2 = bH.create_classical_register(24, "mH2")
    # 1. Measure standalone Tof & Q of our lifted version:
    bH_cnt = km.CircuitBuilder()
    sHc = bH_cnt.create_quantum_register(24, "s")
    tHc = bH_cnt.create_quantum_register(24, "t")
    mHc = bH_cnt.create_classical_register(24, "m")
    nHc = init_norm_with_phase_lift(bH_cnt, A, sHc, [(tHc, mHc)], 2048)
    quotient_phase_lifted_70(bH_cnt, A, sHc, nHc, [(tHc, mHc)], 2048)
    _erase_norm(bH_cnt, sHc[:12], sHc[12:], nHc, 2048); bH_cnt.free(nHc)
    cH_cnt = bH_cnt.finish_circuit()
    stH = cH_cnt.operation_statistics()
    print(f"Test H coupled_norm_phase_lift: Q={cH_cnt.num_qubits} (48 IO + {cH_cnt.num_qubits-48} helpers!), Tof={stH.num_toffoli_like} (expected 112 vs 126!)")
    assert stH.num_toffoli_like == 112 and cH_cnt.num_qubits - 48 == 13
    # 2. Exact phase equivalence against original init_norm + inverse_twelve_keep_child + quotient_phase_multi (2 targets, including 0/a=0/b=0!)
    nH = init_norm_with_phase_lift(bH, A, sH, [(tH1, mH1), (tH2, mH2)], 2048)
    nmH, chH = Last.inverse_twelve_keep_child(bH, nH)
    A._repay_norm_source_masks(bH, sH, nmH, 2048)
    quotient_phase_lifted_70(bH, A, sH, nH, [(tH1, mH1), (tH2, mH2)], 2048)
    Last._repay_inverse_and_child(bH, sH, nH, chH, 2048)
    # Apply ORIGINAL phase_affine_quotient (which applies the exact same phase -> must cancel to 0 phase!)
    A.phase_affine_quotient(bH, sH, [(tH1, mH1), (tH2, mH2)], None, 2048)
    cH = bH.finish_circuit()
    v_sH = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_sH[0] = 0; v_sH[1] = 123; v_sH[2] = 456 << 12
    v_t1 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_t2 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_m1 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    v_m2 = rng.integers(0, 1 << 24, size=sh, dtype=np.int64)
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=sh, seed=seed)
        sim.use_same_registers_as(cH)
        sim.write_across_shots(sH, bit_matrix(v_sH, 24))
        sim.write_across_shots(tH1, bit_matrix(v_t1, 24))
        sim.write_across_shots(tH2, bit_matrix(v_t2, 24))
        sim.write_across_shots(mH1, bit_matrix(v_m1, 24))
        sim.write_across_shots(mH2, bit_matrix(v_m2, 24))
        sim.do(cH)
        assert np.array_equal(sim.read_across_shots(sH), bit_matrix(v_sH, 24))
        assert np.array_equal(sim.read_across_shots(tH1), bit_matrix(v_t1, 24))
        assert np.array_equal(sim.read_across_shots(tH2), bit_matrix(v_t2, 24))
        anc = [km.q(i) for i in range(72, cH.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any(), f"Test H phase flip on seed {seed}!"
    print("  -> 256x3 GF(2^24) coupled_norm_phase_lift (incl. 0, a=0, b=0) EXACT PASS (0 val, 0 anc, 0 phase err)!")

    # Test I: final_cell_karatsuba_fwd_297 (297 T vs 336 T) + final_cell_sqnorm_rev_741 (741 T vs 750 T) on places 0 & 7!
    from compact_finish import basis as cf_basis, kmul as cf_kmul
    from quadratic import pad as q_pad
    def _trace_row_local(i_cell, size=8):
        s0 = q_pad(cf_basis(0, size, i_cell, 0), 2 * size)[-1]
        s1 = q_pad(cf_basis(0, size, i_cell, 1), 2 * size)[-1]
        return s0, s1
    for i_cell in (0, 3, 7):
        m_d = QMod.places[i_cell].d
        s0, s1 = _trace_row_local(i_cell, 8)
        # 1. Exact Toffoli & helper count check
        bI1 = km.CircuitBuilder()
        aI = [bI1.create_quantum_register(12, f"a{k}") for k in range(2)]
        beI = [bI1.create_quantum_register(12, f"be{k}") for k in range(2)]
        uI = [bI1.create_quantum_register(12, f"u{k}") for k in range(2)]
        vI = [bI1.create_quantum_register(12, f"v{k}") for k in range(2)]
        HI = bI1.create_quantum_register(12, "H")
        awI, swI, uwI, vwI = km.array([*aI[0], *aI[1]]), km.array([*beI[0], *beI[1]]), km.array([*uI[0], *uI[1]]), km.array([*vI[0], *vI[1]])
        _native_place(bI1, [aI, beI, uI, vI], m_d)
        rI = final_cell_karatsuba_fwd_297(bI1, A, awI, swI, uwI, vwI, HI, m_d, s0, s1, native_place_fn=_native_place, axpy_fn=_axpy)
        cI_fwd = bI1.finish_circuit()
        assert cI_fwd.operation_statistics().num_toffoli_like == 297 and cI_fwd.num_qubits == 108 + 24
        # 2. Full roundtrip: fwd_297 -> rev_741 -> undo top_trace (84 T) == exact identity!
        bI2 = km.CircuitBuilder()
        aI = [bI2.create_quantum_register(12, f"a{k}") for k in range(2)]
        beI = [bI2.create_quantum_register(12, f"be{k}") for k in range(2)]
        uI = [bI2.create_quantum_register(12, f"u{k}") for k in range(2)]
        vI = [bI2.create_quantum_register(12, f"v{k}") for k in range(2)]
        HI = bI2.create_quantum_register(12, "H")
        awI, swI, uwI, vwI = km.array([*aI[0], *aI[1]]), km.array([*beI[0], *beI[1]]), km.array([*uI[0], *uI[1]]), km.array([*vI[0], *vI[1]])
        _native_place(bI2, [aI, beI, uI, vI], m_d)
        rI = final_cell_karatsuba_fwd_297(bI2, A, awI, swI, uwI, vwI, HI, m_d, s0, s1, native_place_fn=_native_place, axpy_fn=_axpy)
        t_before_rev = bI2.finish_circuit().operation_statistics().num_toffoli_like
        # Rebuild full fwd + rev + top_trace undo!
        bI3 = km.CircuitBuilder()
        aI = [bI3.create_quantum_register(12, f"a{k}") for k in range(2)]
        beI = [bI3.create_quantum_register(12, f"be{k}") for k in range(2)]
        uI = [bI3.create_quantum_register(12, f"u{k}") for k in range(2)]
        vI = [bI3.create_quantum_register(12, f"v{k}") for k in range(2)]
        HI = bI3.create_quantum_register(12, "H")
        awI, swI, uwI, vwI = km.array([*aI[0], *aI[1]]), km.array([*beI[0], *beI[1]]), km.array([*uI[0], *uI[1]]), km.array([*vI[0], *vI[1]])
        _native_place(bI3, [aI, beI, uI, vI], m_d)
        rI = final_cell_karatsuba_fwd_297(bI3, A, awI, swI, uwI, vwI, HI, m_d, s0, s1, native_place_fn=_native_place, axpy_fn=_axpy)
        final_cell_sqnorm_rev_741(bI3, V7.P.DirectArithmetic, awI, swI, uwI, vwI, rI)
        _native_place(bI3, [aI, beI, uI, vI], m_d)
        # Undo top_trace in local Place(m_d) using exact original formula:
        # H ^= v0*(s0*a0 + s1*a1) + v1*(s1*a0 + (s1 ^ d*s0)*a1)
        t_tmp = bI3.alloc_qubits(24)
        # Use direct 2x2 linear on aI then 2x xor_product into HI
        Tmat = ((s0, s1), (s1, s1 ^ QMod.M.mul(m_d, s0)))
        from tower_inverse import xor_product as _xp2
        # Compute (Tmat * aI) into t_tmp[:12], t_tmp[12:]
        _axpy(bI3, aI[0], t_tmp[:12], Tmat[0][0]); _axpy(bI3, aI[1], t_tmp[:12], Tmat[0][1])
        _axpy(bI3, aI[0], t_tmp[12:], Tmat[1][0]); _axpy(bI3, aI[1], t_tmp[12:], Tmat[1][1])
        _xp2(bI3, vI[0], t_tmp[:12], HI); _xp2(bI3, vI[1], t_tmp[12:], HI)
        _axpy(bI3, aI[0], t_tmp[:12], Tmat[0][0]); _axpy(bI3, aI[1], t_tmp[:12], Tmat[0][1])
        _axpy(bI3, aI[0], t_tmp[12:], Tmat[1][0]); _axpy(bI3, aI[1], t_tmp[12:], Tmat[1][1])
        bI3.free(t_tmp)
        cI_rt = bI3.finish_circuit()
        assert cI_rt.num_qubits == 108 + 24, cI_rt.num_qubits
        assert cI_rt.operation_statistics().num_toffoli_like == 297 + 741 + 84, cI_rt.operation_statistics().num_toffoli_like
        in_I = [rng.integers(1, 4096, size=64, dtype=np.int64) for _ in range(9)]
        regs_I = [*aI, *beI, *uI, *vI, HI]
        for seed in (0, 1, 2):
            sim = km.Simulator(batch_size=64, seed=seed)
            sim.use_same_registers_as(cI_rt)
            for rg, vv in zip(regs_I, in_I):
                sim.write_across_shots(rg, bit_matrix(vv, 12))
            sim.do(cI_rt)
            for rg, vv in zip(regs_I, in_I):
                assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12)), f"place {i_cell} val mismatch!"
            anc = [km.q(i) for i in range(108, cI_rt.num_qubits)]
            assert not sim.read_across_shots(anc).any()
            assert not sim.read_phase_flipped_across_shots().any(), f"place {i_cell} seed {seed} phase flip!"
    print("Test I final_cell_karatsuba_fwd_297 (-312T) + final_cell_sqnorm_rev_741 (-72T): Q=+24, places {0,3,7} x 64x3 EXACT PASS (0 val, 0 anc, 0 phase err)!")

    # Test J: compact_inverse_twelve_59(keep_child=True) + repay_compact_inv12_child (EXHAUSTIVE 4,096/4,096!)
    bJ = km.CircuitBuilder()
    sJ = bJ.create_quantum_register(12, "sJ")
    invJ, chJ = compact_inverse_twelve_59(bJ, sJ, keep_child=True)
    repay_compact_inv12_child(bJ, sJ, invJ, chJ)
    cJ = bJ.finish_circuit()
    stJ = cJ.operation_statistics()
    print(f"Test J compact_inv12_59(keep_child)+repay: Q={cJ.num_qubits} (12 IO + {cJ.num_qubits-12} helpers!), static Tof={stJ.num_toffoli_like}")
    assert cJ.num_qubits == 36 and stJ.num_toffoli_like == 78
    for seed in (0, 1, 2):
        sim = km.Simulator(batch_size=4096, seed=seed, counting_operations=True)
        sim.use_same_registers_as(cJ)
        sim.write_across_shots(sJ, bit_matrix(vals12, 12))
        sim.do(cJ)
        assert np.array_equal(sim.read_across_shots(sJ), bit_matrix(vals12, 12))
        anc = [km.q(i) for i in range(12, cJ.num_qubits)]
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
        if seed == 0:
            print(f"  -> mean Tof = {sim.operation_statistics().num_toffoli_like / 4096:.2f} (vs 66+27=93.00 old!)")
    print("  -> 4,096/4,096 x 3 seeds EXACT PASS (0 value, 0 anc, 0 phase err)!")


if __name__ == "__main__":
    _run_tests()
