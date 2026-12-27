# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source zero-extra-qubit (Q = 889) algebraic & adaptive kernels for VQCC DQI.

Attribution & Lineage (all Apache-2.0):
  - Base DQI decoder architecture: Syed Asad Ali (v12 DQI decoder), Matt Liston / Acceleratorer
    (`qv2_m4` & `pro_q2_897` `inverse6_init19` in `exp/inverse19_joint/kernel.py`).
  - Zero-HMR M-basis 5-AND GF(4) shared-norm lift & 14-place GF(4) pair70_multi_scalar:
    Cross-pollinated from Arena DQI #5 (`dqi_neon_clean_q890/kernels/neon_kernels.py`, Apache-2.0).
  - Compact DFS-tree adaptive 1-DoF classical gauge selector (`adaptive_gauge_dfs`):
    Extends Syed Asad Ali's `adaptive_gauge64.py` (`LABEL_BITS = 6 -> 8/9`) with nested
    `push_condition` DFS counting (0 decoder bits, 0 work bits, 0 extra qubits, 0 static quantum T,
    ~200x fewer executed classical ops per shot).
"""
from functools import cache
from pathlib import Path
import json
import sys
import kickmix as km

F3 = km.GF2Field(3)
F6 = km.GF2Field(6)
F12 = km.GF2Field(12)


# ==============================================================================
# 1. GF(2)/GF(4) LINEAR ALGEBRA & GROUP LIFT TABLES
# ==============================================================================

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
    basis, piv = [], {}
    for c in cols:
        x = c
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                basis.append(c)
                break
            x ^= piv[p]
    assert len(basis) == len(cols)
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
            assert y == 0
    assert len(piv) == num_vars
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
            assert only_v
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


def _build_gf4_group_lift(deg, ev_forms, W):
    from tower_inverse import rows_from_columns
    from field_tensor import invert_binary_columns, apply_linear
    K = len(ev_forms)
    raw_to_target, pair_terms, cancel_terms = [], [], []
    lin_a_cols, lin_b_cols = [0] * deg, [0] * deg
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

    basis_cols, piv_rows = [], {}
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

    return dict(
        deg=deg, K=K, raw_rank=r,
        ev_forms=tuple(ev_forms),
        W=tuple(W),
        norm_terms_r=tuple(norm_terms_r),
        pair_terms=tuple(pair_terms),
        cancel_terms=tuple(cancel_terms),
        M_rows=rows_from_columns(M_full_cols),
        lin_a_cols=tuple(lin_a_cols),
        lin_b_cols=tuple(lin_b_cols),
    )


@cache
def gf64_lift_data():
    """5-place GF(4) lift of GF(2^6): 15-AND norm+raw5, 25-AND pair25, zero-HMR M-basis."""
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
    return _build_gf4_group_lift(6, ev_forms, W)


@cache
def gf4096_lift_data():
    """14-place GF(4) lift of GF(2^12): 5 P^1(GF(4)) + 3 deg-2 Karatsuba -> pair70 + cancel28."""
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for _ in range(6):
            bcols.append(tp)
            bcols.append(F12.mul(w, tp))
            tp = F12.mul(tp, cand)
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

    irred_quads = []
    for q1 in range(4):
        for q0 in range(1, 4):
            if not any((_gf4_mul(r, r) ^ _gf4_mul(q1, r) ^ q0) == 0 for r in range(4)):
                irred_quads.append((q0, q1))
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
            if val & 1:
                f0 |= 1 << bit
            if val >> 1:
                f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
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
    return _build_gf4_group_lift(12, ev_forms, W)


# ==============================================================================
# 2. ZERO-ANCILLA PAIR70 MULTI-SCALAR KERNEL (-420 T IN FINISH_MAP BORDER!)
# ==============================================================================

def pair70_multi_scalar(builder, d1, d2, items):
    """Apply t1_k ^= d1 * g_k and t2_k ^= d2 * g_k for all (g_k, t1_k, t2_k) in items.
    Cost: 70*M + 28 Toffolis (vs 84*M), ZERO ancilla qubits! Saves 14*M - 28 for M >= 3.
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
            if i != p1:
                cxs.append((i, p1))
        m = v
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            if i != p2:
                cxs.append((i, p2))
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


# ==============================================================================
# 2B. ZERO-ANCILLA 154-T GF(2^12) 2x2 OUTER PRODUCT (14 GF(4) PLACES x 11-T LEAF)
#     Cross-pollinated from Arena DQI #4 (gf2_rank_forge_neon/wave2_multiout, Apache-2.0):
#     (a, b) x (x, y) -> (a*x, a*y, b*x, b*y) in 154 CCX (38.50 T/mul vs 168 T, -14 T/call, 0 anc!)
# ==============================================================================

OUTER2X2_GF4_11 = (
    (0xC, 0x4, 0x71), (0x7, 0x1, 0x38), (0x4, 0x8, 0x88), (0xA, 0xE, 0x16),
    (0x8, 0xC, 0xD6), (0x5, 0x9, 0x08), (0x9, 0x2, 0x06), (0xF, 0x7, 0x31),
    (0xE, 0x3, 0x11), (0x2, 0xD, 0x1A), (0x3, 0x6, 0x35),
)


@cache
def outer2x2_gf12_terms():
    """Lift the verified 11-T GF(4) 2x2 outer-product leaf across our 14-place GF(4) lift of GF(2^12).
    Produces 14 * 11 = 154 bilinear triples (U_24, V_24, W_48) computing:
      out[0..11]  ^= a * x
      out[12..23] ^= a * y
      out[24..35] ^= b * x
      out[36..47] ^= b * y
    """
    # Exhaustively self-verify the 11-T GF(4) leaf on all 256 inputs (a,b,x,y) in GF(4)^4
    for a in range(4):
        for b in range(4):
            for x in range(4):
                for y in range(4):
                    ab = a | (b << 2)
                    xy = x | (y << 2)
                    got = 0
                    for lu, rv, wt in OUTER2X2_GF4_11:
                        if ((lu & ab).bit_count() & 1) and ((rv & xy).bit_count() & 1):
                            got ^= wt
                    exp = _gf4_mul(a, x) | (_gf4_mul(a, y) << 2) | (_gf4_mul(b, x) << 4) | (_gf4_mul(b, y) << 6)
                    assert got == exp
    ld = gf4096_lift_data()
    ev_forms, W = ld['ev_forms'], ld['W']
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        in_rows = (f0, f1, f0 << 12, f1 << 12)
        out_imgs = (w0, w1, w0 << 12, w1 << 12, w0 << 24, w1 << 24, w0 << 36, w1 << 36)
        for lu, rv, wt in OUTER2X2_GF4_11:
            U = V = O = 0
            for k in range(4):
                if (lu >> k) & 1:
                    U ^= in_rows[k]
                if (rv >> k) & 1:
                    V ^= in_rows[k]
            for k in range(8):
                if (wt >> k) & 1:
                    O ^= out_imgs[k]
            if U and V and O:
                terms.append((U, V, O))
    assert len(terms) == 154
    return tuple(terms)


def outer2x2_gf12_154(builder, a, b, x, y, t_ax, t_ay, t_bx, t_by):
    """Dirty-target zero-ancilla 2x2 GF(2^12) outer product in 154 CCX (vs 168 CCX, -14 T, 0 ancillas!):
      t_ax ^= a*x,  t_ay ^= a*y,  t_bx ^= b*x,  t_by ^= b*y
    All 8 12-qubit registers must be pairwise disjoint.
    """
    left = km.array([*a, *b])
    right = km.array([*x, *y])
    out = km.array([*t_ax, *t_ay, *t_bx, *t_by])
    for U, V, O in outer2x2_gf12_terms():
        p1 = (U & -U).bit_length() - 1
        p2 = (V & -V).bit_length() - 1
        pv = (O & -O).bit_length() - 1
        cxs_l = []
        m = U ^ (1 << p1)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            cxs_l.append((i, p1))
        cxs_r = []
        m = V ^ (1 << p2)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            cxs_r.append((i, p2))
        cxs_o = []
        m = O ^ (1 << pv)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1
            cxs_o.append((pv, i))
        for c, t in cxs_l:
            builder.cx(left[c], left[t])
        for c, t in cxs_r:
            builder.cx(right[c], right[t])
        for c, t in cxs_o:
            builder.cx(out[c], out[t])
        builder.ccx(left[p1], right[p2], out[pv])
        for c, t in reversed(cxs_o):
            builder.cx(out[c], out[t])
        for c, t in reversed(cxs_r):
            builder.cx(right[c], right[t])
        for c, t in reversed(cxs_l):
            builder.cx(left[c], left[t])


# ==============================================================================
# 3. COMPACT GF(2^12) RECIPROCALS: 61-T (18 HELPERS) & 59-T (24 HELPERS)
# ==============================================================================

def compact_inverse_twelve_61(builder, source, zero_flag=None):
    """Source-preserving GF(2^12) reciprocal: 61 T, ONLY 18 peak helpers (vs ci22: 65 T / 22 helpers)."""
    assert zero_flag is None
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 15 T

    child_masks = NNI.inverse_six_deferred(builder, child)     # 21 T, 6 helpers -> peak 17 helpers
    NNI.repay_norm_entry(builder, left, right, info['delta'], child_masks)

    t_hi = builder.alloc_qubits(12 - r)                        # peak 6 + 12 = 18 helpers
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 T

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    erase_norm_original_basis(builder, target, child)
    builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return target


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


def compact_inverse_twelve_59(builder, source, zero_flag=None):
    """Source-preserving GF(2^12) reciprocal: 59 T, 24 peak helpers (fits entryQ <= 865 -> Q <= 889!).
    Uses 15-T norm+raw5 + 19-T inverse6_init19 (13 helpers -> peak 6+5+13 = 24) + 25-T pair25!
    """
    assert zero_flag is None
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

    # Compute inv_child = inv0(child) preserving child (19 T, 13 helpers beyond child -> peak 11+13 = 24!)
    inv_child = km.array(inv6_19(builder, child))
    # Immediately erase child against unchanged (left, right) at 0 T!
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)

    t_hi = builder.alloc_qubits(12 - r)                        # live: 6 + 12 = 18 helpers
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *inv_child]), target, ld['pair_terms'])  # 25 T

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    erase_norm_original_basis(builder, target, inv_child)
    builder.free(inv_child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return target


# ==============================================================================
# 4. COMPACT DFS-TREE ADAPTIVE 1-DoF CLASSICAL GAUGE (256 / 512 CANDIDATES, 0 Q!)
# ==============================================================================

def _inc_counter4(b, c):
    """Exact mod-16 increment of 4-bit classical counter c[0..3] under current condition stack (10 ops)."""
    b.push_condition(c[0])
    b.push_condition(c[1])
    b.push_condition(c[2])
    b.x(c[3])
    b.pop_condition()
    b.x(c[2])
    b.pop_condition()
    b.x(c[1])
    b.pop_condition()
    b.x(c[0])


def _replace_if_larger4(b, counter, best, label, candidate, comp, label_bits):
    """If 4-bit counter > 4-bit best, set best <- counter and label <- candidate."""
    equal, greater, different = comp
    b.bit_store(equal, True)
    b.bit_store(greater, False)
    b.bit_store(different, False)
    for bit in (3, 2, 1, 0):
        b.cx(counter[bit], different)
        b.cx(best[bit], different)
        b.x(best[bit])
        b.push_condition(equal)
        b.push_condition(counter[bit])
        b.bit_store(greater, True, control=best[bit])
        b.pop_condition()
        b.pop_condition()
        b.x(best[bit])
        b.bit_store(equal, False, control=different)
        b.bit_store(different, False)
    b.push_condition(greater)
    b.bit_store(best, False)
    for src, dst in zip(counter, best):
        b.cx(src, dst)
    for bit in range(label_bits):
        b.bit_store(label[bit], bool((candidate >> bit) & 1))
    b.pop_condition()
    b.bit_store(equal, False)
    b.bit_store(greater, False)


def select_adaptive_dfs(builder, normalized_words, label_bits=8):
    """Find modal label in {0 .. 2^label_bits - 1} among 4025 12-bit classical words.
    Counter 0 starts at 1 for the virtual pivot at point 70; strict > keeps 0 on ties.
    Uses nested push_condition DFS tree: 0 decoder bits, 0 work bits, 0 extra qubits, 0 static T!
    """
    assert 6 <= label_bits <= 10
    labels = 1 << label_bits
    entry_q = builder.num_allocated_qubits
    counters = builder.alloc_bits(4 * labels)
    builder.bit_store(counters, False)
    builder.bit_store(counters[0], True)  # virtual pivot count = 1 at label = 0
    in_range = builder.alloc_bits(1)[0]

    def dfs(word, depth, idx):
        if depth == label_bits:
            _inc_counter4(builder, counters[4 * idx: 4 * idx + 4])
            return
        bit = word[label_bits - 1 - depth]
        # Branch 0 first (matches 0..labels-1 ordering)
        builder.x(bit)
        builder.push_condition(bit)
        dfs(word, depth + 1, 2 * idx)
        builder.pop_condition()
        builder.x(bit)
        # Branch 1
        builder.push_condition(bit)
        dfs(word, depth + 1, 2 * idx + 1)
        builder.pop_condition()

    for word in normalized_words:
        builder.bit_store(in_range, True)
        for high in word[label_bits:]:
            builder.bit_store(in_range, False, control=high)
        builder.push_condition(in_range)
        dfs(word, 0, 0)
        builder.pop_condition()

    builder.bit_store(in_range, False)
    builder.free(km.array([in_range]))

    best = builder.alloc_bits(4)
    label = builder.alloc_bits(12)
    comp = builder.alloc_bits(3)
    builder.bit_store(best, False)
    builder.bit_store(label, False)
    for src, dst in zip(counters[:4], best):
        builder.cx(src, dst)
    for cand in range(1, labels):
        _replace_if_larger4(builder, counters[4 * cand: 4 * cand + 4], best, label, cand, comp, label_bits)

    builder.bit_store(comp, False); builder.free(comp)
    builder.bit_store(counters, False); builder.free(counters)
    builder.bit_store(best, False); builder.free(best)
    assert builder.num_allocated_qubits == entry_q
    return label, dict(
        label_bits=label_bits,
        candidate_count=labels,
        cap=15,
        additional_qubits=0,
        static_T=0,
        zero_first_strict_tie_policy=True,
        selector_mode="dfs_push_condition_mod16",
    )
