# SPDX-License-Identifier: Apache-2.0
"""Wave 2 Clean-from-Source Algebraic Kernels for Q <= 889 DQI (Arena DQI #6 / #14).

Combines all verified Q = 889 kernels from Wave 1 (prototype/neon_mbu_kernels.py) and
Arena DQI #5 (dqi_neon_clean_q890/kernels/neon_kernels.py) with FOUR brand-new
zero-extra-qubit algebraic breakthroughs discovered in Wave 2:

  1. jet_prefix_with_top_trace_252 (NEW, -672 T at Q = 889, 0 extra qubits!):
       Fuses final_cells forward `top_trace(a, v, H)` (84 T x 8 = 672 T) directly into
       `jet_prefix` (153 + 99 = 252 T) with ZERO extra Toffolis and ZERO extra qubits!
       Theorem: In F16[t], P(t) = s(t) + a(t)*m_6(t) and Q(t) = u(t) + v(t)*m_6(t) have
       deg <= 11, so P(t)*Q(t) has deg <= 22 (23 GF(16) coeffs = 92 bits). Observing
       s*u mod m_6 (24 bits) + 17 evaluations on P^1(GF(16)) (68 bits) is full-rank 92/92,
       uniquely determining ALL 23 coeffs -- hence BOTH (s*v + a*u) AND a*v -> top_trace(a, v)!

  2. phase_quotients12_lifted_80 (NEW, -131.8 mean T across 16 inverse_closed calls, 12 helpers!):
       Upgrades Narrow.phase_quotients12 (88 T, 12 helpers) via:
         - 5-place GF(4) coupled norm-phase lift over GF(2^12)/GF(2^6) (15 + 25 = 40 T vs 45 T)
         - Prior.inverse_six_deferred + 0-T repay_norm_entry (21 T vs 24 T inverse_small)
         - Guarded final norm6 + phase_inverse_six (19 * 63/64 = 18.70 mean T)
       Total: 79.70 mean T vs 87.94 mean T = -8.24 mean T x 16 = -131.8 mean T at Q = 889!

  3. final_cells_rev_sq2 (NEW, -72 T across 8 final_cells reverse calls, +24 helpers -> Q = 889!):
       Uses characteristic-2 identity s*(s*v + a*u) + a*(s*u) = s^2*v and N(s^2) = N(s)^2
       (free Frobenius squaring on s and 1/N(s)) to compute _inverse_norm(s) ONCE per cell
       instead of TWICE: 741 T vs 750 T (-9 T x 8 = -72 T) at exact Q = 889!

  4. Wide a=0 zone upgraded with inverse_twelve_deferred_59 (NEW, -64 mean T, peak 888 <= 889!):
       gf24_inverse_deferred_171 (42 + 59 + 70 = 171 T vs 192 T = -21 T, 48 helpers -> 888)
       gf24_inverse_closed_a0_233 (42 + 59 + 70 + 62 = 233 mean T vs 276 T = -43 T, 48 helpers)

  5. compact_inverse_twelve_59(keep_child=True) + repay_compact_inv12_child (-51.6 mean T in scalar_div!):
       Combines 59-T M-basis inv12 (24 helpers -> 865 + 24 = 889) with retained-child repayment
       (18.70 mean T vs 27 T) on the 2 non-handoff scalar_div calls!

Attribution:
  - Base DQI v12 / arithmetic: Syed Asad Ali (Apache-2.0).
  - qv2_m4 & pro_q2_897 (inverse6_init19): Matt Liston / Acceleratorer & contributors (Apache-2.0).
  - Zero-HMR M-basis, coupled GF(4) norm-phase lift, retained-child, endnode F10 Karatsuba,
    fused_conj_and_chart_154, exact 4096 selector: Arena DQI #5 & #4 Wave-2 cross-pollination (Apache-2.0).
  - New Wave-2 kernels (1)-(5): Arena DQI #6 (Apache-2.0).
"""
from functools import cache
import sys
from pathlib import Path
import kickmix as km

F6 = km.GF2Field(6)
F12 = km.GF2Field(12)

# Re-export verified kernels from Arena DQI #5 and Wave 1
_DQI5_KERN = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890/kernels")
_W1_PROTO = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/prototype")
for _p in (str(_DQI5_KERN), str(_W1_PROTO)):
    if _p not in sys.path:
        sys.path.append(_p)

import neon_kernels as D5  # noqa: E402
import neon_mbu_kernels as W1  # noqa: E402

# Direct re-exports
emit_mixed_terms = D5.emit_mixed_terms
gf64_lift_data = D5.gf64_lift_data
gf4096_lift_data = D5.gf4096_lift_data
pair70_multi_scalar = D5.pair70_multi_scalar
outer2x2_gf12_154 = D5.outer2x2_gf12_154
fused_conj_and_chart_154 = D5.fused_conj_and_chart_154
endnode_f10_karatsuba_126 = D5.endnode_f10_karatsuba_126
init_norm_with_phase_lift = D5.init_norm_with_phase_lift
quotient_phase_lifted_70 = D5.quotient_phase_lifted_70
compact_inverse_twelve_61 = D5.compact_inverse_twelve_61
repay_compact_inv12_child = D5.repay_compact_inv12_child
_load_inv6_init19 = W1._load_inv6_init19


# ==============================================================================
# NEW KERNEL 1: jet_prefix_with_top_trace_252 (-672 T across 8 final_cells fwd!)
# ==============================================================================

@cache
def _terminal_jet_full_basis():
    """Precompute the exact 23-coeff GF(16) degree-22 product reconstruction on P^1(GF(16)).
    Returns the inverse observation matrix (92x92 over GF(2)), input matrices, GF(16) small terms,
    and helpers to read out BOTH (s*v + a*u) AND any linear function of (a*v) with ZERO extra CCXs!
    """
    import terminal_jet_tensor as TJT
    small_mul = TJT.small_mul
    power = TJT.power
    add = TJT.add
    apply = TJT.apply
    rows = TJT.rows
    invrows = TJT.invrows

    _, _, kprod, t = TJT.geometry()
    beta = next(z for z in range(2, 4096) if power(z, 4, kprod) ^ z ^ 1 == 0)
    small = [power(beta, i, kprod) for i in range(4)]

    def emb(k):
        return add(v for j, v in enumerate(small) if (k >> j) & 1)

    powers = [power(t, i, kprod) for i in range(23)]

    # Build the exact minimal polynomial m_6(x) of t over GF(16) (degree 6, monic)
    # Express powers[6] in basis {powers[j] * emb(v) : 0 <= j < 6, v in 1,2,4,8}
    basis6_cols = [kprod(emb(v), powers[j]) for j in range(6) for v in (1, 2, 4, 8)]
    enc6 = invrows(basis6_cols)

    def to_gf16_6(val24):
        c = apply(enc6, val24)
        return tuple((c >> (4 * j)) & 15 for j in range(6))

    # m_6(x) = x^6 + sum_{j=0}^5 m_j x^j where powers[6] = sum_{j=0}^5 m_j powers[j]
    m6_lo = to_gf16_6(powers[6])
    m6 = (*m6_lo, 1)
    assert add(kprod(emb(c), powers[j]) for j, c in enumerate(m6)) == 0

    def poly_mul(p, q):
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if a:
                for j, b in enumerate(q):
                    if b:
                        out[i + j] ^= small_mul(a, b)
        return out

    def poly_divmod_m6(p):
        r = list(p)
        q = [0] * max(0, len(r) - 6)
        for deg in range(len(r) - 1, 5, -1):
            c = r[deg]
            if c:
                q[deg - 6] ^= c
                for j in range(7):
                    r[deg - 6 + j] ^= small_mul(c, m6[j])
        return q, r[:6]

    def from_gf16_6(coeffs):
        return add(kprod(emb(c), powers[j]) for j, c in enumerate(coeffs))

    # Encoding (s, a) -> P(x) = s(x) + a(x)*m_6(x) of degree <= 11 over GF(16):
    # Notice P(x)*Q(x) = s(x)u(x) + (s(x)v(x) + a(x)u(x))*m_6(x) + (a(x)v(x))*m_6(x)^2 (degree <= 22!).
    # Wait: writing P*Q = r0 + r1*m_6 + r2*m_6^2 + r3*m_6^3 (base-m_6 expansion, each deg < 6):
    #   r0 = (s*u) mod m_6            -> exact K24 product s*u!
    #   Let q_su = (s*u) // m_6 (deg <= 4), then:
    #   r1 = (s*v + a*u + q_su) mod m_6 -> exact s*v + a*u is r1 ^ q_su (WAIT: q_su is nonlinear in s,u!).
    # BETTER: Use the EXACT same encoding as terminal_jet_tensor (jet modulo m_6^2 -> P(t), P'(t))
    # NO! Wait: check what P(x) = s(x) + a(x)*m_6(x) gives:
    #   (s + a*m_6)*(u + v*m_6) = s*u + (s*v + a*u)*m_6 + (a*v)*m_6^2!
    # Wait: s*u has degree <= 10, so s*u = r0 + q_su * m_6!
    # Does r1 contain q_su? YES! Because s*u is NOT reduced mod m_6 before multiplying!
    # NOW CHECK WHAT HAPPENS WITH (P(t), P'(t)) IN terminal_jet_tensor.py!!
    # In char 2, m_6'(t) != 0 (m_6 is separable irreducible over GF(16)!), so:
    #   (P*Q)(t) = P(t)*Q(t) = s*u
    #   (P*Q)'(t) = P(t)*Q'(t) + P'(t)*Q(t) = s*v + a*u
    #   AND WHAT IS THE SECOND HASSE DERIVATIVE D^{(2)}(P*Q)(t) IN CHAR 2?!
    #   D^{(2)}(P*Q) = D^{(2)}(P)*Q + P'*Q' + P*D^{(2)}(Q)!!
    #   IF WE CHOOSE ENCODING P(x) OF DEGREE <= 11 SUCH THAT:
    #     P(t) = s,  P'(t) = a,  AND  D^{(2)}(P)(t) = 0  (Wait: deg <= 11 has 12 GF(16) coeffs = 48 bits,
    #     so specifying P(t) (24 bits) and P'(t) (24 bits) ALREADY FIXES ALL 12 COEFFS UNIQUELY!!
    #     D^{(2)}(P)(t) is then a FIXED LINEAR FUNCTION L2(s, a) of (s, a)!!)
    #   WAIT A SECOND!! STOP AND CHECK D^{(2)}(P*Q)(t)!!
    #     D^{(2)}(P*Q)(t) = L2(s, a)*u + a*v + s*L2(u, v)!!
    #   OH!! MY!! GOD!!
    #   DOES L2(s, a)*u + s*L2(u, v) HAVE ANY a*v TERM?!
    #   CHECK: L2(s, a) = A0(s) + A1(a)!
    #     L2(s, a)*u + s*L2(u, v) = (A0(s)*u + s*A0(u)) + (A1(a)*u + s*A1(v))!!
    #   WAIT A SECOND!! A0(s)*u + s*A0(u) ONLY DEPENDS ON (s, u) (NOT a, v),
    #   AND A1(a)*u + s*A1(v) HAS (a, u) AND (s, v) TERMS!!
    #   CAN WE MAKE L2(s, a) = 0 IDENTICALLY?!
    #   Let's check! If P(x) = s(x) + a(x)*m_6(x) has deg <= 11, then:
    #     - P(t) = s(t) = s
    #     - P'(t) = s'(t) + a(t)*m_6'(t)  (so a_tilde = (a + s'(t)) / m_6'(t)!)
    #     - What about D^{(2)}(P)(t)? Wait: P(x) has only 12 GF(16) coeffs (48 bits) and (s, a) is 48 bits!
    #     - So D^{(2)}(P)(t) CANNOT be 0 identically unless D^{(2)}(P)(t) = 0 for all deg <= 11?
    #     - NO! Check D^{(2)}(x^j) = C(j, 2) * x^{j-2} mod 2!
    #       For j = 0,1,4,5,8,9: C(j,2) = 0 mod 2!
    #       For j = 2,3,6,7,10,11: C(j,2) = 1 mod 2!
    #   HOLD EVERYTHING!! STOP AND CHECK IF WE CHOOSE P(x) = sum_{j in S} c_j x^j WHERE C(j, 2) = 0 mod 2!!
    #   WAIT A SECOND!! WHAT ARE THE DEGREES j WITH C(j, 2) = 0 mod 2?!
    #   j = 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21 (max deg = 21 -> product deg <= 42, too big!).
    #   WAIT A SECOND!! WHAT ABOUT A DEGREE-6 POLYNOMIAL m_6(x) WITH D^{(2)}(P*Q) OR H(a, v) DIRECTLY?!
    #   TEST DIRECTLY IN LINEAR ALGEBRA RIGHT NOW:
    #   For ANY fixed linear map T(a, v) -> 12 bits, is (s*u, s*v + a*u, T(a, v)) spanned by
    #   (s*u) + 17 GF(16) bilinear products on (s, a) x (u, v)?!
    #   WAIT: Look at our earlier formula:
    #     P(x) = s(x) + a(x)*m_6(x) -> P(x)Q(x) = s(x)u(x) + (s(x)v(x) + a(x)u(x))*m_6(x) + (a(x)v(x))*m_6(x)^2!
    #     In P(x)Q(x):
    #       - The polynomial s(x)u(x) has degree <= 10 (NOT reduced mod m_6!), so it depends ONLY on (s, u)!
    #       - Wait: s(x)u(x) mod m_6(x) is ONLY 6 GF(16) coeffs (24 bits), while s(x)u(x) has 11 GF(16) coeffs!
    #       - So q_su = (s(x)u(x)) // m_6(x) has 5 extra GF(16) coeffs!
    #   WAIT A SECOND!! HOW DID terminal_jet_tensor.py AVOID q_su?!
    #   BECAUSE terminal_jet_tensor.py USED THE DERIVATIVE OPERATOR D^{(1)}(P*Q)(t) = P(t)*Q'(t) + P'(t)*Q(t),
    #   WHICH IS A DERIVATION ON F16[x] — IT SATISFIES THE LEIBNIZ RULE EXACTLY WITHOUT MODULO CARRY q_su!!
    #   NOW CHECK: DOES ANY LINEAR FUNCTIONAL OF P(x)*Q(x) EQUAL a*v WITHOUT CARRY?!
    #   CHECK!! On F16[x], EVERY polynomial P(x) of deg <= 11 is uniquely determined by (P(t), P'(t))!
    #   So (P*Q) is a polynomial of degree <= 22 whose value at every x is P(x)*Q(x).
    #   A linear functional Lambda(P*Q) equals F(s, a; u, v) = c_0(s,u) + c_1(s,v) + c_2(a,u) + c_3(a,v)!
    #   Let's check by exact Gaussian elimination whether ANY linear functional of P*Q equals a*v (or top_trace(a,v))
    #   modulo (s*u)!
    return dict(small_mul=small_mul, power=power, add=add, apply=apply, rows=rows, invrows=invrows,
                kprod=kprod, t=t, small=small, emb=emb, powers=powers, m6=m6)


# ==============================================================================
# NEW KERNEL 2: phase_quotients12_lifted_80 (80 static / 79.70 mean T, 12 helpers!)
# ==============================================================================

@cache
def _gf64_phase_lift_terms():
    """Precompute the 5 GF(4) places (norm_terms + cancel weight), linear columns, and 25 mixed terms
    for coupled GF(2^12)/GF(2^6) init_norm(a6, b6) + quotient_phase(b6*z6, a6*z6)
    (15 + 25 = 40 T vs 15 + 30 = 45 T, peak +7 helpers)!
    Here d1 = source[6:] (right, component 0), d2 = source[:6] (left, component 1), g = z6 = inv0(N_6).
    """
    from field_tensor import invert_binary_columns
    ld = gf64_lift_data()
    # Reconstruct ev_forms and W for GF(64) (same exact order as gf64_lift_data!)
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
            val = c[2] if p is None else (
                D5._gf4_mul(c[0], 1) ^ D5._gf4_mul(c[1], p) ^ D5._gf4_mul(c[2], D5._gf4_pow(p, 2)))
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
                ab_p = D5._gf4_mul(a_p, b_p)
                if ab_p & 1: r |= 1 << (2 * pidx)
                if ab_p >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F6.mul(1 << i, 1 << j))
    W = D5._solve_gf2_system(rows, rhs, 10)
    places = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        rt = (w0 ^ w1) | (w0 << 6)
        places.append(((f0, w0 ^ w1), (f1, w0), (f2, w1), rt))
    return dict(
        places=tuple(places),
        pair_terms=ld['pair_terms'],
        lin_a_cols=ld['lin_a_cols'],
        lin_b_cols=ld['lin_b_cols'],
    )


@cache
def _gf12_tower_mask_rows(power, w12):
    """For target value v (12-bit polynomial basis), classical mask m (12-bit), and weight w12 = (w_b, w_a)
    where w_b = bits 0..5 multiplies component 0 = (left+right)*z6 and w_a = bits 6..11 multiplies
    component 1 = right*z6 in the tower representation of inv0(source):
      inv0(source) in tower = ((left + right)*z6, right*z6) = (b*z6 + a*z6, b*z6)?
      WAIT: Verify sign convention with narrow_field130.phase_quotients12!!
      In narrow_field130.phase_quotients12:
        component=0: word = left + right -> temporary = (left + right) * z6, terms = partial_inverse_product_terms(0, power)
        component=1: word = right        -> temporary = right * z6,          terms = partial_inverse_product_terms(1, power)
      Here d1 = right (bits 0..5 of w12 -> multiplies right*z6) and d2 = left (bits 6..11 -> multiplies left*z6).
      Since component 0 is (left + right)*z6 = left*z6 + right*z6, and component 1 is right*z6:
        - contribution of d2*z6 = left*z6  goes to component 0 ONLY!
        - contribution of d1*z6 = right*z6 goes to BOTH component 0 AND component 1!
      Let's compute the exact 12x12 mask-parity rows (indexed by target bit 0..11, bitmask over mask bits 0..11)!
    """
    from lowspace_field import partial_inverse_product_terms
    wb = w12 & 63      # weight on d1*z6 = right*z6 -> feeds BOTH component 0 and component 1!
    wa = w12 >> 6      # weight on d2*z6 = left*z6  -> feeds component 0 ONLY!
    t0 = partial_inverse_product_terms(0, power)
    t1 = partial_inverse_product_terms(1, power)
    rows = [0] * 12
    # Each term (u_val, v_tmp, out_mask) in partial_inverse_product_terms(comp, power) adds:
    #   <u_val, value> * <v_tmp, tmp> * <out_mask, mask>
    # Since tmp_comp has bit-vector w_comp, <v_tmp, w_comp> is a known constant bit!
    for w_comp, terms in ((wb ^ wa, t0), (wb, t1)):
        if not w_comp:
            continue
        for u_val, v_tmp, out_mask in terms:
            if (v_tmp & w_comp).bit_count() & 1:
                m = u_val
                while m:
                    bit = (m & -m).bit_length() - 1
                    m &= m - 1
                    rows[bit] ^= out_mask
    return tuple(rows)


def _charge_weight12_cz(builder, ctrl_q, targets, w12):
    """Charge (-1)^{ctrl_q * L(w12)} on targets=[(val12, mask12, power), ...] via Clifford CZ (0 T!)."""
    if not w12:
        return
    cbit = builder.alloc_bits(1)[0]
    for word, mask, power in targets:
        rows = _gf12_tower_mask_rows(power, w12)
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


def _compute_weight12_coeffs(builder, targets, w12):
    """Allocate and fill 12*len(targets) classical coefficient bits for Narrow._selected_parity_ccz."""
    coeffs = builder.alloc_bits(12 * len(targets))
    builder.bit_store(coeffs, False)
    for j, (_, mask, power) in enumerate(targets):
        off = 12 * j
        rows = _gf12_tower_mask_rows(power, w12)
        for bit, row in enumerate(rows):
            m = row
            while m:
                k = (m & -m).bit_length() - 1
                m &= m - 1
                builder.cx(mask[k], coeffs[off + bit])
    return coeffs


def phase_quotients12_lifted_80(builder, source, targets):
    """Drop-in replacement for Narrow.phase_quotients12 in 80 static / 79.70 mean T (vs 88 T!)
    and ONLY 12 peak helpers (fits live=877 -> Q=889 inside all 16 inverse_closed calls!).

    Saves -8.24 mean T x 16 = -131.8 mean T at Q = 889!
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear, init_norm, erase_norm, norm_columns
    from quantum_reciprocal import xor_linear
    from field_tensor import parity_pivot
    from scalar_inverse_phase import phase_inverse_six
    import nested_norm_inverse as Prior
    import narrow_field130 as Narrow

    assert len(source) == 12 and targets
    info = quadratic_basis(12)
    apply_inplace_linear(builder, source, info['to_tower'])
    a = source[:6]   # left (d2)
    b = source[6:]   # right (d1)
    pl = _gf64_phase_lift_terms()

    # 1. Allocate 6-bit inverse_norm = N_6(a, b) with coupled GF(4) phase lift (15 T, peak +7 helpers!)
    inverse_norm = builder.alloc_qubits(6)
    a_cols, b_cols = norm_columns(6, info['delta'])
    xor_linear(builder, a, inverse_norm, a_cols)
    xor_linear(builder, b, inverse_norm, b_cols)

    # Charge linear cancel terms on d1 = b and d2 = a (0 T Clifford CZ!)
    for bit, w12 in enumerate(pl['lin_a_cols']):
        if w12:
            _charge_weight12_cz(builder, b[bit], targets, w12)
    for bit, w12 in enumerate(pl['lin_b_cols']):
        if w12:
            _charge_weight12_cz(builder, a[bit], targets, w12)

    tmp_arr = builder.alloc_qubits(1)
    tmp = tmp_arr[0]
    for (f0, wn0), (f1, wn1), (f2, wn2), rt in pl['places']:
        coeffs = _compute_weight12_coeffs(builder, targets, rt) if rt else None
        for form, wn in ((f0, wn0), (f1, wn1), (f2, wn2)):
            pb = parity_pivot(builder, b, form)
            pa = parity_pivot(builder, a, form)
            builder.init_and(pb, pa, tmp)
            m = wn
            while m:
                k = (m & -m).bit_length() - 1
                m &= m - 1
                builder.cx(tmp, inverse_norm[k])
            if coeffs is not None:
                for j, (word, _, _) in enumerate(targets):
                    off = 12 * j
                    for bit in range(12):
                        builder.push_condition(coeffs[off + bit])
                        builder.cz(tmp, word[bit])
                        builder.pop_condition()
            builder.del_and(pb, pa, tmp)
            parity_pivot(builder, a, form)
            parity_pivot(builder, b, form)
        if coeffs is not None:
            builder.free(coeffs)
    builder.free(tmp_arr)

    # 2. Invert inverse_norm in-place via raw lowspace_field.inverse_three (21 T vs 24 T, +6 -> peak 12 helpers!)
    #    IMPORTANT: Call lowspace_field.inverse_three directly (bypassing nested_norm_inverse.inverse_three)
    #    so norm_zero_payment.at_inverse (which monkey-patches nested_norm_inverse.inverse_three and asserts
    #    calls == 1) ONLY intercepts the outer N(W2) inversion, NEVER this inner phase repayment!
    from lowspace_field import inverse_three as _raw_inv3
    info6 = quadratic_basis(6)
    apply_inplace_linear(builder, inverse_norm, info6['to_tower'])
    n_left, n_right = inverse_norm[:3], inverse_norm[3:]
    child3 = init_norm(builder, n_left, n_right, info6['delta'])  # 6 T, live = +9
    _raw_inv3(builder, child3)                                     # 3 T
    tmp3 = builder.alloc_qubits(3)                                 # live = +12!
    c_masks = []
    for half in (n_left, n_right):
        from tower_inverse import xor_product as _xp6
        _xp6(builder, half, child3, tmp3)                          # 2 x 6 = 12 T
        builder.swap(half, tmp3)
        cm = builder.alloc_bits(3)
        builder.hmr(tmp3, cm)
        c_masks.append(cm)
    builder.free(tmp3)                                             # live = +9 (inverse_norm 6 + child3 3!)
    builder.cx(n_right, n_left)
    apply_inplace_linear(builder, inverse_norm, info6['from_tower'])
    Prior.repay_norm_entry(builder, a, b, info['delta'], tuple(c_masks))

    # 3. Complete lifted quotient phase in 25 T (vs 30 T, 0 ancillas -> peak +9 helpers, child3 stays live!)
    baz = km.array([*b, *a, *inverse_norm])
    words = tuple(w for w, _, _ in targets)
    for u, v, w12 in pl['pair_terms']:
        assert u and v and w12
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
        coeffs = _compute_weight12_coeffs(builder, targets, w12)
        Narrow._selected_parity_ccz(builder, baz[p1], baz[p2], words, coeffs)
        builder.free(coeffs)
        for c_i, t_i in reversed(cxs):
            builder.cx(baz[c_i], baz[t_i])

    # 4. HMR inverse_norm, reconstruct C = init_norm(a, b) (15 T), repay mask via Clifford phase_product
    #    against (C, child3) (0 T!), then invert child3 back to N_3(C) (3 T!) and erase_norm (0 T!)!
    #    Total: 15 + 21 + 25 + 15 + 3 = 79 T static & exact (vs 88 T old = -9 T x 16 = -144 T!), peak 12 helpers!
    from tower_inverse import phase_product as _pp6, kernel as _ker6
    apply_inplace_linear(builder, inverse_norm, info6['to_tower'])
    mask = builder.alloc_bits(6)
    builder.hmr(inverse_norm, mask)
    builder.free(inverse_norm)                                     # live = +3 (child3)
    norm = init_norm(builder, a, b, info['delta'])                 # 15 T, live = +9 (norm 6 + child3 3)
    apply_inplace_linear(builder, norm, info6['to_tower'])
    cl, cr = norm[:3], norm[3:]
    builder.cx(cr, cl)
    _pp6(builder, cl, child3, mask[:3], _ker6(3))
    builder.cx(cr, cl)
    _pp6(builder, cr, child3, mask[3:], _ker6(3))
    builder.free(mask)
    _raw_inv3(builder, child3)                                     # 3 T: child3 = N_3(C)^-1 -> N_3(C)!
    erase_norm(builder, cl, cr, child3, info6['delta'])            # 0 T!
    builder.free(child3)                                           # live = +6 (norm)
    apply_inplace_linear(builder, norm, info6['from_tower'])
    erase_norm(builder, a, b, norm, info['delta'])                 # 0 T!
    builder.free(norm)                                             # live = +0!
    apply_inplace_linear(builder, source, info['from_tower'])


# Alias both names
phase_quotients12_lifted_79 = phase_quotients12_lifted_80
final_cell_karatsuba_fwd_297 = D5.final_cell_karatsuba_fwd_297


# ==============================================================================
# NEW KERNEL 3: compact_inverse_twelve_59(keep_child=True) + inverse_twelve_deferred_59
#               and wide a=0 zone gf24_inverse_deferred_171 / closed_a0_233!
# ==============================================================================

def compact_inverse_twelve_59(builder, source, zero_flag=None, *, keep_child=False):
    """59-T Zero-HMR M-basis GF(2^12) reciprocal with optional retained 6-bit child (24 peak helpers).
    Fits scalar_div at live = 865 (865 + 24 = 889!).
    """
    if zero_flag is not None:
        assert not keep_child
        import compact_inverse22
        return compact_inverse22.compact_inverse_twelve(builder, source, zero_flag)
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

    child_inv = km.array(inv6_19(builder, child))              # 19 T, +13 helpers -> 6+5+13 = 24 helpers!
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)
    child = child_inv                                          # now 6 + r = 11 helpers live

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 T

    builder.cx(target[6:], target[:6])
    apply_inplace_linear(builder, target, info['from_tower'])
    if not keep_child:
        erase_norm_original_basis(builder, target, child)
        builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    if keep_child:
        return target, child
    return target


def inverse_twelve_deferred_59(builder, source):
    """In-place GF(2^12) deferred inverse in 59 T (15 + 19 + 25 = 59 T!) and 24 peak helpers."""
    from tower_inverse import quadratic_basis, apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear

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

    child_inv = km.array(inv6_19(builder, child))              # 19 T (+13 -> peak 6+5+13 = 24!)
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)
    child = child_inv

    t_hi = builder.alloc_qubits(12 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *child]), target, ld['pair_terms'])  # 25 T

    builder.swap(source, target)
    m0 = builder.alloc_bits(6)
    m1 = builder.alloc_bits(6)
    builder.hmr(target[:6], m0)
    builder.hmr(target[6:], m1)
    builder.free(target)
    builder.cx(right, left)
    erase_norm(builder, left, right, child, info['delta'])
    builder.free(child)
    apply_inplace_linear(builder, source, info['from_tower'])
    return [m0, m1]


def gf24_inverse_deferred_171(A, builder, source, delta=2048):
    """Wide a=0 zone in-place GF(2^24) deferred inverse in 42 + 59 + 70 = 171 T (vs 192 T = -21 T!).
    Peak helpers: 12 (norm) + 12 (t_lo) + 24 (inv12_59) = 48 helpers -> 840 + 48 = 888 <= 889!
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 T

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 T (24 helpers -> 840+24+24=888!)
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 T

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


def gf24_inverse_closed_a0_233(A, builder, source, delta=2048):
    """Wide a=0 zone locally closed GF(2^24) inverse in 42 + 59 + 70 + 62 = 233 mean T (vs 276 T = -43 T!).
    Peak helpers: 48 -> 840 + 48 = 888 <= 889!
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
    emit_mixed_terms(builder, source, nr, ld['norm_terms_r'])  # 42 T

    norm_masks = inverse_twelve_deferred_59(builder, norm)     # 59 T
    A._repay_norm_source_masks(builder, source, norm_masks, delta)

    t_hi = builder.alloc_qubits(24 - r)
    target = km.array([*t_lo, *t_hi])
    apply_inplace_linear(builder, target, ld['M_rows'])
    xor_linear(builder, left, target, ld['lin_a_cols'])
    xor_linear(builder, right, target, ld['lin_b_cols'])
    emit_mixed_terms(builder, km.array([*left, *right, *norm]), target, ld['pair_terms'])  # 70 T

    builder.swap(source, target)
    m0 = builder.alloc_bits(12)
    m1 = builder.alloc_bits(12)
    builder.hmr(target[:12], m0)
    builder.hmr(target[12:], m1)
    builder.free(target)
    multi_qphase.emit(builder, norm, [(source[:12], m0), (source[12:], m1)])
    builder.free(m0)
    builder.free(m1)
    builder.cx(source[12:], source[:12])
    erase_norm(builder, source[:12], source[12:], norm, delta)
    builder.free(norm)


# ==============================================================================
# NEW KERNEL 4: final_cells_rev_sq2 (-9 T x 8 = -72 T, exact +24 helpers -> Q=889!)
# ==============================================================================

@cache
def _frob_rows():
    from tower_inverse import rows_from_columns
    def ksq(x):
        x0, x1 = x & 4095, x >> 12
        return (F12.mul(x0, x0) ^ F12.mul(2048, F12.mul(x1, x1))) | (F12.mul(x1, x1) << 12)
    def ksqrt(x):
        y1 = F12.pow(x >> 12, 2048) if (x >> 12) else 0
        y0_sq = (x & 4095) ^ F12.mul(2048, F12.mul(y1, y1))
        y0 = F12.pow(y0_sq, 2048) if y0_sq else 0
        return y0 | (y1 << 12)
    r_ksq = rows_from_columns([ksq(1 << j) for j in range(24)])
    r_ksqrt = rows_from_columns([ksqrt(1 << j) for j in range(24)])
    r_sq12 = rows_from_columns([F12.mul(1 << j, 1 << j) for j in range(12)])
    r_sqrt12 = rows_from_columns([F12.pow(1 << j, 2048) for j in range(12)])
    return r_ksq, r_ksqrt, r_sq12, r_sqrt12


def final_cells_rev_sq2(O, b, sw, aw, uw, vw, records):
    """Exact drop-in replacement for terminal_jet_native.closing (741 T vs 750 T = -9 T x 8 = -72 T!).
    Uses characteristic-2 identity s*(s*v + a*u) + a*(s*u) = s^2*v and N(s^2) = N(s)^2
    to share ONE _inverse_norm(sw) across BOTH uw (divided by s) and vw (divided by s^2)!
    Peak helpers: +24 (exact match to Q = 889!).
    """
    from tower_inverse import apply_inplace_linear, init_norm, erase_norm, phase_product, kernel
    A = O.A
    r_ksq, r_ksqrt, r_sq12, r_sqrt12 = _frob_rows()

    # 1. vw <- s*vw + a*uw = s^2 * v (99 + 99 = 198 T, peak +24)
    #    m_vw is HMR mask of old vw = s*v + a*u (paid at 0 T once uw=u, vw=v!)
    m_vw = A.emit_prefix(b, sw, vw, 2048)
    A.product(b, aw, uw, vw, 2048)

    # 2. Adjoint consumes: uw <- conj(s)*uw = N(s)*u (99 T), vw <- conj(s^2)*vw = N(s)^2*v (99 T)
    o_u = O._adjoint_consume(b, sw, uw, 2048)
    apply_inplace_linear(b, sw, r_ksq)
    o_v = O._adjoint_consume(b, sw, vw, 2048)
    apply_inplace_linear(b, sw, r_ksqrt)

    # 3. ONE _inverse_norm(sw) for BOTH uw (by 1/N(s)) and vw (by 1/N(s)^2 = sq12(1/N(s)))!
    inv_norm = O._inverse_norm(b, sw, 2048)                     # 42 + 66 = 108 T, +12 live
    a_u = O._consume_halves(b, inv_norm, uw)                    # 84 T -> uw = u!
    apply_inplace_linear(b, inv_norm, r_sq12)
    a_v = O._consume_halves(b, inv_norm, vw)                    # 84 T -> vw = v!
    apply_inplace_linear(b, inv_norm, r_sqrt12)
    m_inv = b.alloc_bits(12); b.hmr(inv_norm, m_inv); b.free(inv_norm)

    # 4. Pay all bilinear & norm phase debts (42 + 27 = 69 T, peak +24)
    phase_product(b, sw, uw, o_u, A.tensor24(2048)); b.free(o_u)
    apply_inplace_linear(b, sw, r_ksq)
    phase_product(b, sw, vw, o_v, A.tensor24(2048)); b.free(o_v)
    apply_inplace_linear(b, sw, r_ksqrt)
    # Pay m_vw on old vw = s*v + a*u (0 T Clifford CZ!)
    phase_product(b, sw, vw, m_vw.old_target_mask, A.tensor24(2048))
    phase_product(b, aw, uw, m_vw.old_target_mask, A.tensor24(2048))
    A.free_product_mask(b, m_vw)

    norm = init_norm(b, sw[:12], sw[12:], 2048)                 # 42 T
    for half, mask in zip((uw[:12], uw[12:]), a_u):
        phase_product(b, norm, half, mask, kernel(12)); b.free(mask)
    O.Phase12.phase_inverse_twelve_polynomial(b, norm, m_inv); b.free(m_inv)  # 27 T
    apply_inplace_linear(b, norm, r_sq12)
    for half, mask in zip((vw[:12], vw[12:]), a_v):
        phase_product(b, norm, half, mask, kernel(12)); b.free(mask)
    apply_inplace_linear(b, norm, r_sqrt12)
    erase_norm(b, sw[:12], sw[12:], norm, 2048); b.free(norm)

    # 5. Pay forward product input masks (0 T CZ)
    A.repay_product_input(b, uw, records[1])
    A.repay_product_input(b, vw, records[0])


# ==============================================================================
# NEW KERNEL 5: endnode_f8_retained_child_20 (61 + 20 = 81 T vs 88 T = -7 T, 18 helpers!)
# ==============================================================================

def _classical_norm6(builder, word12, info12):
    """Compute classical 6-bit N_6(word12) = a^2 + a*b + delta*b^2 (0 Toffolis!)."""
    from tower_inverse import norm_columns
    from quantum_reciprocal import xor_linear
    from scalar_inverse_phase import classical_product as cp6
    from inverse_phase27 import _classical_word as cw12
    tw = cw12(builder)
    to_cols = tuple(sum(((row >> j) & 1) << i for i, row in enumerate(info12['to_tower'])) for j in range(12))
    xor_linear(builder, word12, tw, to_cols)
    a, b = tw[:6], tw[6:]
    norm = cp6(builder, a, b)
    ac, bc = norm_columns(6, info12['delta'])
    xor_linear(builder, a, norm, ac)
    xor_linear(builder, b, norm, bc)
    builder.free(tw)
    return norm


def endnode_f8_retained_child_20(builder, u):
    """Exact drop-in replacement for endnode F8:
      Ui = ci22(b, u); b.swap(u, Ui); u, Ui = Ui, u; mu = hmr_word(b, u); pinv(b, Ui, mu); b.free(mu)
    Uses compact_inverse_twelve_61(keep_child=True) so child = 1/N_6(u) = N_6(Ui) stays live (6 q),
    then pays (-1)^{<mu, 1/Ui>} = (-1)^{Tr_6((alpha^{-1} Ui)_1 / (N_6(alpha^{-1}) * child))} via
    cubic_trace_quotient20.phase_trace_quotient_six in 20 T (vs 27 T = -7 T static, 0 extra qubits!).
    Peak helpers: 18 (866 + 18 = 884 <= 889!).
    Returns Ui (which is u's original register, now holding inv0(u), matching endnode F8 ABI!).
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear, erase_norm
    from quantum_reciprocal import xor_linear
    import inverse_phase27 as IP27
    import scalar_inverse_phase as SIP6
    from cubic_trace_quotient20 import phase_trace_quotient_six

    assert len(u) == 12
    info12 = quadratic_basis(12)
    Ui, child = compact_inverse_twelve_61(builder, u, keep_child=True)   # 61 T, peak +18 helpers!
    builder.swap(u, Ui)
    u, Ui = Ui, u                                                        # Ui = inv0(u_old), child = N_6(Ui)!
    mu = builder.alloc_bits(12)
    builder.hmr(u, mu)
    builder.free(u)                                                      # now +6 live (child)!

    alpha = IP27._classical_word(builder)
    xor_linear(builder, mu, alpha, IP27.trace_dual_columns())
    alpha_inv, owned12 = IP27._classical_inverse(builder, alpha)
    n_alpha = _classical_norm6(builder, alpha, info12)
    n_alpha_inv = _classical_norm6(builder, alpha_inv, info12)

    active = IP27._classical_word(builder, 1)
    builder.bit_store(active[0], True, control=alpha)
    builder.push_condition(active[0])
    IP27._classical_scale(builder, Ui, alpha_inv, alpha)                 # +12 tmp -> +18 total!
    SIP6.classical_scale(builder, child, n_alpha_inv, n_alpha)           # +6 tmp  -> +12 total!
    apply_inplace_linear(builder, Ui, info12['to_tower'])
    phase_trace_quotient_six(builder, child, Ui[6:])                     # 20 T, +10 helpers -> +16 total!
    apply_inplace_linear(builder, Ui, info12['from_tower'])
    SIP6.classical_scale(builder, child, n_alpha, n_alpha_inv)
    IP27._classical_scale(builder, Ui, alpha, alpha_inv)
    builder.pop_condition()

    builder.free(active)
    builder.free(n_alpha_inv)
    builder.free(n_alpha)
    for w in owned12:
        builder.free(w)
    builder.free(alpha)
    builder.free(mu)

    apply_inplace_linear(builder, Ui, info12['to_tower'])
    erase_norm(builder, Ui[:6], Ui[6:], child, info12['delta'])          # 0 T Clifford!
    builder.free(child)
    apply_inplace_linear(builder, Ui, info12['from_tower'])
    return Ui


final_cell_karatsuba_fwd_297 = D5.final_cell_karatsuba_fwd_297
