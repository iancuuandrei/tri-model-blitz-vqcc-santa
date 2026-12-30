# SPDX-License-Identifier: Apache-2.0
"""Drop-in reversible restoration of reg[22] (q26 = w21 = s12) from (v[0..6], reg[21]) on 3 clean ancillas.

Exact 5-leaf rank-1 decomposition over the 191 reachable (v[0..6], w20) states:
  - Q10 (v6=1, v5=0):         rank 1, 0 hidden AND   -> 2.0 T masked by (v6 ^ v5)
  - s00 = (~v6) & (~v5):      1 shared AND           -> 1.0 T (gives s00, s01, s11)
  - Q01 ^ Q10 (v6=0, v5=1):   1 hidden AND + rank 1  -> 3.0 T masked by s01
  - Q11 (v6=1, v5=1):         1 hidden AND + rank 1  -> 3.0 T masked by s11
  - O000 (v6=0, v5=0, v4=0):  1 hidden AND + rank 1  -> 4.5 T masked by s00 & (~v4) (HMR + CANDC)
  - O001 (v6=0, v5=0, v4=1):  1 hidden AND + rank 1  -> 4.5 T masked by s00 & v4    (HMR + CANDC)
Total restoration cost: 18.0 expected Toffolis on 3 clean wires (zero extra peak qubits).

Note on polarity in fusion36:
  At the end of endpoint.py restore() (after c.flip(reg[2:23])), reg[21] holds ~w20 and reg[22] holds ~w21.
  So restore_w21_complemented computes ~w21 onto clean reg[22] given (v[0..6], reg[21]=~w20),
  then repays (-1)^(m_w21 * reg[22]) via c.z(reg[22], m_w21).
"""
from logic import evaluate


def _terms(mask, n):
    """Return list of variable indices in 0..n-1 (and const bit) from bitmask (bit 0 = const, bit j+1 = var j)."""
    return bool(mask & 1), [j for j in range(n) if (mask >> (j + 1)) & 1]


def _apply_pair(c, xs, ma, mb, fn):
    """Evaluate (aff(ma) & aff(mb)) via callback fn(a, b) using logic.evaluate."""
    ca, la = _terms(ma, len(xs))
    cb, lb = _terms(mb, len(xs))
    # logic.evaluate handles disjoint/overlapping index lists; apply constants on the two pivot wires!
    def wrapped(a, b):
        if ca: c.x(a)
        if cb: c.x(b)
        fn(a, b)
        if cb: c.x(b)
        if ca: c.x(a)
    evaluate(c, xs, la, lb, wrapped)


def _xor_linear(c, xs, const, lin, tgt):
    if const:
        c.x(tgt)
    for j, w in enumerate(xs):
        if (lin >> j) & 1:
            c.cx(w, tgt)


def _z_linear(c, xs, const, lin, bit):
    if const:
        c.neg(bit)
    for j, w in enumerate(xs):
        if (lin >> j) & 1:
            c.z(w, bit)


def _ccx_sel_leaf(c, sel_vars, sel_const, leaf_wire, target):
    """target ^= (aff(sel_vars, sel_const) & leaf_wire) using 1 CCX."""
    p = sel_vars[0]
    rest = sel_vars[1:]
    for u in rest:
        c.cx(u, p)
    if sel_const:
        c.x(p)
    c.ccx(p, leaf_wire, target)
    if sel_const:
        c.x(p)
    for u in reversed(rest):
        c.cx(u, p)


def _emit_quad_leaf_clean(c, xs, h_gate, const, lin, prod, sel_vars, sel_const, target, w_h, w_out):
    """Emit target ^= sel & leaf(xs) for a 1-hidden-AND, rank-1 leaf using 2 clean ancillas (3.0 T, 0 HMR)."""
    ma_h, mb_h = h_gate
    ma_p, mb_p = prod
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w_h))
    xsh = xs + [w_h]
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, w_out))
    _xor_linear(c, xsh, const, lin, w_out)
    _ccx_sel_leaf(c, sel_vars, sel_const, w_out, target)
    _xor_linear(c, xsh, const, lin, w_out)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_erase(a, b, w_out, free=False))
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_erase(a, b, w_h, free=False))


def _emit_octant_leaf_hmr(c, xs, h_gate, const, lin, prod, w_s00, v4, inv_v4, target, w1, w2):
    """Emit target ^= (w_s00 & (v4 ^ inv_v4)) & leaf(xs) using 2 clean ancillas (w1, w2) while w_s00 stays live.
    Uses HMR on w_h (0.0 T CZ repayment) to reuse w1 for the octant selector, then HMR + CANDC on w_out (0.5 T).
    Total: 4.5 T expected."""
    ma_h, mb_h = h_gate
    ma_p, mb_p = prod
    # 1. Compute hidden AND onto w1 (1.0 T)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w1))
    xsh = xs + [w1]
    # 2. Compute leaf value onto w2 (1.0 T)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, w2))
    _xor_linear(c, xsh, const, lin, w2)
    # 3. HMR w1 and repay (-1)^(mh * h(xs)) via pure Clifford CZ (0.0 T), freeing w1!
    mh = c.hmr(w1)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cz(a, b, mh))
    # 4. Compute octant selector o = w_s00 & (v4 ^ inv_v4) onto w1 (1.0 T)
    if inv_v4:
        c.x(v4)
    c.and_compute(w_s00, v4, w1)
    if inv_v4:
        c.x(v4)
    # 5. Accumulate o & leaf into target (1.0 T)
    c.ccx(w1, w2, target)
    # 6. Uncompute octant selector w1 (0.0 T)
    if inv_v4:
        c.x(v4)
    c.and_erase(w_s00, v4, w1, free=False)
    if inv_v4:
        c.x(v4)
    # 7. HMR w2 and repay (-1)^(mo * leaf(xs, h)) under mo via CANDC(h) -> 0.5 T expected!
    mo = c.hmr(w2)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w1, mo))
    _z_linear(c, xsh, const, lin, mo)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.cz(a, b, mo))
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w1, mo))


def restore_w21_complemented(c, v, w20_comp, target):
    """Compute ~w21 onto clean wire `target` given v[0..6] and w20_comp (= reg[21] = ~w20).
    Requires 3 clean wires in c.free. Exact expected cost = 18.0 T."""
    assert len(v) == 7 and len(c.free) >= 3
    w0, w1, w2 = c.alloc(3)
    # Flip w20_comp -> w20 temporarily for exact leaf evaluation, restore at end
    c.x(w20_comp)
    xs6 = list(v[:5]) + [w20_comp]
    xs5 = list(v[:4]) + [w20_comp]
    v4, v5, v6 = v[4], v[5], v[6]

    # Leaf 1: (v6 ^ v5) & Q10  (2.0 T)
    # Q10: n=6, h=[], rk=1, const=0, lin=0x3c, prods=[(68, 80)]
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_compute(a, b, w1))
    _xor_linear(c, xs6, 0, 0x3c, w1)
    _ccx_sel_leaf(c, [v6, v5], False, w1, target)
    _xor_linear(c, xs6, 0, 0x3c, w1)
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_erase(a, b, w1, free=False))

    # Shared quadrant indicator: w0 = (~v6) & (~v5) = s00  (1.0 T)
    # Then s01 = 1 ^ v6 ^ w0, s11 = 1 ^ v6 ^ v5 ^ w0.
    c.x(v6); c.x(v5)
    c.and_compute(v6, v5, w0)
    c.x(v5); c.x(v6)

    # Leaf 2: s01 & (Q01 ^ Q10)  (3.0 T)
    # Q01^Q10: n=6, h=[(16, 32)], rk=1, const=1, lin=0x33, prods=[(162, 244)]
    _emit_quad_leaf_clean(c, xs6, (16, 32), 1, 0x33, (162, 244), [v6, w0], True, target, w1, w2)

    # Leaf 3: s11 & Q11  (3.0 T)
    # Q11: n=6, h=[(12, 36)], rk=1, const=0, lin=0xc, prods=[(160, 64)]
    _emit_quad_leaf_clean(c, xs6, (12, 36), 0, 0x0c, (160, 64), [v6, v5, w0], True, target, w1, w2)

    # Leaf 4: (s00 & ~v4) & O000  (4.5 T)
    # O000: n=5, h=[(8, 16)], rk=1, const=0, lin=0x33, prods=[(66, 96)]
    _emit_octant_leaf_hmr(c, xs5, (8, 16), 0, 0x33, (66, 96), w0, v4, True, target, w1, w2)

    # Leaf 5: (s00 & v4) & O001  (4.5 T)
    # O001: n=5, h=[(6, 18)], rk=1, const=0, lin=0x35, prods=[(118, 40)]
    _emit_octant_leaf_hmr(c, xs5, (6, 18), 0, 0x35, (118, 40), w0, v4, False, target, w1, w2)

    # Uncompute w0 = (~v6) & (~v5)  (0.0 T)
    c.x(v6); c.x(v5)
    c.and_erase(v6, v5, w0, free=False)
    c.x(v5); c.x(v6)

    # Restore w20_comp and complement target -> ~w21
    c.x(w20_comp)
    c.x(target)
    c.free_([w0, w1, w2])
