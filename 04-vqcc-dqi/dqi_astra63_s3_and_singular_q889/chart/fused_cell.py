# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Converter cell zero from Blitz, with the original forward mask contract."""
import kickmix as km
import converter as conv_mod
from tower_inverse import phase_product, kernel
def restore_divide_fused0(f, b, qw, hw, rw, previous, old_inverse):
    """Return i=0 counterpart of source_return + fused_final_cell0_up.
    Multiplies hw=[u0, w0] by qw=B_red (emit_prefix) and divides rw=A by qw=B_red, sharing
    one phase_lift.norm_paid + inverse_twelve_deferred + phase_lift.emit. Same T as restore_divide!
    """
    import phase_lift as lift
    O = f['O']
    ar = O.A
    heads = [ar.emit_prefix(b, qw, w, 2048) for w in hw]
    old_r = O._adjoint_consume(b, qw, rw, 2048)
    pays = [(w, h.old_target_mask) for w, h in zip(hw, heads)]
    ni = lift.norm_paid(b, qw, pays, 2048)
    inverse_debts = O.Prior.inverse_twelve_deferred(b, ni)
    ar._repay_norm_source_masks(b, qw, inverse_debts, 2048)
    assert old_inverse is not None
    b.cz(old_inverse, ni)
    b.free(old_inverse)
    adj_r = O._consume_halves(b, ni, rw)
    lift.emit(b, qw, ni, pays, 2048)
    for h in heads:
        ar.free_product_mask(b, h)
    ar.repay_product_input(b, rw, previous)
    m = b.alloc_bits(12)
    b.hmr(ni, m)
    b.free(ni)
    return O.DivisionRecord(id(b), tuple(qw), tuple(rw), old_r, adj_r, m, 2048)


def reverse_pair_fused0(b, O, s, a, U, V, fused0_masks, counts):
    from r2_early import sequential
    tensor=O.A.tensor24(2048)
    sequential(b,O,s,a,U,V)
    # Pay forward fused0 masks: m_t1 = A*Y (V is now Y), m_t2 = A*X (U is now X), all in native_place!
    m_t1, m_t2 = fused0_masks
    phase_product(b, a, V, m_t1, tensor)
    b.free(m_t1)
    phase_product(b, a, U, m_t2, tensor)
    b.free(m_t2)
    counts['shared_terminal_fused0'] += 1


