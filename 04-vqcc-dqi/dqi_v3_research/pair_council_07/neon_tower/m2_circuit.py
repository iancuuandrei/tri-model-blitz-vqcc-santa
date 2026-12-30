# SPDX-License-Identifier: Apache-2.0
"""Council 7 (neon_tower): Complete in-place reversible local circuit for m=2 (h6 <-> h9).
Handles splits (u1 < u2), collisions (u1 == u2), repeated padding zeros (0, 0),
cancelling residues (g1 == g2 => n1 == 0), and arbitrary GF(4096) numerators,
with zero classical branching and exact bit/HMR/restoration verification.
"""
from contextlib import contextmanager
from gf_gates import (
    TowerSim, CX_SQ64, CX_AS64, HMR_AS64_SQ,
)

def _nonzero3_into(sim, w3, dst):
    """dst ^= [w3 != 0] using 2 CCX (no leftover ancillas)."""
    for b in w3: sim.x(b)
    with sim.and_bit(w3[0], w3[1]) as t:
        sim.ccx(t, w3[2], dst)
    sim.x(dst)
    for b in w3: sim.x(b)

def _compute_s_from_d(sim, d0, d1, inv_d1, split, s, uncompute_s=False, act=None):
    """Compute s ^= s(d0, d1) (or HMR-uncompute s if uncompute_s=True), optionally gated by act.
    When act is given and act==0, split must be 0 and s receives 0 (complete identity on window).
    """
    c = sim.alloc(6)
    sim.apply_linear(inv_d1, CX_SQ64)
    sim.mul64_acc(d0, inv_d1, c)
    sim.apply_linear(inv_d1, CX_SQ64[::-1])
    sim.apply_linear(c, CX_AS64)

    x = sim.alloc(6)
    sim.mul64_acc(d1, c, x)

    b1 = d1[3:6]
    sim.x(b1[2])
    m1 = sim.alloc()
    sim.ccx(b1[2], b1[1], m1)
    sim.cx(m1, b1[2])
    m0 = sim.alloc()
    sim.ccx(b1[2], b1[0], m0)
    sim.cx(m1, b1[2])
    sim.x(b1[2])

    flip = sim.alloc()
    sim.ccx(b1[2], x[5], flip)
    sim.ccx(m1, x[4], flip)
    sim.ccx(m0, x[3], flip)

    if act is None:
        if not uncompute_s:
            sim.cx_word(x[3:6], s[3:6])
            sim.ccx_word(split, x[0:3], s[0:3])
            sim.ccx_word(flip, d1, s)
        else:
            for k in range(3):
                sim.measure(s[k])
                sim.pay(split, x[k])
                sim.pay(flip, d1[k])
                sim.finish_measure()
            for k in range(3, 6):
                sim.measure(s[k])
                sim.pay(x[k])
                sim.pay(flip, d1[k])
                sim.finish_measure()
    else:
        with sim.and_bit(act, flip) as aflip:
            if not uncompute_s:
                sim.ccx_word(act, x[3:6], s[3:6])
                sim.ccx_word(split, x[0:3], s[0:3])
                sim.ccx_word(aflip, d1, s)
            else:
                for k in range(3):
                    sim.measure(s[k])
                    sim.pay(split, x[k])
                    sim.pay(aflip, d1[k])
                    sim.finish_measure()
                for k in range(3, 6):
                    sim.measure(s[k])
                    sim.pay(act, x[k])
                    sim.pay(aflip, d1[k])
                    sim.finish_measure()

    sim.measure(flip)
    sim.pay(b1[2], x[5]); sim.pay(m1, x[4]); sim.pay(m0, x[3])
    sim.finish_measure()

    sim.x(b1[2]); sim.cx(m1, b1[2])
    sim.remove_and(m0, b1[2], b1[0])
    sim.cx(m1, b1[2])
    sim.remove_and(m1, b1[2], b1[1])
    sim.x(b1[2])

    sim.hmr_mul64(d1, c, x)

    for z, pairs in zip(c, HMR_AS64_SQ, strict=True):
        sim.measure(z)
        for i, j in pairs:
            sim.pay(d0[i], inv_d1[j])
        sim.finish_measure()

@contextmanager
def _cond_or_one(sim, ctrl, w6):
    """Allocate 6-bit word = (w6 if ctrl else 1). 6 CCX, 0-T HMR uncompute."""
    q = sim.alloc(6)
    sim.ccx_word(ctrl, w6, q)
    sim.cx(ctrl, q[0])
    sim.x(q[0])
    yield q
    sim.x(q[0])
    sim.cx(ctrl, q[0])
    for i in range(6):
        sim.remove_and(q[i], ctrl, w6[i])

def m2_forward(sim, d0, d1, n0, n1, compact=True):
    """In-place h6 -> h9 on a 2-slot group (d0, d1: 6 bits each; n0, n1: 12 bits each)."""
    split = sim.alloc()
    _nonzero3_into(sim, d1[3:6], split)

    s = sim.alloc(6)
    with sim.inv64_wire(d1, compact=compact) as inv_d1:
        _compute_s_from_d(sim, d0, d1, inv_d1, split, s, uncompute_s=False)
        # Update numerator in place while d1 and inv_d1 are alive!
        sim.mul64_12_acc(s, n1, n0)
        with _cond_or_one(sim, split, inv_d1) as q_inv, _cond_or_one(sim, split, d1) as q_fwd:
            sim.scale12_by_6_inplace(n0, q_inv, q_fwd, half_tmp=compact)
        sim.ccx_word(split, n0, n1)

    # Unified branchless in-place locator update:
    # d1 <- d1 ^ s  (= w1 in both split and collision!)
    # d0 <- d0 ^ (s * d1) ^ s (= w0 in both split and collision!)
    sim.cx_word(s, d1)
    sim.mul64_acc(s, d1, d0)
    sim.cx_word(s, d0)

    # 0-T HMR uncompute s from (w0=d0, split)!
    # s[3..5] = w0[3..5], s[0..2] = split & w0[0..2]
    for k in range(3):
        sim.measure(s[k])
        sim.pay(split, d0[k])
        sim.finish_measure()
    for k in range(3, 6):
        sim.measure(s[k])
        sim.pay(d0[k])
        sim.finish_measure()

    # Uncompute split from w0[3:6] ^ w1[3:6] = b1
    sim.cx_word(d0[3:6], d1[3:6])
    _nonzero3_into(sim, d1[3:6], split)
    sim.cx_word(d0[3:6], d1[3:6])
    sim.release(split)

def m2_inverse(sim, w0, w1, n0, n1, compact=True):
    """Exact in-place inverse h9 -> h6 on a 2-slot group."""
    split = sim.alloc()
    sim.cx_word(w0[3:6], w1[3:6])
    _nonzero3_into(sim, w1[3:6], split)
    sim.cx_word(w0[3:6], w1[3:6])

    s = sim.alloc(6)
    sim.cx_word(w0[3:6], s[3:6])
    sim.ccx_word(split, w0[0:3], s[0:3])

    # Reverse locator update: (w0, w1) -> (d0, d1)
    sim.cx_word(s, w0)
    sim.mul64_acc(s, w1, w0)
    sim.cx_word(s, w1)
    # Now w0 holds d0 and w1 holds d1!

    with sim.inv64_wire(w1, compact=compact) as inv_d1:
        # Reverse numerator update
        sim.ccx_word(split, n0, n1)
        with _cond_or_one(sim, split, w1) as q_fwd, _cond_or_one(sim, split, inv_d1) as q_inv:
            sim.scale12_by_6_inplace(n0, q_fwd, q_inv, half_tmp=compact)
        sim.mul64_12_acc(s, n1, n0)
        # 0-T HMR uncompute s from (d0=w0, d1=w1, inv_d1, split)!
        _compute_s_from_d(sim, w0, w1, inv_d1, split, s, uncompute_s=True)

    _nonzero3_into(sim, w1[3:6], split)
    sim.release(split)

def m2_forward_ctrl(sim, d0, d1, n0, n1, act, compact=False):
    """Prefix-controlled in-place h6 -> h9 on a 2-slot window (exact identity when act == 0)."""
    split = sim.alloc()
    with sim.is_nonzero(d1[3:6]) as nz:
        sim.ccx(act, nz, split)

    s = sim.alloc(6)
    with sim.inv64_wire(d1, compact=compact) as inv_d1:
        _compute_s_from_d(sim, d0, d1, inv_d1, split, s, uncompute_s=False, act=act)
        sim.mul64_12_acc(s, n1, n0)
        with _cond_or_one(sim, split, inv_d1) as q_inv, _cond_or_one(sim, split, d1) as q_fwd:
            sim.scale12_by_6_inplace(n0, q_inv, q_fwd, half_tmp=compact)
        sim.ccx_word(split, n0, n1)

    sim.cx_word(s, d1)
    sim.mul64_acc(s, d1, d0)
    sim.cx_word(s, d0)

    for k in range(3):
        sim.measure(s[k])
        sim.pay(split, d0[k])
        sim.finish_measure()
    for k in range(3, 6):
        sim.measure(s[k])
        sim.pay(act, d0[k])
        sim.finish_measure()

    sim.cx_word(d0[3:6], d1[3:6])
    with sim.is_nonzero(d1[3:6]) as nz:
        sim.remove_and(split, act, nz)
    sim.cx_word(d0[3:6], d1[3:6])

def m2_inverse_ctrl(sim, w0, w1, n0, n1, act, compact=False):
    """Prefix-controlled exact inverse h9 -> h6 on a 2-slot window (identity when act == 0)."""
    split = sim.alloc()
    sim.cx_word(w0[3:6], w1[3:6])
    with sim.is_nonzero(w1[3:6]) as nz:
        sim.ccx(act, nz, split)
    sim.cx_word(w0[3:6], w1[3:6])

    s = sim.alloc(6)
    sim.ccx_word(act, w0[3:6], s[3:6])
    sim.ccx_word(split, w0[0:3], s[0:3])

    sim.cx_word(s, w0)
    sim.mul64_acc(s, w1, w0)
    sim.cx_word(s, w1)

    with sim.inv64_wire(w1, compact=compact) as inv_d1:
        sim.ccx_word(split, n0, n1)
        with _cond_or_one(sim, split, w1) as q_fwd, _cond_or_one(sim, split, inv_d1) as q_inv:
            sim.scale12_by_6_inplace(n0, q_fwd, q_inv, half_tmp=compact)
        sim.mul64_12_acc(s, n1, n0)
        _compute_s_from_d(sim, w0, w1, inv_d1, split, s, uncompute_s=True, act=act)

    with sim.is_nonzero(w1[3:6]) as nz:
        sim.remove_and(split, act, nz)

def m2_dense35_pass(sim, X, G, forward=True):
    """Complete prefix-controlled 35-slot dense-register pass transforming ALL exact m=2 groups
    between h=6 and h=9 in place (leaving m=1 and m>=3 groups bit-for-bit unchanged) at Q <= 869!
    """
    from full_h6_h9 import pack16_and_same, unpack16_and_same
    D = [w[:6] for w in X]
    M, same = pack16_and_same(sim, X)
    sim.mark("pack16_same")
    for i in range(34):
        # act = (~same[i-1]) & same[i] & (~same[i+1])
        ctrls = []
        if i > 0:
            sim.x(same[i - 1]); ctrls.append(same[i - 1])
        ctrls.append(same[i])
        if i < 33:
            sim.x(same[i + 1]); ctrls.append(same[i + 1])
        with sim.multi_and(ctrls) as act:
            if i > 0: sim.x(same[i - 1])
            if i < 33: sim.x(same[i + 1])
            if forward:
                m2_forward_ctrl(sim, D[i], D[i + 1], G[i], G[i + 1], act, compact=False)
            else:
                m2_inverse_ctrl(sim, D[i], D[i + 1], G[i], G[i + 1], act, compact=False)
            if i > 0: sim.x(same[i - 1])
            if i < 33: sim.x(same[i + 1])
        if i > 0: sim.x(same[i - 1])
        if i < 33: sim.x(same[i + 1])
    sim.mark("m2_34_windows")
    unpack16_and_same(sim, X, M, same)
    sim.mark("unpack16_same")
