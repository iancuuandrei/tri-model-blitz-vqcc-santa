# SPDX-License-Identifier: Apache-2.0
"""Council 7 (neon_tower): Complete in-place reversible local circuit for m=3 (h6 <-> h9).
Handles all four partition shapes (3), (2,1), (1,2), (1,1,1), repeated padding zeros
(0,0,0) and (0,0,x), cancelling residues (g1+g2+g3=0, partial cancellations), and arbitrary
GF(4096) numerators with zero classical branching, <= 36 clean ancillas, and exact inverse.
"""
from contextlib import contextmanager
from gf_gates import (
    TowerSim, CX_SQ8, CX_SQRT8, CX_SQ64, CX_AS64, HMR_AS64_SQ, HMR_M8, HMR_M64,
    GF8_TERMS, bits, m8, m64, sq64, linear_cx_ops,
)
from m2_circuit import _nonzero3_into, _cond_or_one

# Precompute linear maps for fold3_F (etas = 1, 6, 3):
# Step 0: eta=1, c2_0 = d2
# Step 1: eta=6, c2_1 = d2^2 ^ d2  (5-dim image in GF(64))
# Step 2: eta=3, c2_2 = c2_1^2 ^ 6*c2_1  (4-dim image in GF(64))
def _c2_step1(x):
    return sq64(x) ^ x

def _c2_step2(x):
    y = _c2_step1(x)
    return sq64(y) ^ m64(6, y)

# Precompute exact HMR payment tables for each fold3_F step!
# Step with constant eta:
#   a1 = c2 ^ eta, b0 = eta^2 ^ eta*c2 ^ c1
#   c1_new = b0^2 ^ eta*(c0 ^ a1*b0)
#   c0_new = c0^2 ^ eta*(c0 * b0)
# Notice each output bit is an affine + quadratic polynomial in (c0 (6b), c1 (6b), d2 (6b))!
def _fold_step_hmr_table(eta, c2_fn, out_bits=6):
    # Input vector x = (c0: 0..5, c1: 6..11, d2: 12..17) -> 18 bits!
    eta2 = sq64(eta)
    def eval_step(c0, c1, d2):
        c2 = c2_fn(d2)
        a1 = c2 ^ eta
        b0 = eta2 ^ m64(eta, c2) ^ c1
        c1_n = sq64(b0) ^ m64(eta, c0 ^ m64(a1, b0))
        c0_n = sq64(c0) ^ m64(eta, m64(c0, b0))
        return c0_n, c1_n
    # Extract exact ANF (const, linear[18], quad[(i,j)]) for each output bit of c0_n and c1_n!
    base0, base1 = eval_step(0, 0, 0)
    sing0 = []; sing1 = []
    for i in range(18):
        args = [0, 0, 0]; args[i // 6] = 1 << (i % 6)
        v0, v1 = eval_step(*args)
        sing0.append(v0 ^ base0); sing1.append(v1 ^ base1)
    quad0 = [[[] for _ in range(out_bits)] for _ in range(1)]
    # Build per-bit (const, lin_list, quad_list)
    def build(is_c1):
        base = base1 if is_c1 else base0
        sing = sing1 if is_c1 else sing0
        res = []
        for k in range(out_bits):
            const = (base >> k) & 1
            lins = [i for i in range(18) if (sing[i] >> k) & 1]
            quads = []
            for i in range(18):
                for j in range(i + 1, 18):
                    args = [0, 0, 0]
                    args[i // 6] ^= 1 << (i % 6)
                    args[j // 6] ^= 1 << (j % 6)
                    v0, v1 = eval_step(*args)
                    v = v1 if is_c1 else v0
                    qbit = ((v ^ base ^ sing[i] ^ sing[j]) >> k) & 1
                    if qbit:
                        quads.append((i, j))
            res.append((const, tuple(lins), tuple(quads)))
        return tuple(res)
    t0, t1 = build(False), build(True)
    # Self-verify on random samples
    for c0, c1, d2 in [(0,0,0), (7,13,29), (63,42,19), (1,0,8), (37,51,62)]:
        e0, e1 = eval_step(c0, c1, d2)
        vec = c0 | (c1 << 6) | (d2 << 12)
        for exp, tab in ((e0, t0), (e1, t1)):
            got = 0
            for k, (co, lins, quads) in enumerate(tab):
                b = co
                for i in lins: b ^= (vec >> i) & 1
                for i, j in quads: b ^= ((vec >> i) & 1) & ((vec >> j) & 1)
                got |= b << k
            assert got == (exp & ((1 << out_bits) - 1))
    return t0, t1

FOLD_HMR_0 = _fold_step_hmr_table(1, lambda x: x, 6)
FOLD_HMR_1 = _fold_step_hmr_table(6, _c2_step1, 6)
FOLD_HMR_2 = _fold_step_hmr_table(3, _c2_step2, 3)

# Linear CX map for c2_1 = d2^2 ^ d2 (into 6-bit zero wire) and c2_2 (into 6-bit zero wire)
def _linear_xor_matrix(n_in, n_out, fn):
    pairs = []
    for i in range(n_in):
        img = fn(1 << i)
        for j in range(n_out):
            if (img >> j) & 1:
                pairs.append((i, j))
    return tuple(pairs)

MAT_C2_1 = _linear_xor_matrix(6, 6, _c2_step1)
MAT_C2_2 = _linear_xor_matrix(6, 6, _c2_step2)

# Precompute lo3-only (12 CCX) and hi3-only (12 CCX) GF(64) multiplication helpers!
# Recall (v1 + beta*u1)(v2 + beta*u2) = (v1*v2 + u1*u2) + beta*(u1*v2 + v1*u2 + u1*u2)
# hi3 = u1*(v2 + u2) + v1*u2  (ONLY 2 GF(8) multiplies = 12 CCX!)
def _mul64_lo3_acc(sim, a, b, out3):
    sim.mul8_acc(a[:3], b[:3], out3)
    sim.mul8_acc(a[3:], b[3:], out3)

def _mul64_hi3_acc(sim, a, b, out3):
    # u1*(v2 ^ u2) ^ v1*u2
    sim.cx_word(b[3:], b[:3])
    sim.mul8_acc(a[3:], b[:3], out3)
    sim.cx_word(b[3:], b[:3])
    sim.mul8_acc(a[:3], b[3:], out3)

def _hmr_mul64_lo3(sim, a, b, out3):
    for k, z in enumerate(out3):
        sim.measure(z)
        for i, j in HMR_M64[k]:
            sim.pay(a[i], b[j])
        sim.finish_measure()

def _hmr_mul64_hi3(sim, a, b, out3):
    for k, z in enumerate(out3):
        sim.measure(z)
        for i, j in HMR_M64[k + 3]:
            sim.pay(a[i], b[j])
        sim.finish_measure()

def _fold_step_compute(sim, c0, c1, d2, eta, c2_mat, out0, out1, lo3_only=False):
    """Compute one fold3_F step into clean (out0, out1) (6 or 3 bits each)."""
    eta2 = sq64(eta)
    c2_tmp = None
    if c2_mat is None:
        c2 = d2
    else:
        c2_tmp = sim.alloc(6)
        for s, d in c2_mat:
            sim.cx(d2[s], c2_tmp[d])
        c2 = c2_tmp

    # Form b0 = eta^2 ^ eta*c2 ^ c1 in-place on c1, and a1 = c2 ^ eta in-place on c2
    scale_eta = linear_cx_ops(6, lambda x: m64(eta, x)) if eta != 1 else []
    if scale_eta:
        sim.apply_linear(c2, scale_eta)
    sim.cx_word(c2, c1)
    if scale_eta:
        sim.apply_linear(c2, scale_eta[::-1])
    for i in bits(eta2):
        sim.x(c1[i])
    for i in bits(eta):
        sim.x(c2[i])
    # Now c2 holds a1, c1 holds b0!

    if not lo3_only:
        # out1 = b0^2 ^ eta*(c0 ^ a1*b0), out0 = c0^2 ^ eta*(c0*b0)
        sim.mul64_acc(c2, c1, out1)
        sim.cx_word(c0, out1)
        if scale_eta:
            sim.apply_linear(out1, scale_eta)
        sim.apply_linear(c1, CX_SQ64)
        sim.cx_word(c1, out1)
        sim.apply_linear(c1, CX_SQ64[::-1])

        sim.mul64_acc(c0, c1, out0)
        if scale_eta:
            sim.apply_linear(out0, scale_eta)
        sim.apply_linear(c0, CX_SQ64)
        sim.cx_word(c0, out0)
        sim.apply_linear(c0, CX_SQ64[::-1])
    else:
        # eta = 3 in GF(8): lo3(eta * x) = eta * lo3(x), lo3(x^2) = vx^2 ^ ux^2!
        scale_eta8 = linear_cx_ops(3, lambda x: m8(eta, x))
        _mul64_lo3_acc(sim, c2, c1, out1)
        sim.cx_word(c0[:3], out1)
        sim.apply_linear(out1, scale_eta8)
        # Add lo3(b0^2) = b0_lo^2 ^ b0_hi^2
        for sub in (c1[:3], c1[3:]):
            sim.apply_linear(sub, CX_SQ8)
            sim.cx_word(sub, out1)
            sim.apply_linear(sub, CX_SQ8[::-1])

        _mul64_lo3_acc(sim, c0, c1, out0)
        sim.apply_linear(out0, scale_eta8)
        for sub in (c0[:3], c0[3:]):
            sim.apply_linear(sub, CX_SQ8)
            sim.cx_word(sub, out0)
            sim.apply_linear(sub, CX_SQ8[::-1])

    # Restore c2 and c1
    for i in bits(eta):
        sim.x(c2[i])
    for i in bits(eta2):
        sim.x(c1[i])
    if scale_eta:
        sim.apply_linear(c2, scale_eta)
    sim.cx_word(c2, c1)
    if scale_eta:
        sim.apply_linear(c2, scale_eta[::-1])

    if c2_tmp is not None:
        for s, d in c2_mat:
            sim.cx(d2[s], c2_tmp[d])
        for b in c2_tmp:
            sim.release(b)

def _fold_step_hmr(sim, c0, c1, d2, out0, out1, tab0, tab1):
    wires = list(c0) + list(c1) + list(d2)
    for out, tab in ((out0, tab0), (out1, tab1)):
        for z, (co, lins, quads) in zip(out, tab, strict=True):
            sim.measure(z)
            if co:
                sim.pending ^= sim.one
            for i in lins:
                sim.pay(wires[i])
            for i, j in quads:
                sim.pay(wires[i], wires[j])
            sim.finish_measure()

def compute_F3(sim, d0, d1, d2, f0, f1, uncompute_f=False):
    """Compute (f0, f1) = F(Z) non-top coeffs via 3-step additive fold (84 CCX, <=36 peak ancillas).
    If uncompute_f=True, HMR-uncomputes (f0, f1) using the exact same 60-CCX intermediate ladder.
    """
    c0_1 = sim.alloc(6)
    c1_1 = sim.alloc(6)
    _fold_step_compute(sim, d0, d1, d2, 1, None, c0_1, c1_1, lo3_only=False)

    c0_2 = sim.alloc(6)
    c1_2 = sim.alloc(6)
    _fold_step_compute(sim, c0_1, c1_1, d2, 6, MAT_C2_1, c0_2, c1_2, lo3_only=False)

    if not uncompute_f:
        _fold_step_compute(sim, c0_2, c1_2, d2, 3, MAT_C2_2, f0, f1, lo3_only=True)
    else:
        _fold_step_hmr(sim, c0_2, c1_2, d2, f0, f1, *FOLD_HMR_2)

    _fold_step_hmr(sim, c0_1, c1_1, d2, c0_2, c1_2, *FOLD_HMR_1)
    _fold_step_hmr(sim, d0, d1, d2, c0_1, c1_1, *FOLD_HMR_0)

# Translate D(Y) = Y^3 + d2*Y^2 + d1*Y + d0 in place by s = beta * u (u is 3-bit GF(8) wire!).
# Self-inverse (characteristic 2)! Costs 30 CCX, 0 ancillas!
def _translate_by_beta_u_inplace(sim, d0, d1, d2, u):
    # s = (0, u) = beta*u; s^2 = (u^2, u^2) = (beta+1)*u^2; s^3 = (u^3, 0)
    # 1. d0 ^= d1 * s = (b1*u, (a1^b1)*u)
    a1, b1 = d1[:3], d1[3:]
    sim.mul8_acc(b1, u, d0[:3])
    sim.cx_word(b1, a1)
    sim.mul8_acc(a1, u, d0[3:])
    sim.cx_word(b1, a1)
    # 2. d0 ^= d2 * s^2 = ((a2^b2)*u^2, a2*u^2)
    a2, b2 = d2[:3], d2[3:]
    sim.apply_linear(u, CX_SQ8)
    sim.cx_word(b2, a2)
    sim.mul8_acc(a2, u, d0[:3])
    sim.cx_word(b2, a2)
    sim.mul8_acc(a2, u, d0[3:])
    # 3. d1 ^= s^2 = (u^2, u^2)  (u currently holds u^2!)
    sim.cx_word(u, d1[:3])
    sim.cx_word(u, d1[3:])
    sim.apply_linear(u, CX_SQ8[::-1])
    # 4. d0[:3] ^= u^3 (u^3 = u * u^2): note u^3 in GF(8) has degree 2 in u? Check!
    # Wait: u^3 = (u0 + u1*a + u2*a^2)(u0 + u1*a^2 + u2*(a+a^2)) has degree <= 2!
    # Let's compute u^3 via ANF (at most 3 CCX instead of 6 CCX!!)!
    _xor_cube8(sim, u, d0[:3])
    # 5. d2[3:] ^= u
    sim.cx_word(u, d2[3:])

def _build_cube8_anf():
    tbl = [m8(x, m8(x, x)) for x in range(8)]
    anf = list(tbl)
    for i in range(3):
        for m in range(8):
            if (m >> i) & 1:
                anf[m] ^= anf[m ^ (1 << i)]
    assert anf[0] == 0 and anf[7] == 0 # degree <= 2!
    return tuple(anf)

CUBE8_ANF = _build_cube8_anf()

def _xor_cube8(sim, u, out3):
    for i in range(3):
        for k in bits(CUBE8_ANF[1 << i]):
            sim.cx(u[i], out3[k])
    for i, j, m in ((0, 1, 3), (0, 2, 5), (1, 2, 6)):
        ks = bits(CUBE8_ANF[m])
        if not ks: continue
        lead, *rest = ks
        for p in rest: sim.cx(out3[lead], out3[p])
        sim.ccx(u[i], u[j], out3[lead])
        for p in reversed(rest): sim.cx(out3[lead], out3[p])

# 3-bit unsigned comparator: dst ^= [a < b] (purely in GF(2), 5 CCX, 0-T HMR intermediates)
# a < b <=> (~a2 & b2) ^ (eq2 & ~a1 & b1) ^ (eq2 & eq1 & ~a0 & b0)
def _lt3_into(sim, a, b, dst):
    sim.x(a[2]); sim.ccx(a[2], b[2], dst); sim.x(a[2])
    sim.cx(b[2], a[2]); sim.x(a[2]) # a[2] = eq2
    sim.x(a[1])
    with sim.and_bit(a[2], a[1]) as t1:
        sim.ccx(t1, b[1], dst)
    sim.x(a[1])
    sim.cx(b[1], a[1]); sim.x(a[1]) # a[1] = eq1
    with sim.and_bit(a[2], a[1]) as eq21:
        sim.x(a[0])
        with sim.and_bit(eq21, a[0]) as t0:
            sim.ccx(t0, b[0], dst)
        sim.x(a[0])
    sim.x(a[1]); sim.cx(b[1], a[1])
    sim.x(a[2]); sim.cx(b[2], a[2])

# Evaluate F(k) = k^3 ^ f2*k^2 ^ f1*k ^ f0 in-place on f0 (0 T, pure CX/X!), test [f0 == 0], restore!
@contextmanager
def _eval_F3_is_zero(sim, f0, f1, f2, k):
    k2 = m8(k, k)
    k3 = m8(k, k2)
    def toggle():
        if k:
            ops1 = linear_cx_ops(3, lambda x: m8(k, x))
            ops2 = linear_cx_ops(3, lambda x: m8(k2, x))
            if ops1: sim.apply_linear(f1, ops1)
            sim.cx_word(f1, f0)
            if ops1: sim.apply_linear(f1, ops1[::-1])
            if ops2: sim.apply_linear(f2, ops2)
            sim.cx_word(f2, f0)
            if ops2: sim.apply_linear(f2, ops2[::-1])
            for i in bits(k3): sim.x(f0[i])
    toggle()
    with sim.is_eq_const(f0, 0) as z:
        toggle()
        yield z
        toggle()
    toggle()

# Evaluate E(v) = v^3 ^ e2*v^2 ^ e1*v ^ e0 in-place on e0 (0 T, pure CX/X!) for v in 1..7,
# test [e0 == 0] & not_3, XOR v into dst3!
def _find_v_piv_into(sim, e0, e1, e2, not_3, dst3):
    for v in range(1, 8):
        v2 = m8(v, v)
        v3 = m8(v, v2)
        ops1 = linear_cx_ops(3, lambda x: m8(v, x)) if v != 1 else []
        ops2 = linear_cx_ops(3, lambda x: m8(v2, x)) if v2 != 1 else []
        def toggle():
            for off in (0, 3):
                if ops1: sim.apply_linear(e1[off:off+3], ops1)
                sim.cx_word(e1[off:off+3], e0[off:off+3])
                if ops1: sim.apply_linear(e1[off:off+3], ops1[::-1])
                if ops2: sim.apply_linear(e2[off:off+3], ops2)
                sim.cx_word(e2[off:off+3], e0[off:off+3])
                if ops2: sim.apply_linear(e2[off:off+3], ops2[::-1])
            for i in bits(v3): sim.x(e0[i])
        toggle()
        for b in e0: sim.x(b)
        with sim.multi_and([not_3] + list(e0)) as hit:
            for i in bits(v):
                sim.cx(hit, dst3[i])
        for b in e0: sim.x(b)
        toggle()

def _compute_u_piv_into(sim, f0, f1, f2, is_111, u_piv):
    """XOR u_piv into u_piv (3 wires): f2 if ~is_111 else smallest root of F(Z)=0 in 0..5."""
    # If ~is_111: u_piv ^= f2
    sim.x(is_111)
    sim.ccx_word(is_111, f2, u_piv)
    sim.x(is_111)
    # If is_111: find smallest k in 0..5 with F(k) == 0
    # none[0] = is_111; none[k+1] = none[k] & (~hit_k)
    nones = [is_111]
    for k in range(6):
        with _eval_F3_is_zero(sim, f0, f1, f2, k) as hk:
            if k >= 1:
                with sim.and_bit(nones[-1], hk) as fk:
                    for i in bits(k):
                        sim.cx(fk, u_piv[i])
            if k < 5:
                sim.x(hk)
                nxt = sim.alloc()
                sim.ccx(nones[-1], hk, nxt)
                sim.x(hk)
                nones.append(nxt)
    # Uncompute nones[5..1] in reverse using HMR!
    for k in range(4, -1, -1):
        nxt = nones.pop()
        with _eval_F3_is_zero(sim, f0, f1, f2, k) as hk:
            sim.x(hk)
            sim.remove_and(nxt, nones[-1], hk)
            sim.x(hk)

# Modified _compute_s_from_d for Phase E of m=3:
# When is_111=1, outputs exact x_2 of the split quadratic (e0, e1).
# When is_111=0, outputs (sqrt8(f1), 0) = beta * u_rem!
# Splits x into x_hi (3b) and x_lo (3b) when compact=True so peak ancillas stay <= 36!
def _compute_s12(sim, e0, e1, inv_e1, is_111, f1, s12, uncompute_s=False, compact=True):
    c = sim.alloc(6)
    sim.apply_linear(inv_e1, CX_SQ64)
    sim.mul64_acc(e0, inv_e1, c)
    sim.apply_linear(inv_e1, CX_SQ64[::-1])
    sim.apply_linear(c, CX_AS64)

    b1 = e1[3:6]
    if not compact:
        x = sim.alloc(6)
        sim.mul64_acc(e1, c, x)
        sim.x(b1[2])
        m1 = sim.alloc(); sim.ccx(b1[2], b1[1], m1)
        sim.cx(m1, b1[2])
        m0 = sim.alloc(); sim.ccx(b1[2], b1[0], m0)
        sim.cx(m1, b1[2]); sim.x(b1[2])
        flip = sim.alloc()
        sim.ccx(b1[2], x[5], flip); sim.ccx(m1, x[4], flip); sim.ccx(m0, x[3], flip)

        sim.apply_linear(f1, CX_SQRT8)
        if not uncompute_s:
            sim.ccx_word(is_111, x, s12)
            sim.x(is_111); sim.ccx_word(is_111, f1, s12[3:6]); sim.x(is_111)
            sim.ccx_word(flip, e1, s12)
        else:
            for k in range(3):
                sim.measure(s12[k]); sim.pay(is_111, x[k]); sim.pay(flip, e1[k]); sim.finish_measure()
            for k in range(3, 6):
                sim.measure(s12[k]); sim.pay(is_111, x[k]); sim.pay(f1[k - 3]); sim.pay(is_111, f1[k - 3]); sim.pay(flip, e1[k]); sim.finish_measure()
        sim.apply_linear(f1, CX_SQRT8[::-1])

        sim.measure(flip); sim.pay(b1[2], x[5]); sim.pay(m1, x[4]); sim.pay(m0, x[3]); sim.finish_measure()
        sim.x(b1[2]); sim.cx(m1, b1[2]); sim.remove_and(m0, b1[2], b1[0])
        sim.cx(m1, b1[2]); sim.remove_and(m1, b1[2], b1[1]); sim.x(b1[2])
        sim.hmr_mul64(e1, c, x)
    else:
        # Step 1: x_hi (3b) + flip (3b) -> peak +12 instead of +15!
        x_hi = sim.alloc(3)
        _mul64_hi3_acc(sim, e1, c, x_hi)
        sim.x(b1[2])
        m1 = sim.alloc(); sim.ccx(b1[2], b1[1], m1)
        sim.cx(m1, b1[2])
        m0 = sim.alloc(); sim.ccx(b1[2], b1[0], m0)
        sim.cx(m1, b1[2]); sim.x(b1[2])
        flip = sim.alloc()
        sim.ccx(b1[2], x_hi[2], flip); sim.ccx(m1, x_hi[1], flip); sim.ccx(m0, x_hi[0], flip)

        sim.apply_linear(f1, CX_SQRT8)
        if not uncompute_s:
            sim.ccx_word(is_111, x_hi, s12[3:6])
            sim.x(is_111); sim.ccx_word(is_111, f1, s12[3:6]); sim.x(is_111)
            sim.ccx_word(flip, e1, s12)
        else:
            # First undo flip contribution on s12[0:3] and HMR-uncompute s12[3:6]!
            sim.ccx_word(flip, e1[0:3], s12[0:3])
            for k in range(3):
                sim.measure(s12[k + 3])
                sim.pay(is_111, x_hi[k])
                sim.pay(f1[k]); sim.pay(is_111, f1[k])
                sim.pay(flip, e1[k + 3])
                sim.finish_measure()
        sim.apply_linear(f1, CX_SQRT8[::-1])

        sim.measure(flip); sim.pay(b1[2], x_hi[2]); sim.pay(m1, x_hi[1]); sim.pay(m0, x_hi[0]); sim.finish_measure()
        sim.x(b1[2]); sim.cx(m1, b1[2]); sim.remove_and(m0, b1[2], b1[0])
        sim.cx(m1, b1[2]); sim.remove_and(m1, b1[2], b1[1]); sim.x(b1[2])
        _hmr_mul64_hi3(sim, e1, c, x_hi)

        # Step 2: x_lo (3b) -> handle s12[0:3]!
        x_lo = sim.alloc(3)
        _mul64_lo3_acc(sim, e1, c, x_lo)
        if not uncompute_s:
            sim.ccx_word(is_111, x_lo, s12[0:3])
        else:
            for k in range(3):
                sim.measure(s12[k]); sim.pay(is_111, x_lo[k]); sim.finish_measure()
        _hmr_mul64_lo3(sim, e1, c, x_lo)

    for z, pairs in zip(c, HMR_AS64_SQ, strict=True):
        sim.measure(z)
        for i, j in pairs:
            sim.pay(e0[i], inv_e1[j])
        sim.finish_measure()

def _scale12_cond_inplace(sim, w12, ctrl, w_fwd, w_inv, compact=True):
    """Scale w12 in place by (w_fwd if ctrl else 1), using (w_inv if ctrl else 1) for HMR.
    When compact=True, never holds q_fwd and q_inv simultaneously (+12 peak ancillas instead of +18!).
    """
    if not compact:
        with _cond_or_one(sim, ctrl, w_fwd) as q_fwd, _cond_or_one(sim, ctrl, w_inv) as q_inv:
            sim.scale12_by_6_inplace(w12, q_fwd, q_inv, half_tmp=False)
    else:
        for sl in (slice(0, 6), slice(6, 12)):
            tmp = sim.alloc(6)
            with _cond_or_one(sim, ctrl, w_fwd) as q_fwd:
                sim.mul64_acc(q_fwd, w12[sl], tmp)
            for a, b in zip(w12[sl], tmp, strict=True):
                sim.swap_wires(a, b)
            with _cond_or_one(sim, ctrl, w_inv) as q_inv:
                sim.hmr_mul64(q_inv, w12[sl], tmp)

def _compute_raw_Q1(sim, d0, e0, e1, raw_Q):
    """raw_Q ^= e0 ^ d0^2 ^ (e1 * d0)."""
    sim.cx_word(e0, raw_Q)
    sim.apply_linear(d0, CX_SQ64)
    sim.cx_word(d0, raw_Q)
    sim.apply_linear(d0, CX_SQ64[::-1])
    sim.mul64_acc(e1, d0, raw_Q)

def _hmr_raw_Q1(sim, d0, e0, e1, raw_Q):
    sim.apply_linear(d0, CX_SQ64)
    # Wait: d0 appears both as d0^2 (linear) and in e1 * d0 (bilinear)!
    # Easier: compute SQ64 linear bit map directly so d0 stays untouched!
    sim.apply_linear(d0, CX_SQ64[::-1])
    for k in range(6):
        sim.measure(raw_Q[k])
        sim.pay(e0[k])
        for i in range(6):
            if (sq64(1 << i) >> k) & 1:
                sim.pay(d0[i])
        for i, j in HMR_M64[k]:
            sim.pay(e1[i], d0[j])
        sim.finish_measure()

def _flags_from_u(sim, u0, u1, u2, is_111, is_3, is_21, uncompute=False):
    """Compute or HMR-uncompute (is_111, is_3, is_21) from sorted (u0, u1, u2)."""
    # eq01 = [u0 == u1], eq12 = [u1 == u2]
    sim.cx_word(u0, u1)
    with sim.is_eq_const(u1, 0) as eq01:
        sim.cx_word(u0, u1)
        sim.cx_word(u1, u2)
        with sim.is_eq_const(u2, 0) as eq12:
            sim.cx_word(u1, u2)
            if not uncompute:
                sim.ccx(eq01, eq12, is_3)
                sim.x(eq12)
                sim.ccx(eq01, eq12, is_21)
                sim.x(eq01)
                sim.ccx(eq01, eq12, is_111)
                sim.x(eq01); sim.x(eq12)
            else:
                sim.measure(is_3)
                sim.pay(eq01, eq12)
                sim.finish_measure()

                sim.measure(is_21)
                sim.pay(eq01); sim.pay(eq01, eq12)
                sim.finish_measure()

                sim.measure(is_111)
                sim.pending ^= sim.one
                sim.pay(eq01); sim.pay(eq12); sim.pay(eq01, eq12)
                sim.finish_measure()
            sim.cx_word(u1, u2)
        sim.cx_word(u1, u2)
        sim.cx_word(u0, u1)
    sim.cx_word(u0, u1)

def m3_forward(sim, d0, d1, d2, n0, n1, n2, compact=True):
    """Complete in-place h6 -> h9 on a 3-slot group (<= 36 clean ancillas when compact=True)."""
    # Phase A: Compute (f0, f1) via 3-step additive fold
    f0 = sim.alloc(3)
    f1 = sim.alloc(3)
    compute_F3(sim, d0, d1, d2, f0, f1, uncompute_f=False)

    # Phase B: Classify shape from (f0, f1, f2=d2[3:6])
    f2 = d2[3:6]
    disc = sim.alloc(3)
    sim.cx_word(f0, disc)
    sim.mul8_acc(f1, f2, disc)
    is_111 = sim.alloc()
    _nonzero3_into(sim, disc, is_111)
    # 0-T HMR uncompute disc = f0 ^ (f1 * f2)
    for k in range(3):
        sim.measure(disc[k])
        sim.pay(f0[k])
        for i, j in HMR_M8[k]:
            sim.pay(f1[i], f2[j])
        sim.finish_measure()

    # is_3 = (~is_111) & [f1 == f2^2]
    is_3 = sim.alloc()
    sim.apply_linear(f2, CX_SQ8)
    sim.cx_word(f2, f1)
    with sim.is_eq_const(f1, 0) as eq_f1:
        sim.cx_word(f2, f1)
        sim.apply_linear(f2, CX_SQ8[::-1])
        sim.x(is_111)
        sim.ccx(is_111, eq_f1, is_3)
        sim.x(is_111)
        sim.apply_linear(f2, CX_SQ8)
        sim.cx_word(f2, f1)
    sim.cx_word(f2, f1)
    sim.apply_linear(f2, CX_SQ8[::-1])

    # is_21 = (~is_111) & (~is_3) & [sqrt8(f1) < f2]
    is_21 = sim.alloc()
    cmp_bit = sim.alloc()
    sim.apply_linear(f1, CX_SQRT8)
    _lt3_into(sim, f1, f2, cmp_bit)
    sim.apply_linear(f1, CX_SQRT8[::-1])
    # Note is_111 and is_3 are disjoint, so (~is_111 & ~is_3) = 1 ^ is_111 ^ is_3!
    sim.cx(is_3, is_111); sim.x(is_111)
    sim.ccx(is_111, cmp_bit, is_21)
    sim.x(is_111); sim.cx(is_3, is_111)
    sim.apply_linear(f1, CX_SQRT8)
    _lt3_into(sim, f1, f2, cmp_bit)
    sim.apply_linear(f1, CX_SQRT8[::-1])
    sim.release(cmp_bit)

    # Phase C: Compute s0 = (u_piv, (~is_3) & v_piv) (6 bits)
    s0 = sim.alloc(6)
    _compute_u_piv_into(sim, f0, f1, f2, is_111, s0[3:6])
    _translate_by_beta_u_inplace(sim, d0, d1, d2, s0[3:6])
    sim.x(is_3) # is_3 now holds not_3!
    _find_v_piv_into(sim, d0, d1, d2, is_3, s0[0:3])
    sim.x(is_3)
    _translate_by_beta_u_inplace(sim, d0, d1, d2, s0[3:6])

    # Phase D: Unified 1-root peel-off of s0 on Locator (d0, d1, d2) and Numerator (n0, n1, n2)
    sim.cx_word(s0, d2)
    sim.mul64_acc(s0, d2, d1)
    sim.mul64_acc(s0, d1, d0)
    sim.cx_word(s0, d0)
    # Now d0 = w0 (pre-rotation), d1 = e0, d2 = e1!

    sim.mul64_12_acc(s0, n2, n1)
    sim.mul64_12_acc(s0, n1, n0)

    # Immediately HMR-uncompute s0 from (d0=w0, is_3) to free 6 ancillas before scaling n0!
    # s0[3..5] = d0[3..5], s0[0..2] = (~is_3) & d0[0..2]
    for k in range(3):
        sim.measure(s0[k])
        sim.pay(d0[k]); sim.pay(is_3, d0[k])
        sim.finish_measure()
    for k in range(3, 6):
        sim.measure(s0[k])
        sim.pay(d0[k])
        sim.finish_measure()

    # Scale n0 by 1 / Q1 where Q1 = (~is_3) ? (e0 ^ d0^2 ^ e1*d0) : 1
    # Live ancillas here: f0(3)+f1(3)+is_111(1)+is_3(1)+is_21(1) = 9!
    # raw_Q(6) + Q1(6) + inv64(compact=True)(9) + tmp(6) = 27 => peak 9 + 27 = 36 <= 36!
    raw_Q = sim.alloc(6)
    _compute_raw_Q1(sim, d0, d1, d2, raw_Q)
    sim.x(is_3) # not_3
    with _cond_or_one(sim, is_3, raw_Q) as Q1:
        with sim.inv64_wire(Q1, compact=compact) as inv_Q1:
            sim.scale12_by_6_inplace(n0, inv_Q1, Q1, half_tmp=compact)
        # Update n2 and n1 while not_3 is flipped:
        sim.ccx_word(is_3, n0, n2)
        t6 = sim.alloc(6)
        sim.cx_word(d2, d0)
        sim.ccx_word(is_3, d0, t6)
        sim.cx_word(d2, d0)
        sim.mul64_12_acc(t6, n0, n1)
        sim.cx_word(d2, d0)
        for k in range(6):
            sim.remove_and(t6[k], is_3, d0[k])
        sim.cx_word(d2, d0)
    sim.x(is_3)
    _hmr_raw_Q1(sim, d0, d1, d2, raw_Q)

    # Phase E: Unified m=2 finish on slots (1, 2): (d1=e0, d2=e1, n1, n2) with split = is_111!
    # Live ancillas here: 9!
    s12 = sim.alloc(6) # 15 live
    with sim.inv64_wire(d2, compact=compact) as inv_e1: # +9 => 24 live
        _compute_s12(sim, d1, d2, inv_e1, is_111, f1, s12, uncompute_s=False, compact=compact)
        sim.mul64_12_acc(s12, n2, n1)
        _scale12_cond_inplace(sim, n1, is_111, inv_e1, d2, compact=compact)
        sim.ccx_word(is_111, n1, n2)

    sim.cx_word(s12, d2)
    sim.mul64_acc(s12, d2, d1)
    sim.cx_word(s12, d1)
    # 0-T HMR uncompute s12 from (w1=d1, is_111):
    for k in range(3):
        sim.measure(s12[k])
        sim.pay(is_111, d1[k])
        sim.finish_measure()
    for k in range(3, 6):
        sim.measure(s12[k])
        sim.pay(d1[k])
        sim.finish_measure()

    # Phase F: Rotate (0, 1, 2) -> (1, 2, 0) if is_21 == 1!
    # Right-to-left swaps: swap(0, 1), then swap(1, 2) maps (a, b, c) -> (b, a, c) -> (b, c, a)!
    sim.cswap_word(is_21, d0, d1)
    sim.cswap_word(is_21, d1, d2)
    sim.cswap_word(is_21, n0, n1)
    sim.cswap_word(is_21, n1, n2)

    # Uncompute (f0, f1) from (u0=d0[3:6], u1=d1[3:6], u2=d2[3:6]) for ONLY 6 CCX!
    u0, u1, u2 = d0[3:6], d1[3:6], d2[3:6]
    # f1 = u0*u1 ^ u0*u2 ^ u1*u2 -> 0-T HMR!
    for k in range(3):
        sim.measure(f1[k])
        for i, j in HMR_M8[k]:
            sim.pay(u0[i], u1[j])
            sim.pay(u0[i], u2[j])
            sim.pay(u1[i], u2[j])
        sim.finish_measure()
    # f0 = (u0 * u1) * u2 -> 6 CCX + 0-T HMR!
    p01 = sim.alloc(3)
    sim.mul8_acc(u0, u1, p01)
    sim.hmr_mul8(p01, u2, f0)
    sim.hmr_mul8(u0, u1, p01)

    # Uncompute (is_111, is_3, is_21) from (u0, u1, u2) for ONLY 4 CCX!
    _flags_from_u(sim, u0, u1, u2, is_111, is_3, is_21, uncompute=True)

def m3_inverse(sim, w0, w1, w2, n0, n1, n2, compact=True):
    """Exact in-place inverse h9 -> h6 on a 3-slot group."""
    u0, u1, u2 = w0[3:6], w1[3:6], w2[3:6]
    is_111 = sim.alloc()
    is_3 = sim.alloc()
    is_21 = sim.alloc()
    _flags_from_u(sim, u0, u1, u2, is_111, is_3, is_21, uncompute=False)

    # Compute (f0, f1) from (u0, u1, u2) for ONLY 18 CCX!
    f0 = sim.alloc(3)
    f1 = sim.alloc(3)
    p01 = sim.alloc(3)
    sim.mul8_acc(u0, u1, p01)
    sim.mul8_acc(p01, u2, f0)
    sim.cx_word(p01, f1)
    sim.hmr_mul8(u0, u1, p01)
    sim.cx_word(u0, u1)
    sim.mul8_acc(u1, u2, f1)
    sim.cx_word(u0, u1)

    # Reverse Phase F: unrotate if is_21 == 1: swap(1, 2), then swap(0, 1) maps (b, c, a) -> (a, b, c)
    sim.cswap_word(is_21, n1, n2)
    sim.cswap_word(is_21, n0, n1)
    sim.cswap_word(is_21, w1, w2)
    sim.cswap_word(is_21, w0, w1)

    # Reverse Phase E: undo m=2 on slots (1, 2)
    s12 = sim.alloc(6)
    sim.cx_word(w1[3:6], s12[3:6])
    sim.ccx_word(is_111, w1[0:3], s12[0:3])

    sim.cx_word(s12, w1)
    sim.mul64_acc(s12, w2, w1)
    sim.cx_word(s12, w2)
    # Now w1 = e0, w2 = e1!

    with sim.inv64_wire(w2, compact=compact) as inv_e1:
        sim.ccx_word(is_111, n1, n2)
        _scale12_cond_inplace(sim, n1, is_111, w2, inv_e1, compact=compact)
        sim.mul64_12_acc(s12, n2, n1)
        _compute_s12(sim, w1, w2, inv_e1, is_111, f1, s12, uncompute_s=True, compact=compact)

    # Reverse Phase D: undo 1-root peel-off of s0
    raw_Q = sim.alloc(6)
    _compute_raw_Q1(sim, w0, w1, w2, raw_Q)
    sim.x(is_3)
    with _cond_or_one(sim, is_3, raw_Q) as Q1:
        t6 = sim.alloc(6)
        sim.cx_word(w2, w0)
        sim.ccx_word(is_3, w0, t6)
        sim.cx_word(w2, w0)
        sim.mul64_12_acc(t6, n0, n1)
        sim.cx_word(w2, w0)
        for k in range(6):
            sim.remove_and(t6[k], is_3, w0[k])
        sim.cx_word(w2, w0)
        sim.ccx_word(is_3, n0, n2)
        with sim.inv64_wire(Q1, compact=compact) as inv_Q1:
            sim.scale12_by_6_inplace(n0, Q1, inv_Q1, half_tmp=compact)
    sim.x(is_3)
    _hmr_raw_Q1(sim, w0, w1, w2, raw_Q)

    # Reconstruct s0 from (w0, is_3) (3 CCX)
    s0 = sim.alloc(6)
    sim.cx_word(w0[3:6], s0[3:6])
    sim.x(is_3)
    sim.ccx_word(is_3, w0[0:3], s0[0:3])
    sim.x(is_3)

    sim.mul64_12_acc(s0, n1, n0)
    sim.mul64_12_acc(s0, n2, n1)

    sim.cx_word(s0, w0)
    sim.mul64_acc(s0, w1, w0)
    sim.mul64_acc(s0, w2, w1)
    sim.cx_word(s0, w2)
    # Now w0, w1, w2 hold exact original (d0, d1, d2)!

    # Reverse Phase C: uncompute s0[0:3] via E(v)==0, then uncompute s0[3:6] via u_piv
    _translate_by_beta_u_inplace(sim, w0, w1, w2, s0[3:6])
    sim.x(is_3)
    _find_v_piv_into(sim, w0, w1, w2, is_3, s0[0:3])
    sim.x(is_3)
    _translate_by_beta_u_inplace(sim, w0, w1, w2, s0[3:6])
    for b in s0[0:3]:
        sim.release(b)
    _compute_u_piv_into(sim, f0, f1, w2[3:6], is_111, s0[3:6])
    for b in s0[3:6]:
        sim.release(b)

    # Reverse Phase B: uncompute is_21, is_3, is_111 from (f0, f1, f2=w2[3:6])
    f2 = w2[3:6]
    cmp_bit = sim.alloc()
    sim.apply_linear(f1, CX_SQRT8)
    _lt3_into(sim, f1, f2, cmp_bit)
    sim.apply_linear(f1, CX_SQRT8[::-1])
    sim.cx(is_3, is_111); sim.x(is_111)
    sim.ccx(is_111, cmp_bit, is_21)
    sim.x(is_111); sim.cx(is_3, is_111)
    sim.apply_linear(f1, CX_SQRT8)
    _lt3_into(sim, f1, f2, cmp_bit)
    sim.apply_linear(f1, CX_SQRT8[::-1])
    sim.release(cmp_bit)
    sim.release(is_21)

    sim.apply_linear(f2, CX_SQ8)
    sim.cx_word(f2, f1)
    with sim.is_eq_const(f1, 0) as eq_f1:
        sim.cx_word(f2, f1)
        sim.apply_linear(f2, CX_SQ8[::-1])
        sim.x(is_111)
        sim.remove_and(is_3, is_111, eq_f1)
        sim.x(is_111)
        sim.apply_linear(f2, CX_SQ8)
        sim.cx_word(f2, f1)
    sim.cx_word(f2, f1)
    sim.apply_linear(f2, CX_SQ8[::-1])

    disc = sim.alloc(3)
    sim.cx_word(f0, disc)
    sim.mul8_acc(f1, f2, disc)
    _nonzero3_into(sim, disc, is_111)
    sim.release(is_111)
    for k in range(3):
        sim.measure(disc[k])
        sim.pay(f0[k])
        for i, j in HMR_M8[k]:
            sim.pay(f1[i], f2[j])
        sim.finish_measure()

    # Reverse Phase A: HMR-uncompute (f0, f1) from (d0, d1, d2) (60 CCX)!
    compute_F3(sim, w0, w1, w2, f0, f1, uncompute_f=True)
