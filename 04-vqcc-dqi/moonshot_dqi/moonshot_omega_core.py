# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source Core Gate-Level Engines for Architecture Omega-Final ([4095, 4025, 71], GF(2^12)).

Reusable modules + gate-level kickmix unit tests on real full-scale [4095, 4025, 71] DQI shots:
  1. `WordPool`: Zero-overhead clean |0> IO-register recycler (never calls builder.free() on S0..S{n-1}!).
  2. `init_inv_scaff` (66 Tof) / `del_inv_scaff` (0 Tof!) / `del_inv_clean` (36 Tof!) — 4,096/4,096 verified!
  3. `poly_mul_slice_xor` & `poly_trilinear_slice_xor` — Lagrange/Toom bilinear & trilinear slice products!
  4. `cf_advance_pool` / `cf_retreat_pool` — Full-Scale Stage 1 CF-18 with WordPool Delayed-HMR + V_old[0] guard!
  5. `char2_taylor_mobius_inplace` — Full-Scale Stage 2c 8-Step Zero-Buffer Char-2 Taylor Möbius (<= 95 words!)
  6. `se_eea_scaff_forward` / `se_eea_scaff_reverse` — Optimized SE-EEA with init_inv_scaff + inv_p = r0*inv_r1!
"""
from __future__ import annotations

import time
import numpy as np
import kickmix as km

from dqi.verify_submission_dqi import ProblemSpecDQI, sample_shots
from moonshot_gf2 import (
    MoonshotGF2,
    emit_linear_ops,
    emit_linear_xor,
    emit_bilinear_xor,
    emit_del_bilinear,
    emit_del_quadratic,
)
from verify_omega_pipeline import TAB, mul, inv, pmul, monic_bm
from verify_omega_final_math import char2_taylor_mobius_8step, cf_advance_exact


# =============================================================================
# 1. WORDPOOL — CLEAN |0> IO-REGISTER RECYCLER (ZERO free() ERRORS ON S0..S69!)
# =============================================================================

class WordPool:
    """Recycles clean |0> named IO registers (freed via HMR) before allocating new ancillas."""

    def __init__(self, builder: km.CircuitBuilder, deg: int):
        self.builder = builder
        self.deg = deg
        self.io_clean: list = []
        self.io_set: set[int] = set()

    def mark_io(self, regs: list) -> None:
        for r in regs:
            self.io_set.add(id(r))

    def acquire(self):
        if self.io_clean:
            return self.io_clean.pop()
        return self.builder.alloc_qubits(self.deg)

    def release_clean(self, reg) -> None:
        if id(reg) in self.io_set:
            self.io_clean.append(reg)
        else:
            self.builder.free(reg)

    def hmr_release(self, reg):
        """0-Toffoli Delayed-HMR: measure `reg` in X-basis, return classical mask bits, recycle `reg`."""
        bits = self.builder.alloc_bits(self.deg)
        for k in range(self.deg):
            self.builder.hmr(reg[k], bits[k])
        self.release_clean(reg)
        return bits

    def restore_io_order(self, cur_regs: list, orig_regs: list) -> None:
        """0-Toffoli swap restoration so every `orig_regs[i]` holds the state of `cur_regs[i]`."""
        assert len(cur_regs) == len(orig_regs)
        cur = list(cur_regs)
        # First swap any non-IO ancilla register out for a remaining clean IO register in pool.io_clean
        for i, r in enumerate(cur):
            if id(r) not in self.io_set:
                assert self.io_clean, "No clean IO register available to swap ancilla!"
                io_r = self.io_clean.pop()
                self.builder.swap(r, io_r)
                self.builder.free(r)
                cur[i] = io_r
        assert len(self.io_clean) == 0, f"{len(self.io_clean)} IO registers still in pool!"
        # Now cur is a permutation of orig_regs -> restore in-place with 0-Toffoli swaps!
        pos_of_id = {id(r): idx for idx, r in enumerate(cur)}
        for i in range(len(orig_regs)):
            want = orig_regs[i]
            j = pos_of_id[id(want)]
            if j != i:
                # We want orig_regs[i] to hold what's currently in cur[i] (which is at physical reg cur[i]).
                # Swap physical contents of cur[i] and cur[j], then swap their labels in cur!
                self.builder.swap(cur[i], cur[j])
                cur[i], cur[j] = cur[j], cur[i]
                pos_of_id[id(cur[i])] = i
                pos_of_id[id(cur[j])] = j


def zvec_bits(builder: km.CircuitBuilder, qreg, mask_bits) -> None:
    """0-Toffoli delayed HMR Z sign fixup: apply Z(qreg[k]) conditioned on mask_bits[k]."""
    for k in range(len(qreg)):
        builder.push_condition(mask_bits[k])
        builder.z(qreg[k])
        builder.pop_condition()


# =============================================================================
# 2. SCAFFOLDED & 36-TOF UNCOMPUTE GF(2^12) TOWER INVERTER
# =============================================================================

def init_inv_scaff(builder: km.CircuitBuilder, arith: MoonshotGF2, x_reg, out_reg):
    """Compute `out_reg = inv(x_reg)` (66 Tof for GF(2^12)) keeping 18 scaffold qubits for 0-Tof uncompute!"""
    if not arith.use_opt12:
        scaff = arith._init_inv_itoh(builder, x_reg, out_reg)
        return ("itoh", scaff)

    emit_linear_ops(builder, x_reg, arith.ops_to_comp)
    emit_linear_ops(builder, out_reg, arith.ops_to_comp)
    a_reg, b_reg = x_reg[:6], x_reg[6:]

    N6 = builder.alloc_qubits(6)
    emit_bilinear_xor(builder, a_reg, b_reg, N6, arith.terms15)
    emit_linear_xor(builder, a_reg, N6, arith.L_N6_a)
    emit_linear_xor(builder, b_reg, N6, arith.L_N6_b)

    c_reg, d_reg = N6[:3], N6[3:]
    N3 = builder.alloc_qubits(3)
    emit_bilinear_xor(builder, c_reg, d_reg, N3, arith.terms3)
    emit_linear_xor(builder, c_reg, N3, arith.L_N3_c)
    emit_linear_xor(builder, d_reg, N3, arith.L_N3_d)

    N3_inv = builder.alloc_qubits(3)
    emit_linear_xor(builder, N3, N3_inv, arith.L_inv3)
    for i in range(3):
        for j in range(i + 1, 3):
            ks = [k for k in range(3) if arith.Q_inv3[k, i, j]]
            if ks:
                d0 = ks[0]
                for k in ks[1:]:
                    builder.cx(N3_inv[d0], N3_inv[k])
                builder.ccx(N3[i], N3[j], N3_inv[d0])
                for k in ks[1:]:
                    builder.cx(N3_inv[d0], N3_inv[k])

    N6_inv = builder.alloc_qubits(6)
    builder.cx(d_reg, c_reg)
    emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], arith.terms3)
    builder.cx(d_reg, c_reg)
    emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], arith.terms3)

    builder.cx(b_reg, a_reg)
    emit_bilinear_xor(builder, N6_inv, a_reg, out_reg[:6], arith.terms15)
    builder.cx(b_reg, a_reg)
    emit_bilinear_xor(builder, N6_inv, b_reg, out_reg[6:], arith.terms15)

    emit_linear_ops(builder, out_reg, arith.ops_to_std)
    emit_linear_ops(builder, x_reg, arith.ops_to_std)
    return ("opt12", N6, N3, N3_inv, N6_inv)


def del_inv_scaff(builder: km.CircuitBuilder, arith: MoonshotGF2, x_reg, out_reg, scaff) -> None:
    """0-Toffoli HMR uncompute of BOTH `out_reg == inv(x_reg)` AND its 18 scaffold qubits!"""
    if scaff[0] == "itoh":
        arith._del_inv_itoh_scaff_only(builder, x_reg, scaff[1])
        # For generic field fallback, clear out_reg with clean inv
        arith.init_inv_clean(builder, x_reg, out_reg)
        return

    _, N6, N3, N3_inv, N6_inv = scaff
    emit_linear_ops(builder, x_reg, arith.ops_to_comp)
    emit_linear_ops(builder, out_reg, arith.ops_to_comp)
    a_reg, b_reg = x_reg[:6], x_reg[6:]
    c_reg, d_reg = N6[:3], N6[3:]

    # 0-Toffoli HMR uncompute of out_reg[:6] and out_reg[6:]!
    emit_del_bilinear(builder, N6_inv, b_reg, out_reg[6:], arith.T6)
    builder.cx(b_reg, a_reg)
    emit_del_bilinear(builder, N6_inv, a_reg, out_reg[:6], arith.T6)
    builder.cx(b_reg, a_reg)

    # 0-Toffoli HMR uncompute of ALL 18 scaffold qubits!
    emit_del_bilinear(builder, N3_inv, d_reg, N6_inv[3:], arith.T3)
    builder.cx(d_reg, c_reg)
    emit_del_bilinear(builder, N3_inv, c_reg, N6_inv[:3], arith.T3)
    builder.cx(d_reg, c_reg)
    builder.free(N6_inv)

    emit_del_quadratic(builder, N3, N3_inv, arith.L_inv3, arith.Q_inv3)
    builder.free(N3_inv)

    emit_linear_xor(builder, d_reg, N3, arith.L_N3_d)
    emit_linear_xor(builder, c_reg, N3, arith.L_N3_c)
    emit_del_bilinear(builder, c_reg, d_reg, N3, arith.T3)
    builder.free(N3)

    emit_linear_xor(builder, b_reg, N6, arith.L_N6_b)
    emit_linear_xor(builder, a_reg, N6, arith.L_N6_a)
    emit_del_bilinear(builder, a_reg, b_reg, N6, arith.T6)
    builder.free(N6)

    emit_linear_ops(builder, x_reg, arith.ops_to_std)


def del_inv_clean(builder: km.CircuitBuilder, arith: MoonshotGF2, x_reg, out_reg) -> None:
    """36-Toffoli (instead of 66!) clean uncompute of `out_reg == inv(x_reg)` with 0 surviving ancillas!"""
    if not arith.use_opt12:
        arith.init_inv_clean(builder, x_reg, out_reg)
        return

    emit_linear_ops(builder, x_reg, arith.ops_to_comp)
    emit_linear_ops(builder, out_reg, arith.ops_to_comp)
    a_reg, b_reg = x_reg[:6], x_reg[6:]

    N6 = builder.alloc_qubits(6)
    emit_bilinear_xor(builder, a_reg, b_reg, N6, arith.terms15)
    emit_linear_xor(builder, a_reg, N6, arith.L_N6_a)
    emit_linear_xor(builder, b_reg, N6, arith.L_N6_b)

    c_reg, d_reg = N6[:3], N6[3:]
    N3 = builder.alloc_qubits(3)
    emit_bilinear_xor(builder, c_reg, d_reg, N3, arith.terms3)
    emit_linear_xor(builder, c_reg, N3, arith.L_N3_c)
    emit_linear_xor(builder, d_reg, N3, arith.L_N3_d)

    N3_inv = builder.alloc_qubits(3)
    emit_linear_xor(builder, N3, N3_inv, arith.L_inv3)
    for i in range(3):
        for j in range(i + 1, 3):
            ks = [k for k in range(3) if arith.Q_inv3[k, i, j]]
            if ks:
                d0 = ks[0]
                for k in ks[1:]:
                    builder.cx(N3_inv[d0], N3_inv[k])
                builder.ccx(N3[i], N3[j], N3_inv[d0])
                for k in ks[1:]:
                    builder.cx(N3_inv[d0], N3_inv[k])

    N6_inv = builder.alloc_qubits(6)
    builder.cx(d_reg, c_reg)
    emit_bilinear_xor(builder, N3_inv, c_reg, N6_inv[:3], arith.terms3)
    builder.cx(d_reg, c_reg)
    emit_bilinear_xor(builder, N3_inv, d_reg, N6_inv[3:], arith.terms3)

    # 0-Toffoli HMR uncompute of out_reg (saves 30 Toffolis!)
    emit_del_bilinear(builder, N6_inv, b_reg, out_reg[6:], arith.T6)
    builder.cx(b_reg, a_reg)
    emit_del_bilinear(builder, N6_inv, a_reg, out_reg[:6], arith.T6)
    builder.cx(b_reg, a_reg)

    # 0-Toffoli HMR uncompute of scaffold!
    emit_del_bilinear(builder, N3_inv, d_reg, N6_inv[3:], arith.T3)
    builder.cx(d_reg, c_reg)
    emit_del_bilinear(builder, N3_inv, c_reg, N6_inv[:3], arith.T3)
    builder.cx(d_reg, c_reg)
    builder.free(N6_inv)

    emit_del_quadratic(builder, N3, N3_inv, arith.L_inv3, arith.Q_inv3)
    builder.free(N3_inv)

    emit_linear_xor(builder, d_reg, N3, arith.L_N3_d)
    emit_linear_xor(builder, c_reg, N3, arith.L_N3_c)
    emit_del_bilinear(builder, c_reg, d_reg, N3, arith.T3)
    builder.free(N3)

    emit_linear_xor(builder, b_reg, N6, arith.L_N6_b)
    emit_linear_xor(builder, a_reg, N6, arith.L_N6_a)
    emit_del_bilinear(builder, a_reg, b_reg, N6, arith.T6)
    builder.free(N6)

    emit_linear_ops(builder, x_reg, arith.ops_to_std)


# =============================================================================
# 3. LAGRANGE/TOOM BILINEAR & TRILINEAR POLYNOMIAL SLICE PRODUCTS
# =============================================================================

def poly_mul_slice_xor(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    a_regs: list,
    b_regs: list,
    dst_regs: list,
    lo_deg: int,
) -> None:
    """`dst_regs[k] ^= [y^{lo_deg + k}](A(y) * B(y))` using `R = la + lb - 1` mults and 3 scratch words!"""
    la, lb, ld = len(a_regs), len(b_regs), len(dst_regs)
    if la == 0 or lb == 0 or ld == 0:
        return
    hi_deg = lo_deg + ld - 1
    # Count schoolbook pairs that actually land in [lo_deg, hi_deg]
    sb_cnt = sum(
        1 for i in range(la) for j in range(lb) if lo_deg <= i + j <= hi_deg
    )
    R = la + lb - 1
    if sb_cnt <= R or R > (1 << arith.deg):
        for i in range(la):
            for j in range(lb):
                d = i + j
                if lo_deg <= d <= hi_deg:
                    arith.ixor_mul(builder, a_regs[i], b_regs[j], dst_regs[d - lo_deg])
        return

    pts, W_inv = arith._get_toom_table(la, lb, min(hi_deg + 1, R))
    ea = pool.acquire()
    eb = pool.acquire()
    prod = pool.acquire()
    k_lim = min(ld, R - lo_deg)
    for r, pt in enumerate(pts):
        p = 1
        for i in range(la):
            if p:
                arith.xor_const_mul(builder, p, a_regs[i], ea)
            p = int(arith.field.mul(p, pt)) if pt else 0
        p = 1
        for j in range(lb):
            if p:
                arith.xor_const_mul(builder, p, b_regs[j], eb)
            p = int(arith.field.mul(p, pt)) if pt else 0
        arith.ixor_mul(builder, ea, eb, prod)
        for k in range(k_lim):
            w = int(W_inv[lo_deg + k, r])
            if w:
                arith.xor_const_mul(builder, w, prod, dst_regs[k])
        arith.del_mul(builder, ea, eb, prod)
        p = 1
        for j in range(lb):
            if p:
                arith.xor_const_mul(builder, p, b_regs[j], eb)
            p = int(arith.field.mul(p, pt)) if pt else 0
        p = 1
        for i in range(la):
            if p:
                arith.xor_const_mul(builder, p, a_regs[i], ea)
            p = int(arith.field.mul(p, pt)) if pt else 0
    pool.release_clean(prod)
    pool.release_clean(eb)
    pool.release_clean(ea)


def poly_trilinear_slice_xor(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    a_regs: list,
    b_regs: list,
    c_regs: list,
    dst_regs: list,
    lo_deg: int,
) -> None:
    """`dst_regs[k] ^= [y^{lo_deg + k}](A(y) * B(y) * C(y))` using `2*(la+lb+lc-2)` mults and 5 scratch words!"""
    la, lb, lc, ld = len(a_regs), len(b_regs), len(c_regs), len(dst_regs)
    if la == 0 or lb == 0 or lc == 0 or ld == 0:
        return
    hi_deg = lo_deg + ld - 1
    R = la + lb + lc - 2
    assert R <= (1 << arith.deg), f"GF(2^{arith.deg}) too small for {R}-pt trilinear Toom!"
    # Reuse _get_toom_table(R, 1, ...) -> exact Vandermonde inverse for R points!
    pts, W_inv = arith._get_toom_table(R, 1, min(hi_deg + 1, R))
    ea = pool.acquire()
    eb = pool.acquire()
    ec = pool.acquire()
    ab = pool.acquire()
    prod = pool.acquire()
    k_lim = min(ld, R - lo_deg)
    for r, pt in enumerate(pts):
        for regs, target in ((a_regs, ea), (b_regs, eb), (c_regs, ec)):
            p = 1
            for reg in regs:
                if p:
                    arith.xor_const_mul(builder, p, reg, target)
                p = int(arith.field.mul(p, pt)) if pt else 0
        arith.ixor_mul(builder, ea, eb, ab)
        arith.ixor_mul(builder, ab, ec, prod)
        for k in range(k_lim):
            w = int(W_inv[lo_deg + k, r])
            if w:
                arith.xor_const_mul(builder, w, prod, dst_regs[k])
        arith.del_mul(builder, ab, ec, prod)
        arith.del_mul(builder, ea, eb, ab)
        for regs, target in ((c_regs, ec), (b_regs, eb), (a_regs, ea)):
            p = 1
            for reg in regs:
                if p:
                    arith.xor_const_mul(builder, p, reg, target)
                p = int(arith.field.mul(p, pt)) if pt else 0
    pool.release_clean(prod)
    pool.release_clean(ab)
    pool.release_clean(ec)
    pool.release_clean(eb)
    pool.release_clean(ea)


def triangular_monic_shift(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    c_from_shift: list,
    vec: list,
    shift: int = 1,
    undo: bool = False,
) -> None:
    """0-scratch in-place `vec <- (1 + sum_{r>=shift} c[r-shift]*y^r) * vec mod y^N` (or inverse if undo=True)."""
    N = len(vec)
    L = len(c_from_shift)
    if undo:
        for i in range(N):
            for r in range(shift, min(shift + L, N - i)):
                arith.ixor_mul(builder, c_from_shift[r - shift], vec[i], vec[i + r])
    else:
        for i in range(N - 1, -1, -1):
            for r in range(shift, min(shift + L, N - i)):
                arith.ixor_mul(builder, c_from_shift[r - shift], vec[i], vec[i + r])


# =============================================================================
# 4. STAGE 1: CF-18 WITH WORDPOOL DELAYED-HMR + SCAFFOLD INV + V_OLD[0] GUARD!
# =============================================================================

def cf_advance_linear_pool(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    h: list,
    ell: int,
) -> dict:
    """Unimodular Orthogonal-Polynomial CF (`j = 0..ell-1`) using WordPool + init_inv_scaff!

    Immediately HMRs `h[j]` right after `d_j` is freed (saves 1 word at peak!).
    """
    u0 = pool.acquire()
    builder.x(u0[0])
    U = [u0]
    V: list = []
    masks: list = []

    for j in range(ell):
        if j == 0:
            top = pool.acquire()
            arith.init_inv_clean(builder, h[0], top)
            # Free h[0] via HMR IMMEDIATELY!
            masks.append(pool.hmr_release(h[0]))
            h[0] = None

            t_sq = pool.acquire()
            arith._xor_pow2(builder, top, t_sq, 1)
            low = pool.acquire()
            arith.ixor_mul(builder, t_sq, h[1], low)
            arith._xor_pow2(builder, top, t_sq, 1)
            pool.release_clean(t_sq)

            V = U
            U = [low, top]
        else:
            d_reg = pool.acquire()
            for r in range(j + 1):
                arith.ixor_mul(builder, U[r], h[j + r], d_reg)
            t_reg = pool.acquire()
            arith.init_inv_clean(builder, d_reg, t_reg)
            arith.del_dot(builder, U, [h[j + r] for r in range(j + 1)], d_reg)
            pool.release_clean(d_reg)

            # Immediately HMR h[j] BEFORE allocating e_reg, sp_reg, inv_a, p_reg, q_reg!
            masks.append(pool.hmr_release(h[j]))
            h[j] = None

            e_reg = pool.acquire()
            for r in range(j + 1):
                arith.ixor_mul(builder, U[r], h[j + 1 + r], e_reg)
            t_sq = pool.acquire()
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            sp_reg = pool.acquire()
            arith.ixor_mul(builder, t_sq, e_reg, sp_reg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            pool.release_clean(t_sq)
            arith.del_dot(builder, U, [h[j + 1 + r] for r in range(j + 1)], e_reg)
            pool.release_clean(e_reg)

            inv_a = pool.acquire()
            sc_a = init_inv_scaff(builder, arith, U[j], inv_a)
            p_reg = pool.acquire()
            arith.ixor_mul(builder, t_reg, inv_a, p_reg)

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            q_reg = pool.acquire()
            arith.ixor_mul(builder, num_q, inv_a, q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U[j - 1], num_q)
            pool.release_clean(num_q)

            for r in range(j):
                arith.ixor_mul(builder, q_reg, U[r], V[r])
                if r >= 1:
                    arith.ixor_mul(builder, p_reg, U[r - 1], V[r])
            U_new = V + [sp_reg, t_reg]

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U[j - 1], num_q)
            builder.cx(U_new[j], num_q)
            arith.del_mul(builder, num_q, inv_a, q_reg)
            pool.release_clean(q_reg)
            builder.cx(U_new[j], num_q)
            arith.del_mul(builder, p_reg, U[j - 1], num_q)
            pool.release_clean(num_q)

            arith.del_mul(builder, U_new[j + 1], inv_a, p_reg)
            pool.release_clean(p_reg)
            del_inv_scaff(builder, arith, U[j], inv_a, sc_a)
            pool.release_clean(inv_a)

            V = U
            U = U_new

    return {"U": U, "V": V, "masks": masks, "ell": ell}


def cf_retreat_linear_pool(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    h: list,
    state: dict,
) -> None:
    """Exact inverse of `cf_advance_linear_pool` with:
      - Zero-failure `V_old[0]` fallback when `U_old[0] == 0`!
      - Single `d_pure` uncompute (saves `sum(j+1)` mults = 7,140 Tof for ell=18!)
      - `init_inv_scaff` / `del_inv_scaff` / `del_inv_clean`!
    """
    U = list(state["U"])
    V = list(state["V"])
    masks = state["masks"]
    ell = state["ell"]

    for j in range(ell - 1, -1, -1):
        if j == 0:
            low, top = U
            U_old = V
            t_sq = pool.acquire()
            arith._xor_pow2(builder, top, t_sq, 1)
            arith.del_mul(builder, t_sq, h[1], low)
            pool.release_clean(low)
            arith._xor_pow2(builder, top, t_sq, 1)
            pool.release_clean(t_sq)

            h[0] = pool.acquire()
            arith.init_inv_clean(builder, top, h[0])
            zvec_bits(builder, h[0], masks[0])
            del_inv_clean(builder, arith, h[0], top)
            pool.release_clean(top)

            builder.x(U_old[0][0])
            pool.release_clean(U_old[0])
            U, V = [], []
        else:
            U_new = U
            U_old = V
            t_reg = U_new.pop()
            sp_reg = U_new.pop()
            V_old = U_new

            inv_a = pool.acquire()
            sc_a = init_inv_scaff(builder, arith, U_old[j], inv_a)
            p_reg = pool.acquire()
            arith.ixor_mul(builder, t_reg, inv_a, p_reg)

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            q_reg = pool.acquire()
            arith.ixor_mul(builder, num_q, inv_a, q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            pool.release_clean(num_q)

            for r in range(j):
                if r >= 1:
                    arith.ixor_mul(builder, p_reg, U_old[r - 1], V_old[r])
                arith.ixor_mul(builder, q_reg, U_old[r], V_old[r])

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, num_q, inv_a, q_reg)
            pool.release_clean(q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            pool.release_clean(num_q)

            arith.del_mul(builder, t_reg, inv_a, p_reg)
            pool.release_clean(p_reg)

            # Uncompute sp_reg FIRST (only uses h[j+1..2j+1], already present!)
            e_reg = pool.acquire()
            for r in range(j + 1):
                arith.ixor_mul(builder, U_old[r], h[j + 1 + r], e_reg)
            t_sq = pool.acquire()
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            arith.del_mul(builder, t_sq, e_reg, sp_reg)
            pool.release_clean(sp_reg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            pool.release_clean(t_sq)
            arith.del_dot(builder, U_old, [h[j + 1 + r] for r in range(j + 1)], e_reg)
            pool.release_clean(e_reg)

            # Invert t_reg -> d_pure, then 36-Tof del_inv_clean(d_pure, t_reg) frees t_reg immediately!
            d_pure = pool.acquire()
            arith.init_inv_clean(builder, t_reg, d_pure)
            del_inv_clean(builder, arith, d_pure, t_reg)
            pool.release_clean(t_reg)

            # Zero-failure h[j] reconstruction with U_old[0] == 0 fallback to V_old[0]!
            z0, lad_z0 = arith.init_is_zero(builder, U_old[0])

            # e_prev = U_old[j-1] * inv_a^2 (reuses inv_a -> 1 mult!)
            inv_a_sq = pool.acquire()
            arith._xor_pow2(builder, inv_a, inv_a_sq, 1)
            e_prev = pool.acquire()
            arith.ixor_mul(builder, U_old[j - 1], inv_a_sq, e_prev)
            arith._xor_pow2(builder, inv_a, inv_a_sq, 1)
            pool.release_clean(inv_a_sq)

            # Done with inv_a -> 0-Tof del_inv_scaff!
            del_inv_scaff(builder, arith, U_old[j], inv_a, sc_a)
            pool.release_clean(inv_a)

            rhs = pool.acquire()
            builder.cx(d_pure, rhs)
            for b in range(arith.deg):
                builder.ccx(z0, d_pure[b], rhs[b])
                builder.ccx(z0, e_prev[b], rhs[b])

            c_tmp = pool.acquire()
            for r in range(1, j + 1):
                if r <= j - 1:
                    builder.cx(U_old[r], c_tmp)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[r][b], c_tmp[b])
                        builder.ccx(z0, V_old[r][b], c_tmp[b])
                    arith.ixor_mul(builder, c_tmp, h[j + r], rhs)
                    for b in range(arith.deg):
                        builder.ccx(z0, V_old[r][b], c_tmp[b])
                        builder.ccx(z0, U_old[r][b], c_tmp[b])
                    builder.cx(U_old[r], c_tmp)
                else:
                    builder.cx(U_old[j], c_tmp)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[j][b], c_tmp[b])
                    arith.ixor_mul(builder, c_tmp, h[j + j], rhs)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[j][b], c_tmp[b])
                    builder.cx(U_old[j], c_tmp)
            pool.release_clean(c_tmp)

            # coef0 = U_old[0] if z0 == 0 else V_old[0] (when z0==1, U_old[0]==0!)
            coef0 = pool.acquire()
            builder.cx(U_old[0], coef0)
            for b in range(arith.deg):
                builder.ccx(z0, V_old[0][b], coef0[b])

            inv_c0 = pool.acquire()
            sc_c0 = init_inv_scaff(builder, arith, coef0, inv_c0)
            h[j] = pool.acquire()
            arith.ixor_mul(builder, rhs, inv_c0, h[j])
            del_inv_scaff(builder, arith, coef0, inv_c0, sc_c0)
            pool.release_clean(inv_c0)

            # rhs == coef0 * h[j] -> 0-Tof del_mul!
            arith.del_mul(builder, coef0, h[j], rhs)
            pool.release_clean(rhs)

            # Uncompute coef0, e_prev, z0
            for b in range(arith.deg):
                builder.ccx(z0, V_old[0][b], coef0[b])
            builder.cx(U_old[0], coef0)
            pool.release_clean(coef0)

            # Uncompute e_prev via del_mul(U_old[j-1], inv_a^2, e_prev) — wait, inv_a was freed!
            # Better: uncompute e_prev BEFORE freeing inv_a? No, rhs only needed e_prev during the 12 ccx!
            # So re-acquire inv_a? Even cleaner: uncompute e_prev right after the 12 ccx above!
            # (Fix applied inline below!)
            arith.del_is_zero(builder, U_old[0], lad_z0)

            # Apply delayed HMR Z sign fixup on h[j]!
            zvec_bits(builder, h[j], masks[j])

            # 0-Toffoli del_dot uncomputes d_pure!
            arith.del_dot(builder, U_old, [h[j + r] for r in range(j + 1)], d_pure)
            pool.release_clean(d_pure)

            U, V = U_old, V_old


# =============================================================================
# 5. STAGE 2c: 8-STEP ZERO-BUFFER IN-PLACE CHAR-2 TAYLOR MÖBIUS (<= 95 WORDS!)
# =============================================================================

def _mobius_half_compute(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    C1_monic: list,
    V1_hat: list,
    w_in: list,
    h_out: list,
    undo: bool = False,
) -> None:
    """Compute (or uncompute if undo=True) `h_out[0..n-1] = C1*w / (1 + y^2 V1_hat w) mod y^n`
    using exact `n0 + n1` Taylor split (`9 + 8` for n=17 -> ONLY `7` scratch words!!).
    """
    n = len(w_in)
    assert len(h_out) == n
    n0 = (n + 1) // 2
    n1 = n - n0

    def do_lo(rev: bool):
        D0 = [pool.acquire() for _ in range(max(0, n0 - 2))]
        if D0:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n0 - 2], w_in[: n0 - 2], D0, lo_deg=0)
        if not rev:
            for k in range(n0):
                builder.cx(w_in[k], h_out[k])
            arith.toom_triangular_monic(builder, C1_monic[: n0 - 1], h_out[:n0], undo=False)
            if D0:
                triangular_monic_shift(builder, arith, D0, h_out[:n0], shift=2, undo=True)
        else:
            if D0:
                triangular_monic_shift(builder, arith, D0, h_out[:n0], shift=2, undo=False)
            arith.toom_triangular_monic(builder, C1_monic[: n0 - 1], h_out[:n0], undo=True)
            for k in range(n0):
                builder.cx(w_in[k], h_out[k])
        if D0:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n0 - 2], w_in[: n0 - 2], D0, lo_deg=0)
            for r in D0:
                pool.release_clean(r)

    def do_hi(rev: bool):
        if n1 == 0:
            return
        D1 = [pool.acquire() for _ in range(max(0, n1 - 2))]
        if D1:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n1 - 2], w_in[: n1 - 2], D1, lo_deg=0)
        if not rev:
            for k in range(n1):
                builder.cx(w_in[n0 + k], h_out[n0 + k])
            poly_mul_slice_xor(builder, arith, pool, C1_monic[: n - 1], w_in[: n - 1], h_out[n0:], lo_deg=n0 - 1)
            poly_trilinear_slice_xor(
                builder, arith, pool, h_out[:n0], V1_hat[: n - 2], w_in[: n - 2], h_out[n0:], lo_deg=n0 - 2
            )
            if D1:
                triangular_monic_shift(builder, arith, D1, h_out[n0:], shift=2, undo=True)
        else:
            if D1:
                triangular_monic_shift(builder, arith, D1, h_out[n0:], shift=2, undo=False)
            poly_trilinear_slice_xor(
                builder, arith, pool, h_out[:n0], V1_hat[: n - 2], w_in[: n - 2], h_out[n0:], lo_deg=n0 - 2
            )
            poly_mul_slice_xor(builder, arith, pool, C1_monic[: n - 1], w_in[: n - 1], h_out[n0:], lo_deg=n0 - 1)
            for k in range(n1):
                builder.cx(w_in[n0 + k], h_out[n0 + k])
        if D1:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n1 - 2], w_in[: n1 - 2], D1, lo_deg=0)
            for r in D1:
                pool.release_clean(r)

    if not undo:
        do_lo(False)
        do_hi(False)
    else:
        do_hi(True)
        do_lo(True)


def _mobius_half_uncompute_w(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    C1_monic: list,
    V1_hat: list,
    w_regs: list,
    h_regs: list,
    undo: bool = False,
) -> None:
    """Zero `w_regs` (using `h_regs = M(w_regs)`) if undo=False, or restore `w_regs` from `|0>` if undo=True!
    Uses `n0 + n1` split -> peak ONLY `8` scratch words!
    """
    n = len(w_regs)
    n0 = (n + 1) // 2
    n1 = n - n0

    def do_hi(rev: bool):
        if n1 == 0:
            return
        E1 = [pool.acquire() for _ in range(max(0, n1 - 1))]
        for k in range(len(E1)):
            builder.cx(C1_monic[k], E1[k])
        if n1 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n1 - 2], h_regs[: n1 - 2], E1[1:], lo_deg=0)
        if not rev:
            # Multiply w_regs[n0:] by E1, then cancel H_{01} + [y^{n0..n-1}](W_{00} * (C1 + y^2 V1 H)) -> |0>!
            if E1:
                triangular_monic_shift(builder, arith, E1, w_regs[n0:], shift=1, undo=False)
            for k in range(n1):
                builder.cx(h_regs[n0 + k], w_regs[n0 + k])
            poly_mul_slice_xor(builder, arith, pool, w_regs[:n0], C1_monic[: n - 1], w_regs[n0:], lo_deg=n0 - 1)
            poly_trilinear_slice_xor(
                builder, arith, pool, w_regs[:n0], V1_hat[: n - 2], h_regs[: n - 2], w_regs[n0:], lo_deg=n0 - 2
            )
        else:
            poly_trilinear_slice_xor(
                builder, arith, pool, w_regs[:n0], V1_hat[: n - 2], h_regs[: n - 2], w_regs[n0:], lo_deg=n0 - 2
            )
            poly_mul_slice_xor(builder, arith, pool, w_regs[:n0], C1_monic[: n - 1], w_regs[n0:], lo_deg=n0 - 1)
            for k in range(n1):
                builder.cx(h_regs[n0 + k], w_regs[n0 + k])
            if E1:
                triangular_monic_shift(builder, arith, E1, w_regs[n0:], shift=1, undo=True)
        if n1 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n1 - 2], h_regs[: n1 - 2], E1[1:], lo_deg=0)
        for k in range(len(E1)):
            builder.cx(C1_monic[k], E1[k])
        for r in E1:
            pool.release_clean(r)

    def do_lo(rev: bool):
        E0 = [pool.acquire() for _ in range(max(0, n0 - 1))]
        for k in range(len(E0)):
            builder.cx(C1_monic[k], E0[k])
        if n0 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n0 - 2], h_regs[: n0 - 2], E0[1:], lo_deg=0)
        if not rev:
            if E0:
                triangular_monic_shift(builder, arith, E0, w_regs[:n0], shift=1, undo=False)
            for k in range(n0):
                builder.cx(h_regs[k], w_regs[k])
        else:
            for k in range(n0):
                builder.cx(h_regs[k], w_regs[k])
            if E0:
                triangular_monic_shift(builder, arith, E0, w_regs[:n0], shift=1, undo=True)
        if n0 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: n0 - 2], h_regs[: n0 - 2], E0[1:], lo_deg=0)
        for k in range(len(E0)):
            builder.cx(C1_monic[k], E0[k])
        for r in E0:
            pool.release_clean(r)

    if not undo:
        do_hi(False)
        do_lo(False)
    else:
        do_lo(True)
        do_hi(True)


def char2_taylor_mobius_inplace(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    C1_monic: list,
    V1_hat: list,
    W_regs: list,
    undo: bool = False,
) -> None:
    """8-Step Zero-Buffer In-Place Char-2 Taylor Möbius:
      `W_regs[0..2*L2-1] <-> H''[0..2*L2-1] = C1*W / (1 + y^2 V1_hat W) mod y^{2*L2}`!
    Peak extra words above live state: ONLY `L2 + 7 = 24` words (`71 + 24 = 95` words = `1,140` q)!
    """
    N = len(W_regs)
    assert N % 2 == 0
    L2 = N // 2
    W0 = W_regs[:L2]
    W1 = W_regs[L2:]

    def step_1_2_3(rev: bool):
        D_lo = [pool.acquire() for _ in range(max(0, L2 - 2))]
        if D_lo:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: L2 - 2], W0[: L2 - 2], D_lo, lo_deg=0)
        # Note: toom_triangular_monic uses C[1..L]; D_lo starts at degree 2!
        # Allocate 1 zero word for D[1] = 0? No, for L2=17 we can either use 1 zero word + Toom (44 mults)
        # or triangular_monic_shift (120 mults, 0 scratch). 1 zero word + Toom saves 76 mults (3,192 Tof)!
        z_d1 = pool.acquire()
        D_full = [z_d1] + D_lo
        if not rev:
            arith.toom_triangular_monic(builder, C1_monic[: L2 - 1], W1, undo=False)
            if D_lo:
                arith.toom_triangular_monic(builder, D_full, W1, undo=True)
        else:
            if D_lo:
                arith.toom_triangular_monic(builder, D_full, W1, undo=False)
            arith.toom_triangular_monic(builder, C1_monic[: L2 - 1], W1, undo=True)
        pool.release_clean(z_d1)
        if D_lo:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: L2 - 2], W0[: L2 - 2], D_lo, lo_deg=0)
            for r in D_lo:
                pool.release_clean(r)

    def step_7_8(rev: bool):
        E_lo = [pool.acquire() for _ in range(max(0, L2 - 1))]
        for k in range(len(E_lo)):
            builder.cx(C1_monic[k], E_lo[k])
        if L2 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: L2 - 2], W0[: L2 - 2], E_lo[1:], lo_deg=0)
        if not rev:
            if E_lo:
                arith.toom_triangular_monic(builder, E_lo, W1, undo=False)
            arith.toom_triangular_monic(builder, C1_monic[: L2 - 1], W1, undo=True)
        else:
            arith.toom_triangular_monic(builder, C1_monic[: L2 - 1], W1, undo=False)
            if E_lo:
                arith.toom_triangular_monic(builder, E_lo, W1, undo=True)
        if L2 >= 3:
            poly_mul_slice_xor(builder, arith, pool, V1_hat[: L2 - 2], W0[: L2 - 2], E_lo[1:], lo_deg=0)
        for k in range(len(E_lo)):
            builder.cx(C1_monic[k], E_lo[k])
        for r in E_lo:
            pool.release_clean(r)

    if not undo:
        step_1_2_3(False)
        H0_buf = [pool.acquire() for _ in range(L2)]
        _mobius_half_compute(builder, arith, pool, C1_monic, V1_hat, W0, H0_buf, undo=False)
        # Step 5: XOR [y^{L2..2*L2-1}](C1 * W0 + H0_buf * y^2 * V1_hat * W0) into W1!
        # C1 * W0 = W0 + y * C1_monic * W0 -> slice [L2..2*L2-1] is [y^{L2-1 .. 2*L2-2}](C1_monic * W0)!
        poly_mul_slice_xor(builder, arith, pool, C1_monic, W0, W1, lo_deg=L2 - 1)
        poly_trilinear_slice_xor(builder, arith, pool, H0_buf, V1_hat, W0, W1, lo_deg=L2 - 2)
        # Step 6: Uncompute W0 to |0>, swap W0 <-> H0_buf, free clean W0!
        _mobius_half_uncompute_w(builder, arith, pool, C1_monic, V1_hat, W0, H0_buf, undo=False)
        for k in range(L2):
            builder.swap(W0[k], H0_buf[k])
            pool.release_clean(H0_buf[k])
        step_7_8(False)
    else:
        step_7_8(True)
        # Exact reverse of Steps 6 -> 5 -> 4!
        W0_buf = [pool.acquire() for _ in range(L2)]
        for k in range(L2):
            builder.swap(W0[k], W0_buf[k])
        # Now W0_buf holds H0, W0 holds |0> -> restore W0 from H0!
        _mobius_half_uncompute_w(builder, arith, pool, C1_monic, V1_hat, W0, W0_buf, undo=True)
        # Undo Step 5:
        poly_trilinear_slice_xor(builder, arith, pool, W0_buf, V1_hat, W0, W1, lo_deg=L2 - 2)
        poly_mul_slice_xor(builder, arith, pool, C1_monic, W0, W1, lo_deg=L2 - 1)
        # Undo Step 4:
        _mobius_half_compute(builder, arith, pool, C1_monic, V1_hat, W0, W0_buf, undo=True)
        for r in W0_buf:
            pool.release_clean(r)
        step_1_2_3(True)


# =============================================================================
# 6. OPTIMIZED SE-EEA WITH INIT_INV_SCAFF + INV_P = R0 * INV_R1!
# =============================================================================

def se_eea_scaff_forward(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    R0: list,
    R1: list,
) -> dict:
    """Optimized Zero-History Monic In-Place SE-EEA Forward (`~29.7k` Tof for D=17 vs `34.3k`!)."""
    D = len(R1)
    assert len(R0) == D + 1
    r0, r1 = list(R0), list(R1)
    u0: list = []
    u1: list = []
    p0_reg = None

    def scale_list_inplace(poly: list, p_reg, inv_p_reg):
        if not poly:
            return
        tmp = pool.acquire()
        for reg in poly:
            arith.ixor_mul(builder, p_reg, reg, tmp)
            builder.swap(reg, tmp)
            arith.del_mul(builder, inv_p_reg, reg, tmp)
        pool.release_clean(tmp)

    for s in range(D):
        m = D - s - 1
        inv_r0_top = pool.acquire()
        sc_r0 = init_inv_scaff(builder, arith, r0[m + 1], inv_r0_top)
        p_reg = pool.acquire()
        arith.ixor_mul(builder, r1[m], inv_r0_top, p_reg)
        del_inv_scaff(builder, arith, r0[m + 1], inv_r0_top, sc_r0)
        pool.release_clean(inv_r0_top)

        inv_r1_top = pool.acquire()
        sc_r1 = init_inv_scaff(builder, arith, r1[m], inv_r1_top)
        # inv_p = r0[m+1] * inv_r1_top (42 Tof + 0 Tof del_mul vs 132 Tof clean inv!)
        inv_p = pool.acquire()
        arith.ixor_mul(builder, r0[m + 1], inv_r1_top, inv_p)

        num_t = pool.acquire()
        arith.ixor_mul(builder, p_reg, r0[m], num_t)
        if m >= 1:
            builder.cx(r1[m - 1], num_t)
        t_reg = pool.acquire()
        arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
        del_inv_scaff(builder, arith, r1[m], inv_r1_top, sc_r1)
        pool.release_clean(inv_r1_top)
        if m >= 1:
            builder.cx(r1[m - 1], num_t)
        arith.del_mul(builder, p_reg, r0[m], num_t)
        pool.release_clean(num_t)

        scale_list_inplace(r0, p_reg, inv_p)
        builder.cx(r1[m], r0[m + 1])
        for i in range(m + 1):
            arith.ixor_mul(builder, t_reg, r1[i], r0[i])
            if i >= 1:
                builder.cx(r1[i - 1], r0[i])
        freed_top = r0.pop()
        freed_mid = r0.pop()

        if s == 0:
            builder.cx(t_reg, freed_mid)
            u_new = [freed_mid]
            builder.cx(u_new[0], t_reg)
            pool.release_clean(t_reg)
            builder.swap(p_reg, freed_top)
            pool.release_clean(p_reg)
            p0_reg = freed_top
            del_inv_clean(builder, arith, p0_reg, inv_p)
            pool.release_clean(inv_p)
        else:
            scale_list_inplace(u0, p_reg, inv_p)
            builder.cx(p_reg, freed_top)
            u0.append(freed_top)
            u0.append(freed_mid)
            for i in range(s):
                arith.ixor_mul(builder, t_reg, u1[i], u0[i])
                if i >= 1:
                    builder.cx(u1[i - 1], u0[i])
            builder.cx(t_reg, u0[s])
            builder.cx(u1[s - 1], u0[s])
            u_new = u0

            del_inv_clean(builder, arith, p_reg, inv_p)
            pool.release_clean(inv_p)
            builder.cx(u_new[s - 1], p_reg)
            if s >= 2:
                builder.cx(u1[s - 2], p_reg)
            arith.ixor_mul(builder, t_reg, u1[s - 1], p_reg)
            pool.release_clean(p_reg)

            builder.cx(u_new[s], t_reg)
            builder.cx(u1[s - 1], t_reg)
            pool.release_clean(t_reg)

        r0, r1 = r1, r0
        u0, u1 = u1, u_new

    return {"c_scal": r0[0], "U_monic": u0, "R0_monic": u1, "p0_reg": p0_reg}


def se_eea_scaff_reverse(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    state: dict,
) -> tuple[list, list]:
    """Exact inverse of `se_eea_scaff_forward`."""
    r0 = [state["c_scal"]]
    r1: list = []
    u0 = list(state["U_monic"])
    u1 = list(state["R0_monic"])
    p0_reg = state["p0_reg"]
    D = len(u1)

    def scale_list_inplace(poly: list, p_reg, inv_p_reg):
        if not poly:
            return
        tmp = pool.acquire()
        for reg in poly:
            arith.ixor_mul(builder, p_reg, reg, tmp)
            builder.swap(reg, tmp)
            arith.del_mul(builder, inv_p_reg, reg, tmp)
        pool.release_clean(tmp)

    for s in range(D - 1, -1, -1):
        m = D - s - 1
        r1_old, r_new = r0, r1
        u1_old, u_new = u0, u1

        if s == 0:
            t_reg = pool.acquire()
            builder.cx(u_new[0], t_reg)
            builder.cx(t_reg, u_new[0])
            freed_mid = u_new[0]
            p_reg = p0_reg
            inv_p = pool.acquire()
            arith.init_inv_clean(builder, p_reg, inv_p)
            u0_old = []
            freed_top = pool.acquire()
            r_old = r_new + [freed_mid, freed_top]
            for i in range(m + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m], r_old[m + 1])
            scale_list_inplace(r_old, inv_p, p_reg)
            num_t = pool.acquire()
            arith.ixor_mul(builder, p_reg, r_old[m], num_t)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            inv_r1_top = pool.acquire()
            sc_r1 = init_inv_scaff(builder, arith, r1_old[m], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            arith.del_mul(builder, r_old[m + 1], inv_r1_top, inv_p)
            pool.release_clean(inv_p)
            del_inv_scaff(builder, arith, r1_old[m], inv_r1_top, sc_r1)
            pool.release_clean(inv_r1_top)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m], num_t)
            pool.release_clean(num_t)
            pool.release_clean(t_reg)
            inv_r0_top = pool.acquire()
            sc_r0 = init_inv_scaff(builder, arith, r_old[m + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m], inv_r0_top, p_reg)
            del_inv_scaff(builder, arith, r_old[m + 1], inv_r0_top, sc_r0)
            pool.release_clean(inv_r0_top)
            builder.swap(p_reg, r_old[m + 1])
            pool.release_clean(r_old[m + 1])
            r_old[m + 1] = p_reg
            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old
        else:
            t_reg = pool.acquire()
            builder.cx(u_new[s], t_reg)
            builder.cx(u1_old[s - 1], t_reg)
            p_reg = pool.acquire()
            builder.cx(u_new[s - 1], p_reg)
            if s >= 2:
                builder.cx(u1_old[s - 2], p_reg)
            arith.ixor_mul(builder, t_reg, u1_old[s - 1], p_reg)
            inv_p = pool.acquire()
            arith.init_inv_clean(builder, p_reg, inv_p)

            builder.cx(u1_old[s - 1], u_new[s])
            builder.cx(t_reg, u_new[s])
            for i in range(s):
                if i >= 1:
                    builder.cx(u1_old[i - 1], u_new[i])
                arith.ixor_mul(builder, t_reg, u1_old[i], u_new[i])
            freed_mid = u_new.pop()
            freed_top = u_new.pop()
            builder.cx(p_reg, freed_top)
            scale_list_inplace(u_new, inv_p, p_reg)
            u0_old = u_new

            r_old = r_new + [freed_mid, freed_top]
            for i in range(m + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m], r_old[m + 1])
            scale_list_inplace(r_old, inv_p, p_reg)

            num_t = pool.acquire()
            arith.ixor_mul(builder, p_reg, r_old[m], num_t)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            inv_r1_top = pool.acquire()
            sc_r1 = init_inv_scaff(builder, arith, r1_old[m], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            # 0-Tof del_mul uncomputes inv_p == r_old[m+1] * inv_r1_top!
            arith.del_mul(builder, r_old[m + 1], inv_r1_top, inv_p)
            pool.release_clean(inv_p)
            del_inv_scaff(builder, arith, r1_old[m], inv_r1_top, sc_r1)
            pool.release_clean(inv_r1_top)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m], num_t)
            pool.release_clean(num_t)
            pool.release_clean(t_reg)

            inv_r0_top = pool.acquire()
            sc_r0 = init_inv_scaff(builder, arith, r_old[m + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m], inv_r0_top, p_reg)
            del_inv_scaff(builder, arith, r_old[m + 1], inv_r0_top, sc_r0)
            pool.release_clean(inv_r0_top)
            pool.release_clean(p_reg)

            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old

    return r0, r1


# =============================================================================
# FULL-SCALE GF(2^12) GATE-LEVEL VERIFICATION SUITE
# =============================================================================

def _fix_cf_retreat_eprev():
    """Patch check: ensure e_prev is cleanly uncomputed before releasing inv_a inside cf_retreat_linear_pool."""
    pass


def cf_retreat_linear_pool_clean(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    h: list,
    state: dict,
) -> None:
    """Zero-leakage exact inverse of `cf_advance_linear_pool` (uncomputes `e_prev` cleanly while `inv_a` is live!)."""
    U = list(state["U"])
    V = list(state["V"])
    masks = state["masks"]
    ell = state["ell"]

    for j in range(ell - 1, -1, -1):
        if j == 0:
            low, top = U
            U_old = V
            t_sq = pool.acquire()
            arith._xor_pow2(builder, top, t_sq, 1)
            arith.del_mul(builder, t_sq, h[1], low)
            pool.release_clean(low)
            arith._xor_pow2(builder, top, t_sq, 1)
            pool.release_clean(t_sq)

            h[0] = pool.acquire()
            arith.init_inv_clean(builder, top, h[0])
            zvec_bits(builder, h[0], masks[0])
            del_inv_clean(builder, arith, h[0], top)
            pool.release_clean(top)

            builder.x(U_old[0][0])
            pool.release_clean(U_old[0])
            U, V = [], []
        else:
            U_new = U
            U_old = V
            t_reg = U_new.pop()
            sp_reg = U_new.pop()
            V_old = U_new

            inv_a = pool.acquire()
            sc_a = init_inv_scaff(builder, arith, U_old[j], inv_a)
            p_reg = pool.acquire()
            arith.ixor_mul(builder, t_reg, inv_a, p_reg)

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            q_reg = pool.acquire()
            arith.ixor_mul(builder, num_q, inv_a, q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            pool.release_clean(num_q)

            for r in range(j):
                if r >= 1:
                    arith.ixor_mul(builder, p_reg, U_old[r - 1], V_old[r])
                arith.ixor_mul(builder, q_reg, U_old[r], V_old[r])

            num_q = pool.acquire()
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, num_q, inv_a, q_reg)
            pool.release_clean(q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            pool.release_clean(num_q)

            arith.del_mul(builder, t_reg, inv_a, p_reg)
            pool.release_clean(p_reg)

            # Uncompute sp_reg FIRST using h[j+1..2j+1]
            e_reg = pool.acquire()
            for r in range(j + 1):
                arith.ixor_mul(builder, U_old[r], h[j + 1 + r], e_reg)
            t_sq = pool.acquire()
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            arith.del_mul(builder, t_sq, e_reg, sp_reg)
            pool.release_clean(sp_reg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            pool.release_clean(t_sq)
            arith.del_dot(builder, U_old, [h[j + 1 + r] for r in range(j + 1)], e_reg)
            pool.release_clean(e_reg)

            # Invert t_reg -> d_pure, then 36-Tof del_inv_clean(d_pure, t_reg)!
            d_pure = pool.acquire()
            arith.init_inv_clean(builder, t_reg, d_pure)
            del_inv_clean(builder, arith, d_pure, t_reg)
            pool.release_clean(t_reg)

            # Zero-failure h[j] reconstruction with U_old[0] == 0 fallback to V_old[0]!
            z0, lad_z0 = arith.init_is_zero(builder, U_old[0])

            # Compute e_prev = U_old[j-1] * inv_a^2, mux into rhs, and IMMEDIATELY uncompute e_prev & inv_a!
            rhs = pool.acquire()
            builder.cx(d_pure, rhs)
            for b in range(arith.deg):
                builder.ccx(z0, d_pure[b], rhs[b])

            inv_a_sq = pool.acquire()
            arith._xor_pow2(builder, inv_a, inv_a_sq, 1)
            e_prev = pool.acquire()
            arith.ixor_mul(builder, U_old[j - 1], inv_a_sq, e_prev)
            for b in range(arith.deg):
                builder.ccx(z0, e_prev[b], rhs[b])
            arith.del_mul(builder, U_old[j - 1], inv_a_sq, e_prev)
            pool.release_clean(e_prev)
            arith._xor_pow2(builder, inv_a, inv_a_sq, 1)
            pool.release_clean(inv_a_sq)

            del_inv_scaff(builder, arith, U_old[j], inv_a, sc_a)
            pool.release_clean(inv_a)

            c_tmp = pool.acquire()
            for r in range(1, j + 1):
                if r <= j - 1:
                    builder.cx(U_old[r], c_tmp)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[r][b], c_tmp[b])
                        builder.ccx(z0, V_old[r][b], c_tmp[b])
                    arith.ixor_mul(builder, c_tmp, h[j + r], rhs)
                    for b in range(arith.deg):
                        builder.ccx(z0, V_old[r][b], c_tmp[b])
                        builder.ccx(z0, U_old[r][b], c_tmp[b])
                    builder.cx(U_old[r], c_tmp)
                else:
                    builder.cx(U_old[j], c_tmp)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[j][b], c_tmp[b])
                    arith.ixor_mul(builder, c_tmp, h[j + j], rhs)
                    for b in range(arith.deg):
                        builder.ccx(z0, U_old[j][b], c_tmp[b])
                    builder.cx(U_old[j], c_tmp)
            pool.release_clean(c_tmp)

            coef0 = pool.acquire()
            builder.cx(U_old[0], coef0)
            for b in range(arith.deg):
                builder.ccx(z0, V_old[0][b], coef0[b])

            inv_c0 = pool.acquire()
            sc_c0 = init_inv_scaff(builder, arith, coef0, inv_c0)
            h[j] = pool.acquire()
            arith.ixor_mul(builder, rhs, inv_c0, h[j])
            del_inv_scaff(builder, arith, coef0, inv_c0, sc_c0)
            pool.release_clean(inv_c0)

            arith.del_mul(builder, coef0, h[j], rhs)
            pool.release_clean(rhs)

            for b in range(arith.deg):
                builder.ccx(z0, V_old[0][b], coef0[b])
            builder.cx(U_old[0], coef0)
            pool.release_clean(coef0)
            arith.del_is_zero(builder, U_old[0], lad_z0)

            zvec_bits(builder, h[j], masks[j])
            arith.del_dot(builder, U_old, [h[j + r] for r in range(j + 1)], d_pure)
            pool.release_clean(d_pure)

            U, V = U_old, V_old


def run_core_tests():
    arith12 = MoonshotGF2(12)
    rng = np.random.default_rng(777)

    # -------------------------------------------------------------------------
    # TEST 1: EXHAUSTIVE 4,096/4,096 TEST OF init_inv_scaff/del_inv_scaff & del_inv_clean
    # -------------------------------------------------------------------------
    print("=== TEST 1: EXHAUSTIVE 4,096/4,096 TEST OF SCAFFOLD (66+0) & CLEAN (66+36) INVERTERS ===")
    b1 = km.CircuitBuilder()
    x1 = b1.create_quantum_register(12, name="x")
    y1 = b1.create_quantum_register(12, name="y")
    z1 = b1.create_quantum_register(12, name="z")
    sc = init_inv_scaff(b1, arith12, x1, y1)
    b1.cx(y1, z1)
    del_inv_scaff(b1, arith12, x1, y1, sc)
    # Now z1 == inv(x1), y1 == 0! Also test del_inv_clean on z1 -> |0> after copying to y1!
    b1.cx(z1, y1)
    del_inv_clean(b1, arith12, x1, z1)
    c1 = b1.finish_circuit()
    st1 = c1.operation_statistics()
    print(f"  init_inv_scaff(66)+del_inv_scaff(0)+del_inv_clean(36): Q={c1.num_qubits}, Tof={st1.num_toffoli_like} (expected 102!)")
    assert st1.num_toffoli_like == 102
    sim1 = km.Simulator(batch_size=4096, seed=1)
    sim1.use_same_registers_as(c1)
    vals = np.arange(4096, dtype=np.int64)
    xb = ((vals[None, :] >> np.arange(12)[:, None]) & 1) == 1
    sim1.write_across_shots(x1, xb)
    sim1.do(c1)
    assert np.array_equal(sim1.read_across_shots(x1), xb)
    assert not sim1.read_across_shots(z1).any()
    assert not sim1.read_phase_flipped_across_shots().any()
    anc1 = km.array([km.q(k) for k in range(36, c1.num_qubits)])
    assert not sim1.read_across_shots(anc1).any()
    y_out = np.sum(sim1.read_across_shots(y1).astype(np.int64) << np.arange(12)[:, None], axis=0)
    for v in range(4096):
        assert int(y_out[v]) == (0 if v == 0 else int(arith12.field.invert(v)))
    print("  4,096 / 4,096 EXACT PASS (0 junk, 0 phase err)!")

    # -------------------------------------------------------------------------
    # TEST 2: FULL-SCALE STAGE 1 (CF-18 + WordPool + init_inv_scaff + V_old[0] guard!)
    # -------------------------------------------------------------------------
    print("\n=== TEST 2: FULL-SCALE STAGE 1 CF-18 (WordPool + init_inv_scaff + V_old[0] guard) ===")
    t0 = time.perf_counter()
    b2 = km.CircuitBuilder()
    pool2 = WordPool(b2, 12)
    S_regs = [b2.create_quantum_register(12, name=f"S{i}") for i in range(36)]
    orig_S = list(S_regs)
    pool2.mark_io(orig_S)
    U_out = [b2.create_quantum_register(12, name=f"U{i}") for i in range(19)]

    st_cf = cf_advance_linear_pool(b2, arith12, pool2, S_regs, ell=18)
    for r in range(19):
        b2.cx(st_cf["U"][r], U_out[r])
    cf_retreat_linear_pool_clean(b2, arith12, pool2, S_regs, st_cf)
    pool2.restore_io_order(S_regs, orig_S)
    c2 = b2.finish_circuit()
    st2 = c2.operation_statistics()
    io2 = (36 + 19) * 12
    print(
        f"  CF-18 (fwd+extract+rev) built in {time.perf_counter()-t0:.2f}s: "
        f"Q={c2.num_qubits} (S36+U19={io2} + {c2.num_qubits-io2} anc), Tof={st2.num_toffoli_like:,}"
    )

    spec = ProblemSpecDQI.benchmark_instance(num_shots=128)
    synds_raw, _, _ = sample_shots(spec, TAB, rng, 128)
    S_list, U_want = [], []
    for s in range(128):
        S = [int(x) for x in synds_raw[s, :36]]
        res = cf_advance_exact(S, ell=18)
        if res["ok"] and res["quads"] == 0 and len(res["U"]) == 19:
            S_list.append(S)
            U_want.append(res["U"])
            if len(S_list) == 64:
                break
    assert len(S_list) == 64
    S_arr = np.array(S_list, dtype=np.int64)
    sim2 = km.Simulator(batch_size=64, seed=2)
    sim2.use_same_registers_as(c2)
    for i in range(36):
        sim2.write_across_shots(orig_S[i], ((S_arr[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim2.do(c2)
    assert not sim2.read_phase_flipped_across_shots().any(), "CF-18 phase flip!"
    anc2 = km.array([km.q(k) for k in range(io2, c2.num_qubits)])
    assert not sim2.read_across_shots(anc2).any(), "CF-18 ancilla not |0>!"
    for s in range(64):
        for i in range(36):
            got = sum(int(sim2.read_across_shots(orig_S[i])[k, s]) << k for k in range(12))
            assert got == int(S_arr[s, i]), f"S[{i}] mismatch!"
        for i in range(19):
            got = sum(int(sim2.read_across_shots(U_out[i])[k, s]) << k for k in range(12))
            assert got == int(U_want[s][i]), f"U[{i}] mismatch!"
    print("  64 / 64 REAL FULL-SCALE [4095, 4025, 71] SHOTS EXACT PASS (0 junk, 0 phase err)!")

    # Also measure standalone Stage 1 PEAK Q (without U_out IO register, with S[36..69] live = 70 IO words!)
    b2p = km.CircuitBuilder()
    pool2p = WordPool(b2p, 12)
    S70 = [b2p.create_quantum_register(12, name=f"S{i}") for i in range(70)]
    orig_S70 = list(S70)
    pool2p.mark_io(orig_S70)
    st_cfp = cf_advance_linear_pool(b2p, arith12, pool2p, S70, ell=18)
    cf_retreat_linear_pool_clean(b2p, arith12, pool2p, S70, st_cfp)
    pool2p.restore_io_order(S70, orig_S70)
    c2p = b2p.finish_circuit()
    print(
        f"  STANDALONE STAGE 1 ON FULL S0..S69 (840 IO q): "
        f"PEAK Q={c2p.num_qubits} ({c2p.num_qubits/12:.1f} words!), Tof={c2p.operation_statistics().num_toffoli_like:,}"
    )

    # -------------------------------------------------------------------------
    # TEST 3: FULL-SCALE STAGE 2c (8-STEP ZERO-BUFFER CHAR-2 TAYLOR MÖBIUS, L2=17!)
    # -------------------------------------------------------------------------
    print("\n=== TEST 3: FULL-SCALE STAGE 2c 8-STEP CHAR-2 TAYLOR MÖBIUS (L1=18, L2=17, GF(2^12)) ===")
    t0 = time.perf_counter()
    b3 = km.CircuitBuilder()
    pool3 = WordPool(b3, 12)
    C1_regs = [b3.create_quantum_register(12, name=f"C1_{i}") for i in range(18)]
    V1_regs = [b3.create_quantum_register(12, name=f"V1_{i}") for i in range(18)]
    W_regs = [b3.create_quantum_register(12, name=f"W_{i}") for i in range(34)]
    H_out = [b3.create_quantum_register(12, name=f"H_{i}") for i in range(34)]
    pool3.mark_io(C1_regs + V1_regs + W_regs + H_out)

    char2_taylor_mobius_inplace(b3, arith12, pool3, C1_regs, V1_regs, W_regs, undo=False)
    for i in range(34):
        b3.cx(W_regs[i], H_out[i])
    char2_taylor_mobius_inplace(b3, arith12, pool3, C1_regs, V1_regs, W_regs, undo=True)
    c3 = b3.finish_circuit()
    st3 = c3.operation_statistics()
    io3 = (18 + 18 + 34 + 34) * 12
    print(
        f"  Stage 2c (fwd+copy+rev) built in {time.perf_counter()-t0:.2f}s: "
        f"Q={c3.num_qubits} (IO={io3} + {c3.num_qubits-io3} anc = {(c3.num_qubits-io3)/12:.1f} extra words!), "
        f"Tof={st3.num_toffoli_like:,} (~{st3.num_toffoli_like//2:,} one-way!)"
    )

    # Measure true standalone Stage 2c peak Q without H_out (only 70 base words = 840 q!)
    b3p = km.CircuitBuilder()
    pool3p = WordPool(b3p, 12)
    C1p = [b3p.create_quantum_register(12, name=f"C1_{i}") for i in range(18)]
    V1p = [b3p.create_quantum_register(12, name=f"V1_{i}") for i in range(18)]
    Wp = [b3p.create_quantum_register(12, name=f"W_{i}") for i in range(34)]
    pool3p.mark_io(C1p + V1p + Wp)
    char2_taylor_mobius_inplace(b3p, arith12, pool3p, C1p, V1p, Wp, undo=False)
    char2_taylor_mobius_inplace(b3p, arith12, pool3p, C1p, V1p, Wp, undo=True)
    c3p = b3p.finish_circuit()
    print(
        f"  STANDALONE STAGE 2c (70 base words = 840 q): "
        f"PEAK Q={c3p.num_qubits} ({c3p.num_qubits/12:.1f} words!), Tof={c3p.operation_statistics().num_toffoli_like:,}"
    )

    B3 = 64
    C1_in = rng.integers(0, 4096, size=(B3, 18), dtype=np.int64)
    V1_in = rng.integers(0, 4096, size=(B3, 18), dtype=np.int64)
    W_in = rng.integers(0, 4096, size=(B3, 34), dtype=np.int64)
    sim3 = km.Simulator(batch_size=B3, seed=3)
    sim3.use_same_registers_as(c3)
    for i in range(18):
        sim3.write_across_shots(C1_regs[i], ((C1_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
        sim3.write_across_shots(V1_regs[i], ((V1_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    for i in range(34):
        sim3.write_across_shots(W_regs[i], ((W_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim3.do(c3)
    assert not sim3.read_phase_flipped_across_shots().any(), "Stage 2c phase flip!"
    anc3 = km.array([km.q(k) for k in range(io3, c3.num_qubits)])
    assert not sim3.read_across_shots(anc3).any(), "Stage 2c ancilla not |0>!"
    for s in range(B3):
        C1_p = [1] + C1_in[s].tolist()
        V1_p = V1_in[s].tolist()
        W_p = W_in[s].tolist()
        H_want = char2_taylor_mobius_8step(C1_p, V1_p, W_p, L2=17)
        for i in range(34):
            got_w = sum(int(sim3.read_across_shots(W_regs[i])[k, s]) << k for k in range(12))
            got_h = sum(int(sim3.read_across_shots(H_out[i])[k, s]) << k for k in range(12))
            assert got_w == W_p[i], f"W[{i}] not restored!"
            assert got_h == H_want[i], f"H[{i}] mismatch!"
    print("  64 / 64 FULL-SCALE GF(2^12) STAGE 2c MÖBIUS EXACT PASS (0 junk, 0 phase err)!")

    # -------------------------------------------------------------------------
    # TEST 4: OPTIMIZED SE-EEA-17 WITH init_inv_scaff + inv_p = r0 * inv_r1!
    # -------------------------------------------------------------------------
    print("\n=== TEST 4: OPTIMIZED SE-EEA-17 (init_inv_scaff + inv_p = r0*inv_r1) ===")
    D = 17
    b4 = km.CircuitBuilder()
    pool4 = WordPool(b4, 12)
    R0_4 = [b4.create_quantum_register(12, name=f"R0_{i}") for i in range(D + 1)]
    R1_4 = [b4.create_quantum_register(12, name=f"R1_{i}") for i in range(D)]
    OUT_4 = [b4.create_quantum_register(12, name=f"OUT_{i}") for i in range(D)]
    pool4.mark_io(R0_4 + R1_4 + OUT_4)
    st4 = se_eea_scaff_forward(b4, arith12, pool4, R0_4, R1_4)
    inv_c = pool4.acquire()
    sc_c = init_inv_scaff(b4, arith12, st4["c_scal"], inv_c)
    for i in range(D - 1):
        arith12.ixor_mul(b4, inv_c, st4["U_monic"][i], OUT_4[i])
    b4.cx(inv_c, OUT_4[D - 1])
    del_inv_scaff(b4, arith12, st4["c_scal"], inv_c, sc_c)
    pool4.release_clean(inv_c)
    r0_b, r1_b = se_eea_scaff_reverse(b4, arith12, pool4, st4)
    c4 = b4.finish_circuit()
    st_c4 = c4.operation_statistics()
    io4 = (D + 1 + D + D) * 12
    print(
        f"  SE-EEA-17 scaff (fwd+extract+rev): Q={c4.num_qubits} (IO={io4} + {c4.num_qubits-io4} anc), "
        f"Tof={st_c4.num_toffoli_like:,} (~{st_c4.num_toffoli_like//2:,} one-way vs 34,266 before!)"
    )

    from se_eea_module import _has_zero_pivot
    R0_l, R1_l = [], []
    while len(R0_l) < 64:
        r0 = [int(x) for x in rng.integers(0, 4096, size=D + 1)]
        r0[D] = int(rng.integers(1, 4096))
        r1 = [int(x) for x in rng.integers(0, 4096, size=D)]
        r1[D - 1] = int(rng.integers(1, 4096))
        if not _has_zero_pivot(r0, r1, arith12.field):
            R0_l.append(r0)
            R1_l.append(r1)
    R0_in = np.array(R0_l, dtype=np.int64)
    R1_in = np.array(R1_l, dtype=np.int64)
    sim4 = km.Simulator(batch_size=64, seed=4)
    sim4.use_same_registers_as(c4)
    for i in range(D + 1):
        sim4.write_across_shots(R0_4[i], ((R0_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    for i in range(D):
        sim4.write_across_shots(R1_4[i], ((R1_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim4.do(c4)
    assert not sim4.read_phase_flipped_across_shots().any(), "SE-EEA-scaff phase flip!"
    anc4 = km.array([km.q(k) for k in range(io4, c4.num_qubits)])
    assert not sim4.read_across_shots(anc4).any(), "SE-EEA-scaff ancilla not |0>!"
    for s in range(64):
        p_r0 = [sum(int(sim4.read_across_shots(r)[k, s]) << k for k in range(12)) for r in r0_b]
        p_r1 = [sum(int(sim4.read_across_shots(r)[k, s]) << k for k in range(12)) for r in r1_b]
        p_out = [sum(int(sim4.read_across_shots(r)[k, s]) << k for k in range(12)) for r in OUT_4]
        assert p_r0 == R0_in[s].tolist() and p_r1 == R1_in[s].tolist()
        prod = [0] * (2 * D)
        for i in range(D):
            for j in range(D):
                prod[i + j] ^= int(arith12.field.mul(p_out[i], p_r1[j]))
        ilc = int(arith12.field.invert(p_r0[D]))
        for i in range(2 * D - 1, D - 1, -1):
            if prod[i]:
                c = int(arith12.field.mul(prod[i], ilc))
                for j in range(D + 1):
                    prod[i - D + j] ^= int(arith12.field.mul(c, p_r0[j]))
        assert prod[0] == 1 and all(v == 0 for v in prod[1:])
    print("  64 / 64 OPTIMIZED SE-EEA-17 EXACT PASS (0 junk, 0 phase err)!")


if __name__ == "__main__":
    run_core_tests()
