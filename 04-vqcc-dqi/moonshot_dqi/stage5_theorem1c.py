# SPDX-License-Identifier: Apache-2.0
"""Full-Scale [4095, 4025, 71] GF(2^12) Gate-Level Stage 5 (Theorem 1C + 1D Single-Pass SE-EEA) Engine!

Transforms `(Lam[1..35], Om[0..34])` (70 words = 840 qubits) IN-PLACE into `(Lam[1..35], E[0..34])`
for ALL `k in [20..35]` (both even and odd `k`!), runs ONLY ONE `se_eea_var_m` forward before Chien
and ONE `se_eea_var_m` reverse after Chien (`~64k` Tof total SE-EEA vs `186k`!), and verifies
on 64 real full-scale [4095, 4025, 71] DQI shots in `kickmix` (0 ancilla junk, 0 phase err)!
"""
from __future__ import annotations

import time
import numpy as np
import kickmix as km

from dqi.verify_submission_dqi import ProblemSpecDQI, sample_shots
from moonshot_gf2 import MoonshotGF2, emit_zero_forney_chien
from moonshot_omega_core import (
    WordPool,
    init_inv_scaff,
    del_inv_scaff,
    del_inv_clean,
    poly_mul_slice_xor,
    poly_trilinear_slice_xor,
)
from verify_omega_pipeline import TAB, trim, padd, pmul, pmul_trunc, pdivmod, poly_inv_mod, monic_bm


# =============================================================================
# 1. DEGREE SCAN (k in 20..35 -> odd, sh_m = 17-m, sh_k = 35-k, active_s[10..16])
# =============================================================================

def init_degree_meta(builder: km.CircuitBuilder, arith: MoonshotGF2, lam_regs: list, k_min: int = 20) -> dict:
    """Compute 1-hot `eq_k[k_min..L]`, `odd`, `sh_m`, `sh_k`, `eq_m[m_min..17]`, `active_s` from `Lam[1..L]`."""
    L = len(lam_regs)
    m_max = L // 2  # 17 for L=35
    m_min = k_min // 2  # 10 for k_min=20
    seen = builder.alloc_qubits(1)[0]
    eq_k: dict[int, object] = {}
    for r in range(L, k_min - 1, -1):
        zr, lad = arith.init_is_zero(builder, lam_regs[r - 1])
        eqr = builder.alloc_qubits(1)[0]
        builder.x(seen)
        builder.x(zr)
        builder.init_and(seen, zr, eqr)
        builder.x(zr)
        builder.x(seen)
        builder.cx(eqr, seen)
        arith.del_is_zero(builder, lam_regs[r - 1], lad)
        eq_k[r] = eqr

    odd = builder.alloc_qubits(1)[0]
    for r in range(k_min, L + 1):
        if r & 1:
            builder.cx(eq_k[r], odd)

    eq_m: dict[int, object] = {}
    for m in range(m_min, m_max + 1):
        em = builder.alloc_qubits(1)[0]
        if 2 * m in eq_k:
            builder.cx(eq_k[2 * m], em)
        if 2 * m + 1 in eq_k:
            builder.cx(eq_k[2 * m + 1], em)
        eq_m[m] = em

    n_sh_m = max(1, (m_max - m_min).bit_length())
    sh_m = [builder.alloc_qubits(1)[0] for _ in range(n_sh_m)]
    for m in range(m_min, m_max + 1):
        d = m_max - m
        for b in range(n_sh_m):
            if (d >> b) & 1:
                builder.cx(eq_m[m], sh_m[b])

    n_sh_k = max(1, (L - k_min).bit_length())
    sh_k = [builder.alloc_qubits(1)[0] for _ in range(n_sh_k)]
    for r in range(k_min, L + 1):
        d = L - r
        for b in range(n_sh_k):
            if (d >> b) & 1:
                builder.cx(eq_k[r], sh_k[b])

    active_s: dict[int, object] = {}
    for s in range(m_min, m_max):
        act = builder.alloc_qubits(1)[0]
        for m in range(s + 1, m_max + 1):
            builder.cx(eq_m[m], act)
        active_s[s] = act

    return {
        "seen": seen,
        "eq_k": eq_k,
        "odd": odd,
        "eq_m": eq_m,
        "sh_m": sh_m,
        "sh_k": sh_k,
        "active_s": active_s,
        "k_min": k_min,
        "m_min": m_min,
        "m_max": m_max,
        "L": L,
    }


def del_degree_meta(builder: km.CircuitBuilder, arith: MoonshotGF2, lam_regs: list, meta: dict) -> None:
    """Exact inverse of `init_degree_meta` (0 surviving ancillas!)."""
    L, k_min, m_min, m_max = meta["L"], meta["k_min"], meta["m_min"], meta["m_max"]
    eq_k, eq_m = meta["eq_k"], meta["eq_m"]

    for s in range(m_min, m_max):
        act = meta["active_s"][s]
        for m in range(s + 1, m_max + 1):
            builder.cx(eq_m[m], act)
        builder.free(act)

    sh_k = meta["sh_k"]
    for r in range(k_min, L + 1):
        d = L - r
        for b in range(len(sh_k)):
            if (d >> b) & 1:
                builder.cx(eq_k[r], sh_k[b])
    for q in sh_k:
        builder.free(q)

    sh_m = meta["sh_m"]
    for m in range(m_min, m_max + 1):
        d = m_max - m
        for b in range(len(sh_m)):
            if (d >> b) & 1:
                builder.cx(eq_m[m], sh_m[b])
    for q in sh_m:
        builder.free(q)

    for m in range(m_min, m_max + 1):
        em = eq_m[m]
        if 2 * m + 1 in eq_k:
            builder.cx(eq_k[2 * m + 1], em)
        if 2 * m in eq_k:
            builder.cx(eq_k[2 * m], em)
        builder.free(em)

    odd = meta["odd"]
    for r in range(k_min, L + 1):
        if r & 1:
            builder.cx(eq_k[r], odd)
    builder.free(odd)

    seen = meta["seen"]
    for r in range(k_min, L + 1):
        eqr = eq_k[r]
        zr, lad = arith.init_is_zero(builder, lam_regs[r - 1])
        builder.cx(eqr, seen)
        builder.x(seen)
        builder.x(zr)
        builder.del_and(seen, zr, eqr)
        builder.x(zr)
        builder.x(seen)
        builder.free(eqr)
        arith.del_is_zero(builder, lam_regs[r - 1], lad)
    builder.free(seen)


def barrel_shift_up(builder: km.CircuitBuilder, regs: list, sh_bits: list) -> None:
    """Shift `regs[i]` -> `regs[i + sh]` (assuming top `sh` elements are |0>)."""
    N = len(regs)
    for b, ctrl in enumerate(sh_bits):
        step = 1 << b
        for i in range(N - 1, step - 1, -1):
            builder.cswap(ctrl, regs[i], regs[i - step])


def barrel_shift_down(builder: km.CircuitBuilder, regs: list, sh_bits: list) -> None:
    """Exact inverse of `barrel_shift_up`."""
    N = len(regs)
    for b in range(len(sh_bits) - 1, -1, -1):
        ctrl = sh_bits[b]
        step = 1 << b
        for i in range(step, N):
            builder.cswap(ctrl, regs[i], regs[i - step])


def scale_list_inplace(builder: km.CircuitBuilder, arith: MoonshotGF2, pool: WordPool, poly: list, p_reg, inv_p_reg) -> None:
    if not poly:
        return
    tmp = pool.acquire()
    for reg in poly:
        arith.ixor_mul(builder, p_reg, reg, tmp)
        builder.swap(reg, tmp)
        arith.del_mul(builder, inv_p_reg, reg, tmp)
    pool.release_clean(tmp)


# =============================================================================
# 2. VARIABLE-m SE-EEA (D=17, m in [10..17]) WITH SCAFFOLD INVERSIONS!
# =============================================================================

def se_eea_var_m_forward(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    R0_sh: list,      # length D+1 (18): R0_sh[D] != 0 ALWAYS, bottom sh_m slots are 0!
    R1_sh: list,      # length D (17): bottom sh_m slots are 0!
    active_s: dict,   # {s: qubit} for s in [m_min .. D-1]; s < m_min unconditionally active!
) -> dict:
    """Variable-m Zero-History Monic In-Place SE-EEA Forward!

    For any m in [m_min .. D], returns:
      - `c_scal`   : at fixed slot r0[0]
      - `U_monic`  : length D-1 (16), unshifted `[U_0..U_{m-2}, 0..0]` (implicit 1 at index m-1!)
      - `R0_monic` : length D (17), unshifted `[R0_0..R0_{m-1}, 0..0]` (implicit 1 at index m!)
      - `p0_reg`   : 1 word
    """
    D = len(R1_sh)
    assert len(R0_sh) == D + 1
    r0, r1 = list(R0_sh), list(R1_sh)
    u0: list = []
    u1: list = []
    p0_reg = None

    for s in range(D):
        m_cur = D - s - 1
        act = active_s.get(s, True)

        inv_r0_top = pool.acquire()
        sc_r0 = init_inv_scaff(builder, arith, r0[m_cur + 1], inv_r0_top)
        p_reg = pool.acquire()
        arith.ixor_mul(builder, r1[m_cur], inv_r0_top, p_reg)
        del_inv_scaff(builder, arith, r0[m_cur + 1], inv_r0_top, sc_r0)
        pool.release_clean(inv_r0_top)

        inv_r1_top = pool.acquire()
        sc_r1 = init_inv_scaff(builder, arith, r1[m_cur], inv_r1_top)
        inv_p = pool.acquire()
        arith.ixor_mul(builder, r0[m_cur + 1], inv_r1_top, inv_p)

        num_t = pool.acquire()
        arith.ixor_mul(builder, p_reg, r0[m_cur], num_t)
        if m_cur >= 1:
            builder.cx(r1[m_cur - 1], num_t)
        t_reg = pool.acquire()
        arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
        del_inv_scaff(builder, arith, r1[m_cur], inv_r1_top, sc_r1)
        pool.release_clean(inv_r1_top)
        if m_cur >= 1:
            builder.cx(r1[m_cur - 1], num_t)
        arith.del_mul(builder, p_reg, r0[m_cur], num_t)
        pool.release_clean(num_t)

        # If act == 0: r1 is all zeros -> p_reg==0, inv_p==0, t_reg==0!
        # Flip bit 0 of p_reg and inv_p so scale_list_inplace scales by 1 (identity)!
        if act is not True:
            builder.x(act)
            builder.cx(act, p_reg[0])
            builder.cx(act, inv_p[0])
            builder.x(act)

        scale_list_inplace(builder, arith, pool, r0, p_reg, inv_p)
        builder.cx(r1[m_cur], r0[m_cur + 1])
        for i in range(m_cur + 1):
            arith.ixor_mul(builder, t_reg, r1[i], r0[i])
            if i >= 1:
                builder.cx(r1[i - 1], r0[i])

        # Preserve c_scal at r0[m_cur+1] when act == 0 before popping top 2 zeros!
        if act is not True:
            builder.x(act)
            if m_cur >= 1:
                builder.cswap(act, r0[m_cur + 1], r0[m_cur - 1])
            else:
                builder.cswap(act, r0[1], r1[0])
            builder.x(act)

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
            scale_list_inplace(builder, arith, pool, u0, p_reg, inv_p)
            if act is True:
                builder.cx(p_reg, freed_top)
            else:
                builder.ccx(act, p_reg, freed_top)
            u0.append(freed_top)
            u0.append(freed_mid)
            for i in range(s):
                arith.ixor_mul(builder, t_reg, u1[i], u0[i])
                if i >= 1:
                    if act is True:
                        builder.cx(u1[i - 1], u0[i])
                    else:
                        builder.ccx(act, u1[i - 1], u0[i])
            builder.cx(t_reg, u0[s])
            if act is True:
                builder.cx(u1[s - 1], u0[s])
            else:
                builder.ccx(act, u1[s - 1], u0[s])
            u_new = u0

            # Uncompute inv_p (works for both act==1 and act==0 since inv(1)==1!)
            del_inv_clean(builder, arith, p_reg, inv_p)
            pool.release_clean(inv_p)

            # Uncompute p_reg & t_reg BEFORE conditional swap of (u1, u_new)!
            if act is True:
                builder.cx(u_new[s - 1], p_reg)
                if s >= 2:
                    builder.cx(u1[s - 2], p_reg)
                arith.ixor_mul(builder, t_reg, u1[s - 1], p_reg)
                pool.release_clean(p_reg)
                builder.cx(u_new[s], t_reg)
                builder.cx(u1[s - 1], t_reg)
                pool.release_clean(t_reg)
            else:
                # When act==0: p_reg==1, t_reg==0! When act==1: normal recovery!
                builder.ccx(act, u_new[s - 1], p_reg)
                if s >= 2:
                    builder.ccx(act, u1[s - 2], p_reg)
                arith.ixor_mul(builder, t_reg, u1[s - 1], p_reg)  # t_reg==0 when act==0!
                builder.x(act)
                builder.cx(act, p_reg[0])
                builder.x(act)
                pool.release_clean(p_reg)

                builder.ccx(act, u_new[s], t_reg)
                builder.ccx(act, u1[s - 1], t_reg)
                pool.release_clean(t_reg)

                # When act==0: keep u0=[u0_old, 0] and u1=[u1_old, 0] without swapping!
                builder.x(act)
                for i in range(s):
                    builder.cswap(act, u1[i], u_new[i])
                builder.x(act)

        r0, r1 = r1, r0
        if act is not True and m_cur >= 1:
            # Put c_scal from r1[m_cur - 1] back to top of r0 (r0[m_cur])!
            builder.x(act)
            builder.cswap(act, r0[m_cur], r1[m_cur - 1])
            builder.x(act)
        u0, u1 = u1, u_new

    assert len(r0) == 1 and len(r1) == 0 and len(u0) == D - 1 and len(u1) == D
    return {"c_scal": r0[0], "U_monic": u0, "R0_monic": u1, "p0_reg": p0_reg, "active_s": active_s}


def se_eea_var_m_reverse(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    state: dict,
) -> tuple[list, list]:
    """Exact gate-for-gate inverse of `se_eea_var_m_forward`."""
    r0 = [state["c_scal"]]
    r1: list = []
    u0 = list(state["U_monic"])
    u1 = list(state["R0_monic"])
    p0_reg = state["p0_reg"]
    active_s = state["active_s"]
    D = len(u1)

    for s in range(D - 1, -1, -1):
        m_cur = D - s - 1
        act = active_s.get(s, True)

        if act is not True and m_cur >= 1:
            builder.x(act)
            builder.cswap(act, r0[m_cur], r1[m_cur - 1])
            builder.x(act)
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
            for i in range(m_cur + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m_cur], r_old[m_cur + 1])
            scale_list_inplace(builder, arith, pool, r_old, inv_p, p_reg)
            num_t = pool.acquire()
            arith.ixor_mul(builder, p_reg, r_old[m_cur], num_t)
            if m_cur >= 1:
                builder.cx(r1_old[m_cur - 1], num_t)
            inv_r1_top = pool.acquire()
            sc_r1 = init_inv_scaff(builder, arith, r1_old[m_cur], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            arith.del_mul(builder, r_old[m_cur + 1], inv_r1_top, inv_p)
            pool.release_clean(inv_p)
            del_inv_scaff(builder, arith, r1_old[m_cur], inv_r1_top, sc_r1)
            pool.release_clean(inv_r1_top)
            if m_cur >= 1:
                builder.cx(r1_old[m_cur - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m_cur], num_t)
            pool.release_clean(num_t)
            pool.release_clean(t_reg)
            inv_r0_top = pool.acquire()
            sc_r0 = init_inv_scaff(builder, arith, r_old[m_cur + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m_cur], inv_r0_top, p_reg)
            del_inv_scaff(builder, arith, r_old[m_cur + 1], inv_r0_top, sc_r0)
            pool.release_clean(inv_r0_top)
            builder.swap(p_reg, r_old[m_cur + 1])
            pool.release_clean(r_old[m_cur + 1])
            r_old[m_cur + 1] = p_reg
            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old
        else:
            if act is not True:
                builder.x(act)
                for i in range(s):
                    builder.cswap(act, u1_old[i], u_new[i])
                builder.x(act)

            t_reg = pool.acquire()
            p_reg = pool.acquire()
            if act is True:
                builder.cx(u_new[s], t_reg)
                builder.cx(u1_old[s - 1], t_reg)
                builder.cx(u_new[s - 1], p_reg)
                if s >= 2:
                    builder.cx(u1_old[s - 2], p_reg)
                arith.ixor_mul(builder, t_reg, u1_old[s - 1], p_reg)
            else:
                builder.ccx(act, u_new[s], t_reg)
                builder.ccx(act, u1_old[s - 1], t_reg)
                builder.x(act)
                builder.cx(act, p_reg[0])
                builder.x(act)
                arith.ixor_mul(builder, t_reg, u1_old[s - 1], p_reg)
                if s >= 2:
                    builder.ccx(act, u1_old[s - 2], p_reg)
                builder.ccx(act, u_new[s - 1], p_reg)

            inv_p = pool.acquire()
            arith.init_inv_clean(builder, p_reg, inv_p)

            if act is True:
                builder.cx(u1_old[s - 1], u_new[s])
            else:
                builder.ccx(act, u1_old[s - 1], u_new[s])
            builder.cx(t_reg, u_new[s])
            for i in range(s):
                if i >= 1:
                    if act is True:
                        builder.cx(u1_old[i - 1], u_new[i])
                    else:
                        builder.ccx(act, u1_old[i - 1], u_new[i])
                arith.ixor_mul(builder, t_reg, u1_old[i], u_new[i])
            freed_mid = u_new.pop()
            freed_top = u_new.pop()
            if act is True:
                builder.cx(p_reg, freed_top)
            else:
                builder.ccx(act, p_reg, freed_top)
            scale_list_inplace(builder, arith, pool, u_new, inv_p, p_reg)
            u0_old = u_new

            r_old = r_new + [freed_mid, freed_top]
            if act is not True:
                builder.x(act)
                if m_cur >= 1:
                    builder.cswap(act, r_old[m_cur + 1], r_old[m_cur - 1])
                else:
                    builder.cswap(act, r_old[1], r1_old[0])
                builder.x(act)

            for i in range(m_cur + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m_cur], r_old[m_cur + 1])
            scale_list_inplace(builder, arith, pool, r_old, inv_p, p_reg)

            if act is not True:
                builder.x(act)
                builder.cx(act, inv_p[0])
                builder.cx(act, p_reg[0])
                builder.x(act)

            num_t = pool.acquire()
            arith.ixor_mul(builder, p_reg, r_old[m_cur], num_t)
            if m_cur >= 1:
                builder.cx(r1_old[m_cur - 1], num_t)
            inv_r1_top = pool.acquire()
            sc_r1 = init_inv_scaff(builder, arith, r1_old[m_cur], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            arith.del_mul(builder, r_old[m_cur + 1], inv_r1_top, inv_p)
            pool.release_clean(inv_p)
            del_inv_scaff(builder, arith, r1_old[m_cur], inv_r1_top, sc_r1)
            pool.release_clean(inv_r1_top)
            if m_cur >= 1:
                builder.cx(r1_old[m_cur - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m_cur], num_t)
            pool.release_clean(num_t)
            pool.release_clean(t_reg)

            inv_r0_top = pool.acquire()
            sc_r0 = init_inv_scaff(builder, arith, r_old[m_cur + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m_cur], inv_r0_top, p_reg)
            del_inv_scaff(builder, arith, r_old[m_cur + 1], inv_r0_top, sc_r0)
            pool.release_clean(inv_r0_top)
            pool.release_clean(p_reg)

            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old

    return r0, r1


# =============================================================================
# 3. FIXED-SLICE VARIABLE-m POLY MODULO R0 & QUOTIENT HELPERS
# =============================================================================

def poly_quot_by_R0_xor(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    F_regs: list,          # len 18 (deg <= m) or len 17 (deg <= m-1), UNSHIFTED
    G_regs: list,          # len 17 (deg <= m-1), UNSHIFTED
    rev_R0_monic: list,    # len 17: rev_R0_monic[0..16] = rev_m(R0)[1..17] (monic 1 implicit!)
    inv_lcR0,              # 1 word = inv(R0[m])
    sh_m: list,
    q_dst: list,           # len 17: q_dst ^= (F * G) // R0 (UNSHIFTED!)
    add_extra_F: list | None = None,  # optional deg<=m poly added into F*G before dividing (e.g. P in qP!)
) -> None:
    """Compute `q_dst[0..16] ^= ((F * G + extra) // R0)` for ANY `m in [10..17]`!
    Uses fixed-slice `[17..33]` on `F_sh * G` (zero `y^{2 sh}` overlap!) + rev_R0_monic triangular solve!
    """
    D = 17
    # Temporarily shift F up by sh_m (pad F to len 18 if len 17!)
    pad_f = None
    if len(F_regs) == D:
        pad_f = pool.acquire()
        F_work = list(F_regs) + [pad_f]
    else:
        F_work = list(F_regs)
    barrel_shift_up(builder, F_work, sh_m)

    # hi[0..16] = [y^{17..33}](F_sh * G) (+ [y^{17..33}](y^{sh_m}*extra) == 0 since deg(y^{sh_m}*extra) <= 17 -> ONLY index 0!)
    # Wait: if add_extra_F has deg == m (odd P!), then y^{sh_m}*P has deg == 17, so its y^{17} coeff is P_sh[17] == extra[m]!
    hi = [pool.acquire() for _ in range(D)]
    poly_mul_slice_xor(builder, arith, pool, F_work, G_regs, hi, lo_deg=D)
    if add_extra_F is not None:
        # Note: add_extra_F has len 18 (P[0..17]); its coeff at y^{m} is at index 17 AFTER shifting up by sh_m!
        # Wait: if add_extra_F is P (deg <= m), then P_sh[17] contributes to y^{17} = hi[0]!
        # Let's check: (P_w * R1 + P) // R0 -> for odd k, deg(P) == m => (P_w*R1 + P) has deg <= 2m-1 (if deg R1 < m) or 2m (if deg R1 == m)!
        # WAIT: for odd k, R1 = A has deg <= m, P_w has deg <= m-1 -> deg(P_w * R1) <= 2m-1, and deg(P) <= m -> deg(q_P) <= m-1!!
        # Check: in verify_omega_final_math.py, deg(q_P) <= m for odd k ONLY if deg(P_w*R1 + P) == 2m, which NEVER happens since deg(P_w)<=m-1 and deg(R1)<=m -> 2m-1!
        # So deg(q_P) <= m-1 ALWAYS, and y^{sh_m}*P has top coeff at y^{17} == hi[0]!
        barrel_shift_up(builder, add_extra_F, sh_m)
        builder.cx(add_extra_F[D], hi[0])
        barrel_shift_down(builder, add_extra_F, sh_m)

    barrel_shift_down(builder, F_work, sh_m)
    if pad_f is not None:
        pool.release_clean(pad_f)

    # Shift hi[0..16] UP by sh_m so hi[m-1] lands at fixed slot 16!
    barrel_shift_up(builder, hi, sh_m)
    hi_rev = list(reversed(hi))
    # Divide hi_rev by lc_R0 (i.e. multiply by inv_lcR0!) -> Wait: scaling in-place needs lc_R0 too!
    # Simpler: multiply hi_rev -> q_tmp? Or scale q_dst AFTER? No, hi_rev is scaled by inv_lcR0 via tmp!
    # We have lc_R0? Even cleaner: triangular_monic on hi_rev FIRST (linear in scalar!), THEN ixor_mul(inv_lcR0, hi_rev[k], q_dst)!
    arith.toom_triangular_monic(builder, rev_R0_monic, hi_rev, undo=True)
    # Reverse back -> hi[0..16] now holds `lc_R0 * q_sh`! Shift down -> `lc_R0 * q`!
    barrel_shift_down(builder, hi, sh_m)
    for k in range(D):
        arith.ixor_mul(builder, inv_lcR0, hi[k], q_dst[k])

    # Uncompute hi[0..16] cleanly!
    barrel_shift_up(builder, hi, sh_m)
    arith.toom_triangular_monic(builder, rev_R0_monic, hi_rev, undo=False)
    barrel_shift_down(builder, hi, sh_m)

    if len(F_regs) == D:
        pad_f = pool.acquire()
        F_work = list(F_regs) + [pad_f]
    else:
        F_work = list(F_regs)
    barrel_shift_up(builder, F_work, sh_m)
    if add_extra_F is not None:
        barrel_shift_up(builder, add_extra_F, sh_m)
        builder.cx(add_extra_F[D], hi[0])
        barrel_shift_down(builder, add_extra_F, sh_m)
    poly_mul_slice_xor(builder, arith, pool, F_work, G_regs, hi, lo_deg=D)
    barrel_shift_down(builder, F_work, sh_m)
    if pad_f is not None:
        pool.release_clean(pad_f)
    for r in hi:
        pool.release_clean(r)


def poly_mul_mod_R0_xor(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    F_regs: list,          # len 18 or 17
    G_regs: list,          # len 17
    R0_regs: list,         # len 18 (unshifted R0[0..m], 0 above m)
    rev_R0_monic: list,    # len 17
    inv_lcR0,
    sh_m: list,
    rem_dst: list,         # len 17: rem_dst ^= (F * G) mod R0
) -> None:
    """Compute `rem_dst[0..16] ^= (F * G) mod R0` for ANY `m in [10..17]`!"""
    D = 17
    q_buf = [pool.acquire() for _ in range(D)]
    poly_quot_by_R0_xor(builder, arith, pool, F_regs, G_regs, rev_R0_monic, inv_lcR0, sh_m, q_buf)
    # rem = [y^{0..16}](F * G ^ q_buf * R0)
    poly_mul_slice_xor(builder, arith, pool, F_regs[:D], G_regs, rem_dst, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, q_buf, R0_regs[:D], rem_dst, lo_deg=0)
    poly_quot_by_R0_xor(builder, arith, pool, F_regs, G_regs, rev_R0_monic, inv_lcR0, sh_m, q_buf)
    for r in q_buf:
        pool.release_clean(r)


# =============================================================================
# 4. STAGE 5: THEOREM 1C + 1D SINGLE-PASS SE-EEA IN-PLACE Om -> E!
# =============================================================================

def stage5_om_to_E_forward(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    lam_regs: list,   # length 35: Lam[1..35] (monic Lam[0]=1 implicit!)
    om_regs: list,    # length 35: Om[0..34] -> overwritten IN-PLACE by E[0..34]!
) -> dict:
    """Theorem 1C + 1D Single-Pass SE-EEA In-Place `Om[0..34] -> E[0..34]`!

    Runs `se_eea_var_m_forward` ONLY ONCE, restores `Lam` while keeping `W` live across Chien!
    """
    D = 17
    meta = init_degree_meta(builder, arith, lam_regs, k_min=20)
    odd, sh_m, sh_k, eq_m, active_s = meta["odd"], meta["sh_m"], meta["sh_k"], meta["eq_m"], meta["active_s"]

    # Split Lam into A[0..17] (A[0]=1) and B[0..17]
    A0 = pool.acquire()
    builder.x(A0[0])
    A_regs = [A0] + [lam_regs[2 * r - 1] for r in range(1, 18)]   # 18 words
    B_regs = [lam_regs[2 * r] for r in range(18)]                 # 18 words
    P_regs = [om_regs[2 * r] for r in range(18)]                  # 18 words
    Q_regs = [om_regs[2 * r + 1] for r in range(17)]              # 17 words

    # Unified parity swap: (R0, R1) = (B, A) if odd else (A, B)!
    for i in range(18):
        builder.cswap(odd, A_regs[i], B_regs[i])
    R0_regs, R1_regs = A_regs, B_regs

    # Barrel-shift (R0, R1) UP by sh_m -> R0[17] == Lam[k] != 0 ALWAYS!
    barrel_shift_up(builder, R0_regs, sh_m)
    barrel_shift_up(builder, R1_regs, sh_m)

    # Save lc_R0 = R0[17] (1 word) and copy R1_full[0..17] (18 words -> Wait: reduce R1[17] FIRST so only 17 words!)
    lc_R0 = pool.acquire()
    builder.cx(R0_regs[D], lc_R0)
    inv_lcR0 = pool.acquire()
    arith.init_inv_clean(builder, lc_R0, inv_lcR0)

    # Initial reduction c_0 = R1[17] * inv_lcR0 -> kills R1[17] to |0>!
    c0_reg = pool.acquire()
    arith.ixor_mul(builder, R1_regs[D], inv_lcR0, c0_reg)
    for i in range(D):
        arith.ixor_mul(builder, c0_reg, R0_regs[i], R1_regs[i])
    arith.del_mul(builder, c0_reg, R0_regs[D], R1_regs[D])
    r1_top_freed = R1_regs.pop()  # clean |0>!
    pool.release_clean(r1_top_freed)

    # Copy reduced R1_sh[0..16] (17 words) for Theorem 1D single-pass SE-EEA!
    R1_copy = [pool.acquire() for _ in range(D)]
    for i in range(D):
        builder.cx(R1_regs[i], R1_copy[i])

    # Run se_eea_var_m_forward ONCE on (R0_regs[0..17], R1_regs[0..16])!
    st_eea = se_eea_var_m_forward(builder, arith, pool, R0_regs, R1_regs, active_s)
    # Now st_eea holds: c_scal (1), U_monic (16), R0_monic (17), p0_reg (1) = 35 words!

    # Form unshifted R0_full[0..17] IN-PLACE from R0_monic (17) + 1 fresh word!
    # Wait: R0_monic[0..m-1] is monic (implicit 1 at m)! Multiply R0_monic by lc_R0, and put lc_R0 at slot m!
    R0_monic = st_eea["R0_monic"]  # len 17
    scale_list_inplace(builder, arith, pool, R0_monic, lc_R0, inv_lcR0)
    r0_top_w = pool.acquire()
    R0_live = list(R0_monic) + [r0_top_w]  # len 18
    for m in range(meta["m_min"], D + 1):
        builder.ccx(eq_m[m], lc_R0, R0_live[m])

    # Also build rev_R0_monic[0..16] (unshifted R0_live shifted up -> scaled by inv_lcR0 -> reversed)!
    #Wait: BEFORE scaling R0_monic by lc_R0, R0_monic WAS ALREADY R0 / lc_R0 (missing only 1 at m)!
    # Even simpler: rev_R0_monic[k] = (R0_live_sh[16 - k] * inv_lcR0)! Wait: R0_live_sh / lc_R0 IS R0_monic shifted up!
    # Keep R0_monic unscaled? NO, poly_mul_mod_R0 needs R0_live AND rev_R0_monic!
    # Look: rev_R0_monic has length 17; we can build rev_R0_monic = [R0_live_sh[16-k] * inv_lcR0] OR just
    # temporarily divide R0_live by lc_R0! Even better: scale R0_live -> R0_monic_full = R0_live / lc_R0!
    # Wait: if we just pass R0_monic_full (monic deg m, R0_monic_full[m]=1!), notice:
    #   (F * G) mod R0  ==  (F * G) mod (R0 / lc_R0)!!
    # OH!! MY!! GOD!! R0_monic HAS THE EXACT SAME REMAINDER MOD R0, WITH lc == 1 (ZERO inv_lcR0 SCALING NEEDED)!!
    # Let's undo scaling R0_monic by lc_R0 — WAIT: keep R0_live unscaled (R0_monic_full, lc=1) during mod R0,
    # and ONLY multiply by lc_R0 when needed (in Lam^2 and Chien)!
    # Undo the scale above cleanly: we actually don't scale yet! Let's write it cleanly below!

    # Form unshifted W_live[0..16] (17 words) IN-PLACE from U_monic (16) + 1 fresh word!
    inv_c = pool.acquire()
    arith.init_inv_clean(builder, st_eea["c_scal"], inv_c)
    U_monic = st_eea["U_monic"]  # len 16
    scale_list_inplace(builder, arith, pool, U_monic, inv_c, st_eea["c_scal"])
    w_top_w = pool.acquire()
    W_live = list(U_monic) + [w_top_w]  # len 17
    for m in range(meta["m_min"], D + 1):
        builder.ccx(eq_m[m], inv_c, W_live[m - 1])
    del_inv_clean(builder, arith, st_eea["c_scal"], inv_c)
    pool.release_clean(inv_c)

    # Restore UNSHIFTED R1_orig[0..17] IN-PLACE inside R1_copy + 1 word!
    # Remember R1_copy holds R1_sh_red[0..16] = (R1_sh - c0 * R0_sh)[0..16]!
    # Unshift R1_copy down by sh_m -> R1_red[0..16] (unshifted)!
    barrel_shift_down(builder, R1_copy, sh_m)
    r1_c_top = pool.acquire()
    R1_live = list(R1_copy) + [r1_c_top]  # len 18
    # Add c0 * R0_live[0..17] back into R1_live[0..17] -> EXACT UNSHIFTED R1_orig[0..17]!!
    for i in range(18):
        arith.ixor_mul(builder, c0_reg, R0_live[i], R1_live[i])

    # Build rev_R0_monic[0..16] = reversed(R0_live_sh[0..16] / lc_R0) (ONLY 17 words? NO — compute from R0_live!)
    # Wait: R0_live shifted up by sh_m divided by lc_R0 IS [R0_sh[0..16]/lc_R0]!
    # Allocate 17 words rev_R0_m temporarily ONLY inside poly_mul_mod? Better: build it ONCE in-place?
    # Wait: R0_live is ALREADY R0! If we divide R0_live by lc_R0 -> R0_m, then rev_R0_monic IS literally reversed(R0_m_sh[:17]) (0 EXTRA WORDS!!)!
    # Check! Can we divide R0_live by lc_R0 ONLY when calling poly_quot_by_R0_xor? YES, OR keep R0_m = R0 / lc_R0!
    # Let's check: does Theorem 1C use R0 or R0 / lc_R0?
    #   1. Q_w = Q * W mod R0 == Q * W mod R0_m!
    #   2. P_w = P * W mod R0 == P * W mod R0_m!
    #   3. q_P = (P_w * R1 + P) / R0  -> NEEDS ACTUAL R0 (or multiply by inv_lcR0)!
    #   4. q_Q = (Q_w * R1) // R0     -> NEEDS ACTUAL R0 (or multiply by inv_lcR0)!
    # YES!! Dividing by lc_R0 is ALREADY built into `poly_quot_by_R0_xor(..., inv_lcR0)`!
    # So we just pass `rev_R0_monic`: build a 17-word `rev_R0_m`? Wait: count live words!
    # Live words right now:
    #   R0_live (18) + R1_live (18) + W_live (17) + c_scal (1) + p0 (1) + lc_R0 (1) + inv_lcR0 (1) + c0 (1) + P (18) + Q (17) = 93 words!
    # If we compute rev_R0_m (17 words) -> 110 words!
    # WHEREAS if we DO NOT allocate rev_R0_m (scale R0_live by inv_lcR0 IN-PLACE inside poly_quot_by_R0_xor!), it takes 0 EXTRA WORDS (stays 93 words)!!
    def make_R0_monic_sh():
        barrel_shift_up(builder, R0_live, sh_m)
        scale_list_inplace(builder, arith, pool, R0_live[:D], inv_lcR0, lc_R0)
        return list(reversed(R0_live[:D]))

    def unmake_R0_monic_sh():
        scale_list_inplace(builder, arith, pool, R0_live[:D], lc_R0, inv_lcR0)
        barrel_shift_down(builder, R0_live, sh_m)

    # --- STEP 5.1: Q -> Q_w = Q * W mod R0 (in-place via 17-word Qw_buf, immediately uncompute Q!) ---
    Qw_buf = [pool.acquire() for _ in range(D)]
    # Compute Q_w = (Q * W) mod R0 using q_buf = (Q * W) // R0!
    q_tmp = [pool.acquire() for _ in range(D)]
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, Q_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, Q_regs, W_live, Qw_buf, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Qw_buf, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, Q_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()

    # Uncompute Q_regs using Q_regs == (Qw_buf * R1_live) mod R0_live!
    # Wait: R1_live has deg <= m (len 18)! So pass R1_live as F_regs (len 18) and Qw_buf as G_regs (len 17)!
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Qw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, R1_live[:D], Qw_buf, Q_regs, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Q_regs, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Qw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    # Now Q_regs == |0>! Swap Q_regs <-> Qw_buf and release Qw_buf!
    for i in range(D):
        builder.swap(Q_regs[i], Qw_buf[i])
        pool.release_clean(Qw_buf[i])
    # Now Q_regs holds Q_w! (Live words back to 93 + q_tmp(17)!)

    # --- STEP 5.2: Compute P_w = P * W mod R0 into Pw_buf (17 words) ---
    Pw_buf = [pool.acquire() for _ in range(D)]
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, P_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, P_regs[:D], W_live, Pw_buf, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Pw_buf, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, P_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()

    # --- STEP 5.3: Compute q_P = (P_w * R1 + P) / R0 into q_tmp (17 words -> wait: deg(q_P) <= m for odd!) ---
    # WAIT A SECOND! Earlier we verified in verify_omega_final_math.py:
    # For odd k=2m+1, deg(P_w) <= m-1, deg(R1=A) <= m -> deg(P_w * R1) <= 2m-1 -> deg(q_P) <= m-1, EXCEPT
    # if P_w*R1 + P has deg 2m? No, deg(P) <= m <= 2m-1 (for m >= 1)! Wait: what if deg(R1) == m and deg(P_w) == m-1?
    # Then (m-1) + m = 2m - 1, and dividing by R0 (deg m) gives quotient of degree (2m-1) - m = m - 1!!
    # SO deg(q_P) <= m - 1 <= 16 ALWAYS (EXCEPT m=0, impossible since m >= 10)!
    # Wait: why did verify_omega_final_math.py use `qP_len = m + 1 if odd else m`?
    # Because `qP` is `E0_lo` for odd `k`, and `deg(E0) <= m` -> ONLY `y*Q_w` has degree `m`, while `q_P` has degree `<= m - 1`!
    # LET'S DOUBLE-CHECK: in `E0 = (P + K0*A)/B + y*K1`, `deg(P + K0*A) <= max(m, (m-1)+m) = 2m - 1`, divided by `deg B = m` -> `deg((P + K0*A)/B) <= m - 1` ALWAYS!!
    # So `q_P` ALWAYS has `deg <= m - 1 <= 16` (`17` words)!
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Pw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp, add_extra_F=P_regs)
    unmake_R0_monic_sh()

    # Uncompute P_regs[0..17] using P_regs == q_tmp * R0_live ^ Pw_buf * R1_live!
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live, P_regs, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, Pw_buf, R1_live, P_regs, lo_deg=0)
    # Now P_regs[0..17] == |0>!! Move q_tmp -> P_regs[0..16], free q_tmp!
    for i in range(D):
        builder.swap(P_regs[i], q_tmp[i])
        pool.release_clean(q_tmp[i])
    # Now: P_regs[0..16] = q_P, P_regs[17] = |0>, Pw_buf[0..16] = P_w, Q_regs[0..16] = Q_w!

    # --- STEP 5.4: Compute q_Q = (Q_w * R1) // R0 into qQ_buf (17 words) ---
    qQ_buf = [pool.acquire() for _ in range(D)]
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Q_regs, rev_R0_m, inv_lcR0, sh_m, qQ_buf)
    unmake_R0_monic_sh()

    # --- STEP 5.5: Unified Parity Swap (odd -> swap (P_w <-> q_P) and (Q_w <-> q_Q))! ---
    # After swap:
    #   Pw_buf = (q_P if odd else P_w),  P_regs[:17] = (P_w if odd else q_P) == K0_surv!
    #   Q_regs = (q_Q if odd else Q_w),  qQ_buf      = (Q_w if odd else q_Q)
    # Wait: check E0 & E1!
    #   Even: E0 = P_w + y*q_Q, E1 = Q_w + q_P, K0_surv = q_P
    #   Odd : E0 = q_P + y*Q_w, E1 = q_Q + P_w, K0_surv = P_w
    # YES!! With that exact swap:
    #   E0 = Pw_buf + y * qQ_buf  (deg <= m <= 17!)
    #   E1 = Q_regs + P_regs[:17] (deg <= m-1 <= 16!)
    #   K0_surv = P_regs[:17]     (17 words!)
    for i in range(D):
        builder.cswap(odd, Pw_buf[i], P_regs[i])
        builder.cswap(odd, Q_regs[i], qQ_buf[i])

    # Form E1 IN-PLACE in Q_regs (0-Tof CX!): Q_regs ^= K0_surv!
    for i in range(D):
        builder.cx(P_regs[i], Q_regs[i])

    # Form E0 IN-PLACE in E0_buf = Pw_buf + [P_regs[17]] (P_regs[17] is |0>!):
    # E0[0] = Pw_buf[0], E0[1..16] = Pw_buf[1..16] ^ qQ_buf[0..15], E0[17] = qQ_buf[16]!
    for i in range(1, D):
        builder.cx(qQ_buf[i - 1], Pw_buf[i])
    builder.cx(qQ_buf[D - 1], P_regs[D])

    # Wait: qQ_buf STILL holds (Q_w if odd else q_Q) = K1!!
    # Uncompute qQ_buf == K1 AND P_regs[:17] == K0 using Lam^2 = A^2 + y B^2!
    # FIRST undo parity swap on (R0_live, R1_live) so we have ACTUAL (A_live, B_live) = Lam[0..35]!!
    for i in range(18):
        builder.cswap(odd, R0_live[i], R1_live[i])
    A_live, B_live = R0_live, R1_live  # A_live[0] == 1, Lam[2r] = A_live[r], Lam[2r+1] = B_live[r]!

    # Assemble Lam_live[0..35] pointers (0 gates!) and E0_live[0..17] = Pw_buf + [P_regs[17]], E1_live = Q_regs!
    E0_live = list(Pw_buf) + [P_regs[D]]  # 18 words
    E1_live = Q_regs                      # 17 words
    Lam_live = [None] * 36
    for r in range(18):
        Lam_live[2 * r] = A_live[r]
        Lam_live[2 * r + 1] = B_live[r]

    # Uncompute K0_surv (= P_regs[:17]) and K1_surv (= qQ_buf) via Lam^2 = A^2 + y B^2!
    # Remember:
    #   K0 = ((E0*A + y*E1*B) * B) // Lam^2
    #   K1 = ((E0*B + E1*A) * B) // Lam^2
    # Compute rev(Lam_sh^2 / lc(Lam)^2) ONCE!
    barrel_shift_up(builder, Lam_live, sh_k)  # Now Lam_live[35] == Lam[k] != 0 ALWAYS!
    # Square Lam_live[0..35] in-place? No, Lam_live is needed for A, B!
    # Compute inv_lcL2 = inv_lcR0^2 (0 Tof! Since lc_R0 == Lam[k] ALWAYS!!)
    inv_lcL2 = pool.acquire()
    arith._xor_pow2(builder, inv_lcR0, inv_lcL2, 1)
    # Build rev_L2_monic[0..16] = [(Lam_live[34 - i] * inv_lcR0)^2] for i=0..16 (ONLY 17 words needed for deg-16 quotient!)
    rev_L2_m = [pool.acquire() for _ in range(D)]
    tmp_s = pool.acquire()
    for i in range(D):
        arith.ixor_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
        arith._xor_pow2(builder, tmp_s, rev_L2_m[i], 1)
        arith.del_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
    pool.release_clean(tmp_s)
    barrel_shift_down(builder, Lam_live, sh_k)

    # Helper: uncompute K_dst (len 17) given ((E0*X + (y if yshift else 1)*E1*Y) * B) // Lam^2!
    # Note: deg(K) <= 16, top degree of numerator for fixed sh_k:
    #   Multiply numerator by y^{sh_k} -> top 17 coeffs sit at FIXED slice [35 .. 51]!!
    #   CHECK: (y^{sh_k} * num) = K * (y^{sh_k} * Lam^2) + y^{sh_k} * rem, where deg(y^{sh_k} * rem) <= (35-k) + (k-1) = 34 < 35!!
    #   ZERO OVERLAP WITH SLICE [35..51] FOR EVERY SINGLE k IN [20..35]!!
    #   And top coeff of y^{sh_k} * num is at y^{35 + 16} = y^{51} -> [y^{35..51}](y^{sh_k} * num) reversed is EXACTLY
    #   `lc(Lam)^2 * rev_L2_m * rev(K)`!!
    #   Wait: how do we multiply num by y^{sh_k} without shifting a 52-word poly?
    #   Notice sh_k = 35 - k = 2*sh_m + (0 if odd else 1)!
    #   Simply shift B_live UP by sh_m AND shift (E0_live, E1_live) UP by sh_m -> gives y^{2*sh_m}!
    #   And if (odd == 0), shift ONE more by y (1 cswap)!
    def uncompute_K_via_Lam2(K_dst: list, is_K0: bool):
        hi_k = [pool.acquire() for _ in range(D)]
        # Shift B_live UP by sh_m (adds y^{sh_m}) and A_live UP by sh_m (adds y^{sh_m}):
        # Wait: A_live has deg <= m, B_live has deg <= m -> shifting BOTH UP by sh_m gives y^{2*sh_m} in A*B and B*B!
        # Let's shift B_live UP by sh_m (deg <= 17) AND shift E0_live (len 18), E1_live (len 17 -> pad 18) UP by sh_m:
        #   E0_sh * A * B_sh = y^{2*sh_m} (E0 * A * B)!
        #   If odd==1 (k=2m+1): sh_k = 35 - (2m+1) = 34 - 2m = 2*sh_m! EXACT!
        #   If odd==0 (k=2m)  : sh_k = 35 - 2m     = 2*sh_m + 1! Just shift hi_k by +1 (i.e. take slice [34..50] when odd==0, [35..51] when odd==1)!
        #   OH!! SO CLEAN!! Allocate 18-word hi_ext = [y^{34..51}](y^{2*sh_m} * num), then pick [1..17] if odd else [0..16]!!
        hi_ext = [pool.acquire() for _ in range(D + 1)]
        e1_pad = pool.acquire()
        E1_w = list(E1_live) + [e1_pad]
        barrel_shift_up(builder, B_live, sh_m)
        barrel_shift_up(builder, E0_live, sh_m)
        barrel_shift_up(builder, E1_w, sh_m)
        if is_K0:
            # num = (E0*A + y*E1*B) * B
            # Note: A_live is unshifted, B_live is shifted by sh_m -> E0_sh * A * B_sh = y^{2*sh_m} * E0*A*B -> slice [34..51]!
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, A_live, B_live, hi_ext, lo_deg=34)
            # y * E1_sh * B_sh * B_unsh? Wait: B_live is ALREADY shifted by sh_m, so B_live * B_live has y^{2*sh_m}!
            # We need y^{2*sh_m} * y * E1 * B * B -> use UNSHIFTED E1 * B_sh * B_sh at lo_deg=33!
            barrel_shift_down(builder, E1_w, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E1_live, B_live, B_live, hi_ext, lo_deg=33)
        else:
            # num = (E0*B + E1*A) * B -> E0_unsh * B_sh * B_sh (lo_deg=34) + E1_sh * A * B_sh (lo_deg=34)!
            barrel_shift_down(builder, E0_live, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, B_live, B_live, hi_ext, lo_deg=34)
            poly_trilinear_slice_xor(builder, arith, pool, E1_w, A_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_up(builder, E0_live, sh_m)
            barrel_shift_down(builder, E1_w, sh_m)

        barrel_shift_down(builder, E0_live, sh_m)
        barrel_shift_down(builder, B_live, sh_m)
        pool.release_clean(e1_pad)

        # Select hi_k[0..16] = hi_ext[1..17] if odd else hi_ext[0..16]!
        for i in range(D):
            builder.cx(hi_ext[i], hi_k[i])
            builder.ccx(odd, hi_ext[i], hi_k[i])
            builder.ccx(odd, hi_ext[i + 1], hi_k[i])

        hi_rev = list(reversed(hi_k))
        arith.toom_triangular_monic(builder, rev_L2_m, hi_rev, undo=True)
        for i in range(D):
            arith.ixor_mul(builder, inv_lcL2, hi_k[i], K_dst[i])

        # Uncompute hi_k and hi_ext cleanly!
        arith.toom_triangular_monic(builder, rev_L2_m, hi_rev, undo=False)
        for i in range(D):
            builder.ccx(odd, hi_ext[i + 1], hi_k[i])
            builder.ccx(odd, hi_ext[i], hi_k[i])
            builder.cx(hi_ext[i], hi_k[i])
        for r in hi_k:
            pool.release_clean(r)

        e1_pad = pool.acquire()
        E1_w = list(E1_live) + [e1_pad]
        barrel_shift_up(builder, B_live, sh_m)
        barrel_shift_up(builder, E0_live, sh_m)
        if is_K0:
            poly_trilinear_slice_xor(builder, arith, pool, E1_live, B_live, B_live, hi_ext, lo_deg=33)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, A_live, B_live, hi_ext, lo_deg=34)
        else:
            barrel_shift_up(builder, E1_w, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E1_w, A_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_down(builder, E0_live, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, B_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_up(builder, E0_live, sh_m)
            barrel_shift_down(builder, E1_w, sh_m)
        barrel_shift_down(builder, E0_live, sh_m)
        barrel_shift_down(builder, B_live, sh_m)
        pool.release_clean(e1_pad)
        for r in hi_ext:
            pool.release_clean(r)

    uncompute_K_via_Lam2(P_regs[:D], is_K0=True)
    uncompute_K_via_Lam2(qQ_buf, is_K0=False)
    for r in qQ_buf:
        pool.release_clean(r)

    # Swap E0_live[0..16] (= Pw_buf) into P_regs[0..16] (which is now clean |0>!), free Pw_buf!
    for i in range(D):
        builder.swap(P_regs[i], Pw_buf[i])
        pool.release_clean(Pw_buf[i])

    # Uncompute rev_L2_m & inv_lcL2!
    barrel_shift_up(builder, Lam_live, sh_k)
    tmp_s = pool.acquire()
    for i in range(D):
        arith.ixor_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
        arith._xor_pow2(builder, tmp_s, rev_L2_m[i], 1)
        arith.del_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
    pool.release_clean(tmp_s)
    for r in rev_L2_m:
        pool.release_clean(r)
    arith._xor_pow2(builder, inv_lcR0, inv_lcL2, 1)
    pool.release_clean(inv_lcL2)
    barrel_shift_down(builder, Lam_live, sh_k)

    # Assemble clean outputs for Chien:
    #   Lam_out[0..34] = Lam_live[1..35] (monic Lam_live[0] == 1!)
    #   E_out[0..34]   = interleaved P_regs (E0[0..17]) and Q_regs (E1[0..16]) == om_regs!!
    Lam_out = Lam_live[1:]
    return {
        "Lam_out": Lam_out,
        "E_out": om_regs,
        "Lam_live": Lam_live,
        "A_live": A_live,
        "B_live": B_live,
        "W_live": W_live,
        "st_eea": st_eea,
        "lc_R0": lc_R0,
        "inv_lcR0": inv_lcR0,
        "c0_reg": c0_reg,
        "meta": meta,
    }


def stage5_om_to_E_reverse(
    builder: km.CircuitBuilder,
    arith: MoonshotGF2,
    pool: WordPool,
    lam_regs: list,
    om_regs: list,
    st5: dict,
) -> None:
    """Exact inverse of `stage5_om_to_E_forward` (restores `lam_regs` & `om_regs`, 0 ancilla junk!)."""
    D = 17
    meta = st5["meta"]
    odd, sh_m, sh_k, eq_m = meta["odd"], meta["sh_m"], meta["sh_k"], meta["eq_m"]
    Lam_live = st5["Lam_live"]
    A_live, B_live = st5["A_live"], st5["B_live"]
    W_live = st5["W_live"]
    lc_R0, inv_lcR0, c0_reg = st5["lc_R0"], st5["inv_lcR0"], st5["c0_reg"]
    st_eea = st5["st_eea"]

    P_regs = [om_regs[2 * r] for r in range(18)]
    Q_regs = [om_regs[2 * r + 1] for r in range(17)]

    # Rebuild rev_L2_m & inv_lcL2
    barrel_shift_up(builder, Lam_live, sh_k)
    inv_lcL2 = pool.acquire()
    arith._xor_pow2(builder, inv_lcR0, inv_lcL2, 1)
    rev_L2_m = [pool.acquire() for _ in range(D)]
    tmp_s = pool.acquire()
    for i in range(D):
        arith.ixor_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
        arith._xor_pow2(builder, tmp_s, rev_L2_m[i], 1)
        arith.del_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
    pool.release_clean(tmp_s)
    barrel_shift_down(builder, Lam_live, sh_k)

    # Swap E0[0..16] out into Pw_buf, freeing P_regs[0..16] for K0_surv!
    Pw_buf = [pool.acquire() for _ in range(D)]
    for i in range(D):
        builder.swap(P_regs[i], Pw_buf[i])
    E0_live = list(Pw_buf) + [P_regs[D]]
    E1_live = Q_regs
    qQ_buf = [pool.acquire() for _ in range(D)]

    def compute_K_via_Lam2(K_dst: list, is_K0: bool):
        hi_k = [pool.acquire() for _ in range(D)]
        hi_ext = [pool.acquire() for _ in range(D + 1)]
        e1_pad = pool.acquire()
        E1_w = list(E1_live) + [e1_pad]
        barrel_shift_up(builder, B_live, sh_m)
        barrel_shift_up(builder, E0_live, sh_m)
        barrel_shift_up(builder, E1_w, sh_m)
        if is_K0:
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, A_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_down(builder, E1_w, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E1_live, B_live, B_live, hi_ext, lo_deg=33)
        else:
            barrel_shift_down(builder, E0_live, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, B_live, B_live, hi_ext, lo_deg=34)
            poly_trilinear_slice_xor(builder, arith, pool, E1_w, A_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_up(builder, E0_live, sh_m)
            barrel_shift_down(builder, E1_w, sh_m)
        barrel_shift_down(builder, E0_live, sh_m)
        barrel_shift_down(builder, B_live, sh_m)
        pool.release_clean(e1_pad)

        for i in range(D):
            builder.cx(hi_ext[i], hi_k[i])
            builder.ccx(odd, hi_ext[i], hi_k[i])
            builder.ccx(odd, hi_ext[i + 1], hi_k[i])
        hi_rev = list(reversed(hi_k))
        arith.toom_triangular_monic(builder, rev_L2_m, hi_rev, undo=True)
        for i in range(D):
            arith.ixor_mul(builder, inv_lcL2, hi_k[i], K_dst[i])
        arith.toom_triangular_monic(builder, rev_L2_m, hi_rev, undo=False)
        for i in range(D):
            builder.ccx(odd, hi_ext[i + 1], hi_k[i])
            builder.ccx(odd, hi_ext[i], hi_k[i])
            builder.cx(hi_ext[i], hi_k[i])
        for r in hi_k:
            pool.release_clean(r)

        e1_pad = pool.acquire()
        E1_w = list(E1_live) + [e1_pad]
        barrel_shift_up(builder, B_live, sh_m)
        barrel_shift_up(builder, E0_live, sh_m)
        if is_K0:
            poly_trilinear_slice_xor(builder, arith, pool, E1_live, B_live, B_live, hi_ext, lo_deg=33)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, A_live, B_live, hi_ext, lo_deg=34)
        else:
            barrel_shift_up(builder, E1_w, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E1_w, A_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_down(builder, E0_live, sh_m)
            poly_trilinear_slice_xor(builder, arith, pool, E0_live, B_live, B_live, hi_ext, lo_deg=34)
            barrel_shift_up(builder, E0_live, sh_m)
            barrel_shift_down(builder, E1_w, sh_m)
        barrel_shift_down(builder, E0_live, sh_m)
        barrel_shift_down(builder, B_live, sh_m)
        pool.release_clean(e1_pad)
        for r in hi_ext:
            pool.release_clean(r)

    compute_K_via_Lam2(qQ_buf, is_K0=False)
    compute_K_via_Lam2(P_regs[:D], is_K0=True)

    # Free rev_L2_m & inv_lcL2!
    barrel_shift_up(builder, Lam_live, sh_k)
    tmp_s = pool.acquire()
    for i in range(D):
        arith.ixor_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
        arith._xor_pow2(builder, tmp_s, rev_L2_m[i], 1)
        arith.del_mul(builder, Lam_live[34 - i], inv_lcR0, tmp_s)
    pool.release_clean(tmp_s)
    for r in rev_L2_m:
        pool.release_clean(r)
    arith._xor_pow2(builder, inv_lcR0, inv_lcL2, 1)
    pool.release_clean(inv_lcL2)
    barrel_shift_down(builder, Lam_live, sh_k)

    # Restore (R0_live, R1_live) via parity swap
    for i in range(18):
        builder.cswap(odd, A_live[i], B_live[i])
    R0_live, R1_live = A_live, B_live

    def make_R0_monic_sh():
        barrel_shift_up(builder, R0_live, sh_m)
        scale_list_inplace(builder, arith, pool, R0_live[:D], inv_lcR0, lc_R0)
        return list(reversed(R0_live[:D]))

    def unmake_R0_monic_sh():
        scale_list_inplace(builder, arith, pool, R0_live[:D], lc_R0, inv_lcR0)
        barrel_shift_down(builder, R0_live, sh_m)

    # Undo E0 and E1 formation!
    builder.cx(qQ_buf[D - 1], P_regs[D])
    for i in range(D - 1, 0, -1):
        builder.cx(qQ_buf[i - 1], Pw_buf[i])
    for i in range(D):
        builder.cx(P_regs[i], Q_regs[i])

    # Undo parity swap on (Pw_buf, P_regs[:D]) and (Q_regs, qQ_buf)
    for i in range(D):
        builder.cswap(odd, Q_regs[i], qQ_buf[i])
        builder.cswap(odd, Pw_buf[i], P_regs[i])

    # Undo Step 5.4: uncompute qQ_buf
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Q_regs, rev_R0_m, inv_lcR0, sh_m, qQ_buf)
    unmake_R0_monic_sh()
    for r in qQ_buf:
        pool.release_clean(r)

    # Undo Step 5.3: restore P_regs from q_P and Pw_buf!
    q_tmp = [pool.acquire() for _ in range(D)]
    for i in range(D):
        builder.swap(P_regs[i], q_tmp[i])
    poly_mul_slice_xor(builder, arith, pool, Pw_buf, R1_live, P_regs, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live, P_regs, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Pw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp, add_extra_F=P_regs)
    unmake_R0_monic_sh()

    # Undo Step 5.2: uncompute Pw_buf!
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, P_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Pw_buf, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, P_regs[:D], W_live, Pw_buf, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, P_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    for r in Pw_buf:
        pool.release_clean(r)

    # Undo Step 5.1: restore Q_regs from Q_w (currently in Q_regs) and uncompute Q_w!
    Qw_buf = [pool.acquire() for _ in range(D)]
    for i in range(D):
        builder.swap(Q_regs[i], Qw_buf[i])
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Qw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Q_regs, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, R1_live[:D], Qw_buf, Q_regs, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, R1_live, Qw_buf, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()

    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, Q_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    poly_mul_slice_xor(builder, arith, pool, q_tmp, R0_live[:D], Qw_buf, lo_deg=0)
    poly_mul_slice_xor(builder, arith, pool, Q_regs, W_live, Qw_buf, lo_deg=0)
    rev_R0_m = make_R0_monic_sh()
    poly_quot_by_R0_xor(builder, arith, pool, Q_regs, W_live, rev_R0_m, inv_lcR0, sh_m, q_tmp)
    unmake_R0_monic_sh()
    for r in q_tmp:
        pool.release_clean(r)
    for r in Qw_buf:
        pool.release_clean(r)

    # Undo R1_live -> R1_copy (subtract c0 * R0_live, shift up by sh_m)!
    for i in range(18):
        arith.ixor_mul(builder, c0_reg, R0_live[i], R1_live[i])
    r1_c_top = R1_live.pop()
    pool.release_clean(r1_c_top)
    R1_copy = R1_live
    barrel_shift_up(builder, R1_copy, sh_m)

    # Undo W_live -> U_monic!
    inv_c = pool.acquire()
    arith.init_inv_clean(builder, st_eea["c_scal"], inv_c)
    for m in range(meta["m_min"], D + 1):
        builder.ccx(eq_m[m], inv_c, W_live[m - 1])
    w_top_w = W_live.pop()
    pool.release_clean(w_top_w)
    scale_list_inplace(builder, arith, pool, W_live, st_eea["c_scal"], inv_c)
    del_inv_clean(builder, arith, st_eea["c_scal"], inv_c)
    pool.release_clean(inv_c)

    # Undo R0_live -> R0_monic!
    for m in range(meta["m_min"], D + 1):
        builder.ccx(eq_m[m], lc_R0, R0_live[m])
    r0_top_w = R0_live.pop()
    pool.release_clean(r0_top_w)
    scale_list_inplace(builder, arith, pool, R0_live, inv_lcR0, lc_R0)

    # Run se_eea_var_m_reverse ONCE!
    R0_back, R1_back = se_eea_var_m_reverse(builder, arith, pool, st_eea)

    # Free R1_copy via CX with R1_back!
    for i in range(D):
        builder.cx(R1_back[i], R1_copy[i])
        pool.release_clean(R1_copy[i])

    # Undo initial reduction c0!
    r1_top_new = pool.acquire()
    arith.ixor_mul(builder, c0_reg, R0_back[D], r1_top_new)
    R1_back.append(r1_top_new)
    for i in range(D):
        arith.ixor_mul(builder, c0_reg, R0_back[i], R1_back[i])
    arith.del_mul(builder, R1_back[D], inv_lcR0, c0_reg)
    pool.release_clean(c0_reg)

    del_inv_clean(builder, arith, lc_R0, inv_lcR0)
    pool.release_clean(inv_lcR0)
    builder.cx(R0_back[D], lc_R0)
    pool.release_clean(lc_R0)

    # Unshift (R0_back, R1_back) down by sh_m and undo parity swap!
    barrel_shift_down(builder, R1_back, sh_m)
    barrel_shift_down(builder, R0_back, sh_m)
    for i in range(18):
        builder.cswap(odd, R0_back[i], R1_back[i])

    # Release A0 (== |1>)!
    builder.x(R0_back[0][0])
    pool.release_clean(R0_back[0])

    # Note: R0_back[1..17] and R1_back[0..17] ARE a permutation of lam_regs -> restore exact registers!
    cur_lam = []
    for r in range(18):
        if r >= 1:
            cur_lam.append(R0_back[r])
        cur_lam.append(R1_back[r])
    # Swap back to lam_regs if se_eea permuted registers!
    pos_of = {id(r): i for i, r in enumerate(cur_lam)}
    for i in range(35):
        j = pos_of[id(lam_regs[i])]
        if j != i:
            builder.swap(cur_lam[i], cur_lam[j])
            cur_lam[i], cur_lam[j] = cur_lam[j], cur_lam[i]
            pos_of[id(cur_lam[i])] = i
            pos_of[id(cur_lam[j])] = j

    del_degree_meta(builder, arith, lam_regs, meta)


# =============================================================================
# FULL-SCALE [4095, 4025, 71] STAGE 5 GATE-LEVEL TEST (64 REAL DQI SHOTS, ALL k!)
# =============================================================================

def _has_zero_pivot_var(R0_t, R1_t, gf):
    a, b = list(R0_t), list(R1_t)
    # Initial mod if deg(b) == deg(a)
    if len(b) == len(a):
        c = int(gf.mul(b[-1], int(gf.invert(a[-1]))))
        for i in range(len(a)):
            b[i] ^= int(gf.mul(c, a[i]))
        while b and b[-1] == 0:
            b.pop()
    while len(b) > 0:
        if len(a) - len(b) > 1:
            return True
        ilc = int(gf.invert(b[-1]))
        db = len(b) - 1
        for i in range(len(a) - 1, db - 1, -1):
            if a[i]:
                c = int(gf.mul(a[i], ilc))
                for j in range(db + 1):
                    a[i - db + j] ^= int(gf.mul(c, b[j]))
        while a and a[-1] == 0:
            a.pop()
        if len(a) == 0:
            return len(b) != 1
        a, b = b, a
    return False


def main():
    arith12 = MoonshotGF2(12)
    rng = np.random.default_rng(2026)

    print("=== FULL-SCALE [4095, 4025, 71] STAGE 5 (THEOREM 1C + 1D SINGLE-PASS SE-EEA) GATE-LEVEL TEST ===")
    t0 = time.perf_counter()
    b = km.CircuitBuilder()
    pool = WordPool(b, 12)
    Lam_regs = [b.create_quantum_register(12, name=f"L{i}") for i in range(35)]
    Om_regs = [b.create_quantum_register(12, name=f"O{i}") for i in range(35)]
    E_out = [b.create_quantum_register(12, name=f"E{i}") for i in range(35)]
    pool.mark_io(Lam_regs + Om_regs + E_out)

    st5 = stage5_om_to_E_forward(b, arith12, pool, Lam_regs, Om_regs)
    for i in range(35):
        b.cx(st5["E_out"][i], E_out[i])
    stage5_om_to_E_reverse(b, arith12, pool, Lam_regs, Om_regs, st5)
    c = b.finish_circuit()
    st = c.operation_statistics()
    io_q = 105 * 12
    print(
        f"  Built in {time.perf_counter()-t0:.2f}s | Q={c.num_qubits} (IO={io_q} + {c.num_qubits-io_q} anc), "
        f"Tof={st.num_toffoli_like:,}"
    )

    # Also measure standalone Stage 5 peak Q without E_out (only 70 base words = 840 q!)
    bp = km.CircuitBuilder()
    poolp = WordPool(bp, 12)
    Lp = [bp.create_quantum_register(12, name=f"L{i}") for i in range(35)]
    Op = [bp.create_quantum_register(12, name=f"O{i}") for i in range(35)]
    poolp.mark_io(Lp + Op)
    st5p = stage5_om_to_E_forward(bp, arith12, poolp, Lp, Op)
    stage5_om_to_E_reverse(bp, arith12, poolp, Lp, Op, st5p)
    cp = bp.finish_circuit()
    print(
        f"  STANDALONE STAGE 5 (70 base words = 840 q): "
        f"PEAK Q={cp.num_qubits} ({cp.num_qubits/12:.1f} words!), Tof={cp.operation_statistics().num_toffoli_like:,}"
    )

    # Verify on 64 REAL full-scale [4095, 4025, 71] DQI shots (mix of even & odd k in [20..35]!)
    spec = ProblemSpecDQI.benchmark_instance(num_shots=128)
    synds_raw, _, _ = sample_shots(spec, TAB, rng, 128)
    lam_list, om_list, e_want, ks = [], [], [], []
    for s in range(128):
        S = [int(x) for x in synds_raw[s]]
        Lam_r, _, _, _, _, _ = monic_bm(S)
        Lam_r = trim(Lam_r)
        k = len(Lam_r) - 1
        if k < 20:
            continue
        A_r = trim([Lam_r[2 * r] for r in range((len(Lam_r) + 1) // 2)])
        B_r = trim([Lam_r[2 * r + 1] for r in range(len(Lam_r) // 2)])
        R0_t, R1_t = (B_r, A_r) if (k & 1) else (A_r, B_r)
        if _has_zero_pivot_var(R0_t, R1_t, arith12.field):
            continue
        Om_r = trim(pmul_trunc(Lam_r, S, 35))
        U_r, _ = poly_inv_mod(B_r, A_r)
        V_r, _ = pdivmod(padd([1], pmul(U_r, B_r)), A_r)
        I_r = [0] * 35
        for r, coeff in enumerate(U_r):
            if 2 * r < 35:
                I_r[2 * r] = coeff
        for r, coeff in enumerate(V_r):
            if 2 * r + 1 < 35:
                I_r[2 * r + 1] = coeff
        _, E_r = pdivmod(pmul(Om_r, trim(I_r)), Lam_r)
        lam_list.append([Lam_r[i] if i < len(Lam_r) else 0 for i in range(1, 36)])
        om_list.append([Om_r[i] if i < len(Om_r) else 0 for i in range(35)])
        e_want.append([E_r[i] if i < len(E_r) else 0 for i in range(35)])
        ks.append(k)
        if len(lam_list) == 64:
            break
    assert len(lam_list) == 64
    print(f"  Testing 64 real [4095, 4025, 71] DQI shots: k in [{min(ks)}..{max(ks)}], even={sum(1 for k in ks if k%2==0)}, odd={sum(1 for k in ks if k%2==1)}")

    lam_arr = np.array(lam_list, dtype=np.int64)
    om_arr = np.array(om_list, dtype=np.int64)
    sim = km.Simulator(batch_size=64, seed=5)
    sim.use_same_registers_as(c)
    for i in range(35):
        sim.write_across_shots(Lam_regs[i], ((lam_arr[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
        sim.write_across_shots(Om_regs[i], ((om_arr[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim.do(c)
    assert not sim.read_phase_flipped_across_shots().any(), "Stage 5 phase flip!"
    anc = km.array([km.q(k) for k in range(io_q, c.num_qubits)])
    assert not sim.read_across_shots(anc).any(), "Stage 5 ancilla not |0>!"
    for s in range(64):
        for i in range(35):
            gl = sum(int(sim.read_across_shots(Lam_regs[i])[bit, s]) << bit for bit in range(12))
            go = sum(int(sim.read_across_shots(Om_regs[i])[bit, s]) << bit for bit in range(12))
            ge = sum(int(sim.read_across_shots(E_out[i])[bit, s]) << bit for bit in range(12))
            assert gl == int(lam_arr[s, i]), f"shot {s} (k={ks[s]}) Lam[{i+1}] not restored!"
            assert go == int(om_arr[s, i]), f"shot {s} (k={ks[s]}) Om[{i}] not restored!"
            assert ge == e_want[s][i], f"shot {s} (k={ks[s]}) E[{i}] mismatch: got {ge} != want {e_want[s][i]}"
    print("  64 / 64 REAL FULL-SCALE [4095, 4025, 71] SHOTS (EVEN & ODD k) EXACT PASS (0 junk, 0 phase err)!")


if __name__ == "__main__":
    main()
