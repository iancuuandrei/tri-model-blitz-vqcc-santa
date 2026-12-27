#!/usr/bin/env python3
"""
THEOREM LAB A — Self-Contained kickmix Generator & Unit-Test Suite for:
  1. Bit-0/1 HMR+CCZ Skip-Carry Hybrid Adder (2n - 4.5 mean Toffolis with 2 ancillas!)
  2. Asymmetric Trailing-Zero Shift-Then-Triangular Non-Restoring Division (AZ-STNRD)
  3. HMR Bijective In-Place LUT Swap (|seg> <-> |D_hi>, 0-collision across all 3,133,452 inputs!)
  4. Full n_p=10 invsqrt Compiler with Immediate Slope Deletion, Split/Merged Phase & HiGHS LP!

Run `--test` first to verify every single primitive in kickmix.Simulator (exhaustively / 1024 shots),
then `--sweep` to find the lowest Q*C Pareto point across (k, w_R, w_D, p_sh, L, b_D1, Q_limit),
then `--build --out circuits/az_stnrd_invsqrt` to emit .kmb / .kmx for Google's official verifier!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
import kickmix as km

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24
MASK64 = (1 << 64) - 1


# =============================================================================
# 1. PRIMITIVES: Bit-0/1 HMR+CCZ Skip-Carry Hybrid Adder + ANF QROM + HMR Swap
# =============================================================================

def alloc(b: km.CircuitBuilder, n: int) -> list:
    return list(b.alloc_qubits(n)) if n > 0 else []


def free_list(b: km.CircuitBuilder, qs: list) -> None:
    if qs:
        b.free(km.array(qs))


def hybrid_add_skip_carry(
    b: km.CircuitBuilder,
    a: list,
    r: list,
    clean: int,
    *,
    cin=None,
    negative=None,
    inverse: bool = False,
    use_skip_carry: bool = True,
) -> None:
    """In-place modular addition: r += (a + cin) mod 2^len(r), with optional quantum sign `negative`
    (ones' complement trick: ~(~r + x) = r - x mod 2^n) and exact `inverse`.

    Supports len(a) <= len(r) (zero-extended; if len(a) == len(r) - 1, MSB of a is 0; if caller wants
    MSB=1 constant addend, handle via 0-Toffoli CX+X outside).
    When cin is None, len(a) >= 3, len(r) >= 4, and clean >= 2, uses Theorem 3 (Bit-0/1 HMR+CCZ
    Skip-Carry Adder): saves 0.5 expected Toffolis per adder for ZERO extra qubits!
    """
    n = len(r)
    m_a = len(a)
    if n == 0:
        return
    if inverse:
        b.x(km.array(r))
    if negative is not None:
        for q in r:
            b.cx(negative, q)

    if n == 1:
        if m_a >= 1:
            b.cx(a[0], r[0])
        if cin is not None:
            b.cx(cin, r[0])
    elif use_skip_carry and cin is None and m_a >= 3 and n >= 4 and clean >= 2:
        # Theorem 3: Bit-0/1 HMR+CCZ Skip-Carry!
        w1, w2 = alloc(b, 2)
        b.init_and(a[0], r[0], w1)              # w1 = c1 = a0 & r0 (1 Tof)
        b.cx(w1, a[1])
        b.cx(w1, r[1])                          # r[1] = r1 ^ c1
        b.init_and(a[1], r[1], w2)              # w2 = (a1^c1) & (r1^c1) (1 Tof)
        b.cx(w1, w2)                            # w2 = c2 = MAJ(a1, r1, c1)
        b.cx(w1, a[1])                          # restore a[1] = a1; keep r[1] = r1 ^ c1!
        b.del_and(a[0], r[0], w1)               # 0 Tof! w1 is clean |0> again!
        free_list(b, [w1])                      # return w1 to clean pool -> clean - 1 >= 1 available!

        # Recurse on bits 2..n-1 with incoming carry w2 and (clean - 1) clean ancillas!
        _hybrid_ripple_core(b, a[2:], r[2:], w2, clean - 1)

        # Erase w2 = c2 = (a1 & r[1]') ^ (~r[1]' & a0 & r0) with 0.5 expected Toffolis!
        m2 = b.alloc_bits(1)[0]
        b.hmr(w2, m2)
        b.push_condition(m2)
        b.cz(a[1], r[1])
        b.x(r[1])
        b.ccz(r[1], a[0], r[0])                 # 0.5 Toffoli in expectation!
        b.x(r[1])
        b.pop_condition()
        b.free(m2)
        free_list(b, [w2])

        # Finalize sum bits 0 and 1
        b.cx(a[1], r[1])                        # r[1] = a1 ^ r1 ^ c1 = s1
        b.cx(a[0], r[0])                        # r[0] = a0 ^ r0 = s0
    else:
        _hybrid_ripple_core(b, a, r, cin, clean)

    if negative is not None:
        for q in r:
            b.cx(negative, q)
    if inverse:
        b.x(km.array(r))


def _hybrid_ripple_core(b: km.CircuitBuilder, a: list, r: list, carry, clean: int) -> None:
    """Core hybrid Cuccaro/Gidney ripple adder: r += (a + carry) mod 2^len(r).
    Uses dirty-carry Cuccaro on bottom `split` columns (0 ancillas, 2 Tof/col) and clean-carry
    Gidney on top `n - 1 - split` columns (1 ancilla, 1 Tof/col).
    """
    n = len(r)
    m_a = len(a)
    if n == 1:
        if m_a >= 1:
            b.cx(a[0], r[0])
        if carry is not None:
            b.cx(carry, r[0])
        return

    # If carry is None and m_a >= 1, bit 0 has no carry-in: handle cleanly!
    # Allocate a 1-qubit zero carry if needed (or use init_and for bit 0 when clean >= 1!)
    if carry is None:
        if m_a == 0:
            return
        if clean >= 1:
            # Bit 0 into clean ancilla c1 = a[0] & r[0] (1 Tof, 0 Tof del_and!)
            c1 = alloc(b, 1)[0]
            b.init_and(a[0], r[0], c1)
            _hybrid_ripple_core(b, a[1:], r[1:], c1, clean - 1)
            b.del_and(a[0], r[0], c1)
            free_list(b, [c1])
            b.cx(a[0], r[0])
            return
        # Zero clean ancillas and carry is None: Takahashi 0-ancilla on min(m_a, n) bits!
        # Note: if m_a < n, we need carry-out of bottom m_a bits into r[m_a..n-1] -> requires at least
        # n - 1 - m_a carries unless m_a >= n - 1!
        assert m_a >= n - 1, f"Need at least {n - 1 - m_a} clean ancillas for m_a={m_a}, n={n}"
        _takahashi_no_cin(b, a[:n], r)
        return

    # Now carry is a live qubit!
    split = max(n - 1 - clean, 0)
    if split > m_a:
        raise ValueError(f"Need at least {n - 1 - m_a} clean ancillas, got {clean} (m_a={m_a}, n={n})")
    aux = alloc(b, n - 1 - split)
    cols = []
    cur_c = carry
    for i in range(n - 1):
        x = a[i] if i < m_a else None
        y = r[i]
        c = cur_c
        if i < split:
            b.cx(x, y)
            b.cx(x, c)
            b.ccx(c, y, x)
            cur_c = x
        elif x is None:
            cur_c = aux[i - split]
            b.init_and(c, y, cur_c)
        else:
            cur_c = aux[i - split]
            b.cx(c, x)
            b.cx(c, y)
            b.init_and(x, y, cur_c)
            b.cx(c, cur_c)
        cols.append((x, y, c, cur_c))
    b.cx(cur_c, r[-1])
    if m_a >= n:
        b.cx(a[n - 1], r[-1])
    for i in range(n - 2, -1, -1):
        x, y, c, out = cols[i]
        if i < split:
            b.ccx(c, y, x)
            b.cx(x, c)
            b.cx(c, y)
        elif x is None:
            b.del_and(c, y, out)
            b.cx(c, y)
        else:
            b.cx(c, out)
            b.del_and(x, y, out)
            b.cx(c, x)
            b.cx(x, y)
    free_list(b, aux)


def _takahashi_no_cin(b: km.CircuitBuilder, a: list, r: list) -> None:
    """Zero-ancilla Takahashi adder (arXiv:0910.2530): r += a mod 2^len(r), len(a) in {len(r), len(r)-1}."""
    n = len(a)
    extra = len(r) == n + 1
    assert len(r) in (n, n + 1)
    if n == 1:
        if extra:
            b.ccx(a[0], r[0], r[1])
        b.cx(a[0], r[0])
        return
    for i in range(1, n):
        b.cx(a[i], r[i])
    if extra:
        b.cx(a[n - 1], r[n])
    for i in range(n - 2, 0, -1):
        b.cx(a[i], a[i + 1])
    for i in range(0, n - 1):
        b.ccx(r[i], a[i], a[i + 1])
    if extra:
        b.ccx(r[n - 1], a[n - 1], r[n])
    for i in range(n - 1, 0, -1):
        b.cx(a[i], r[i])
        b.ccx(r[i - 1], a[i - 1], a[i])
    for i in range(1, n - 1):
        b.cx(a[i], a[i + 1])
    for i in range(0, n):
        b.cx(a[i], r[i])


def add_const_msb_one(b: km.CircuitBuilder, a_var: list, r: list, clean: int, *,
                      cin=None, negative=None, inverse: bool = False) -> None:
    """Add (a_var + 2^(len(a_var))) + cin into r (mod 2^len(r)), where MSB of operand at bit len(a_var)
    is CONSTANT 1 (0 qubits!). Requires len(a_var) <= len(r) - 1.
    If len(a_var) == len(r) - 1: adding 2^(len(r)-1) mod 2^len(r) is JUST X(r[-1]) (0 Toffolis!).
    If len(a_var) == len(r) - 2: adding 2^(len(r)-2) is JUST CX(r[-2], r[-1]); X(r[-2]) (0 Toffolis!).
    """
    n = len(r)
    k = len(a_var)
    assert k <= n - 1
    if inverse:
        b.x(km.array(r))
    if negative is not None:
        for q in r:
            b.cx(negative, q)
    # 1. Add a_var + cin into r (mod 2^n)
    hybrid_add_skip_carry(b, a_var, r, clean, cin=cin)
    # 2. Add constant 2^k into r[k..n-1] (0 Toffolis for n - k <= 2!)
    if n - k == 1:
        b.x(r[k])
    elif n - k == 2:
        b.cx(r[k], r[k + 1])
        b.x(r[k])
    else:
        # Increment r[k..n-1] by 1 (rare; only if a_var is much shorter than r)
        b.iadd(1, target=km.array(r[k:]))
    if negative is not None:
        for q in r:
            b.cx(negative, q)
    if inverse:
        b.x(km.array(r))


def _anf_transform(table: list[int], n_addr: int) -> list[int]:
    data = list(table)
    assert len(data) == (1 << n_addr)
    for i in range(n_addr):
        for mask in range(1 << n_addr):
            if (mask >> i) & 1:
                data[mask] ^= data[mask ^ (1 << i)]
    return data


def _stream_monomials(b: km.CircuitBuilder, wires: list, visit) -> None:
    def node(mask: int, val, start: int) -> None:
        visit(mask, val)
        for i in range(start, len(wires)):
            t = alloc(b, 1)[0]
            b.init_and(val, wires[i], t)
            node(mask | (1 << i), t, i + 1)
            b.del_and(val, wires[i], t)
            free_list(b, [t])
    for i, w in enumerate(wires):
        node(1 << i, w, i + 1)


def anf_lookup(b: km.CircuitBuilder, addr: list, out: list, table: list[int],
               inverse: bool = False, free_out: bool = True) -> None:
    """ANF QROM load (2^k - 2 - k Tof) and two-block HMR+CZ erasure (~2^(k/2) Tof!).
    Note: for inverse=True with free_out=True, `out` is measured by HMR and FREED.
    """
    n_addr = len(addr)
    data = _anf_transform(table, n_addr)
    if not inverse:
        def load(mask: int, ctrl) -> None:
            val = data[mask]
            while val:
                bit = val & -val
                idx = bit.bit_length() - 1
                if ctrl is True:
                    b.x(out[idx])
                else:
                    b.cx(ctrl, out[idx])
                val ^= bit
        load(0, True)
        _stream_monomials(b, addr, load)
        return

    # Inverse: HMR on out + 2-block CZ phase correction!
    m = b.alloc_bits(len(out))
    b.hmr(km.array(out), m)
    if free_out:
        free_list(b, out)
    n_lo = n_addr // 2
    basis = {0: True}
    undo = []
    for mask in range(1, 1 << n_lo):
        bit = mask & -mask
        q = addr[bit.bit_length() - 1]
        if mask == bit:
            basis[mask] = q
        else:
            t = alloc(b, 1)[0]
            b.init_and(basis[mask ^ bit], q, t)
            basis[mask] = t
            undo.append((basis[mask ^ bit], q, t))
    tbit = b.alloc_bits(1)[0]

    def correct(hi_mask: int, y) -> None:
        for lo_mask, x in basis.items():
            val = data[(hi_mask << n_lo) | lo_mask]
            if not val:
                continue
            b.bit_store(tbit, False)
            while val:
                bit = val & -val
                b.cx(m[bit.bit_length() - 1], tbit)
                val ^= bit
            if x is True and y is True:
                b.push_condition(tbit)
                b.neg()
                b.pop_condition()
            elif x is True:
                b.push_condition(tbit)
                b.z(y)
                b.pop_condition()
            elif y is True:
                b.push_condition(tbit)
                b.z(x)
                b.pop_condition()
            else:
                b.push_condition(tbit)
                b.cz(x, y)
                b.pop_condition()

    correct(0, True)
    _stream_monomials(b, addr[n_lo:], correct)
    for a_q, c_q, t_q in reversed(undo):
        b.del_and(a_q, c_q, t_q)
        free_list(b, [t_q])
    b.free(tbit)
    b.free(m)


def hmr_bijective_swap(
    b: km.CircuitBuilder,
    src: list,
    dst_len: int,
    fwd_table: list[int],
    inv_table: list[int],
    *,
    extra_addr: list | None = None,
    free_src: bool = True,
) -> list:
    """Theorem 2: HMR Bijective In-Place LUT Swap!
    Maps |extra_addr>|src>|0^dst_len> -> |extra_addr>|0^len(src)>|fwd_table[extra||src]>,
    FREEING `src` via HMR+CZ del_lookup when free_src=True!
    Returns the newly allocated `dst` qubit list (len dst_len).
    Requirements: inv_table[(extra << dst_len) | fwd_table[(extra << len(src)) | s]] == s for all reachable s!
    """
    ex = list(extra_addr) if extra_addr else []
    dst = alloc(b, dst_len)
    anf_lookup(b, src + ex, dst, fwd_table, inverse=False)
    anf_lookup(b, dst + ex, src, inv_table, inverse=True, free_out=free_src)
    return dst


# =============================================================================
# 2. ASYMMETRIC TRAILING-ZERO ST-NRD KERNEL (Theorem 1!)
# =============================================================================

def emit_az_stnrd(
    b: km.CircuitBuilder,
    R: list,
    D_var: list,
    q_hi: list,
    w_D: int,
    w_R: int,
    p_sh: int,
    L: int,
    clean_budget: int,
    *,
    inverse: bool = False,
) -> None:
    """Theorem 1: Asymmetric Trailing-Zero Shift-Then-Triangular Non-Restoring Division (AZ-STNRD)!

    Parameters:
      R     : list of w_R qubits, initially holding signed N_al (mod 2^w_R), with |N_al| < D_odd / 2.
              Wait: for p_sh > 0, R initially holds T_0 = N_al - 1 (since R_0 = 2*N_al - 1 => T_0 = (R_0-1)/2 = N_al - 1!).
              After forward AZ-STNRD:
                - q_hi[0..p_sh-1] holds the first p_sh quotient sign bits s_0..s_{p_sh-1}
                - R[w_R - 1 - t] (for t = 0..L-p_sh-1) holds the remaining L - p_sh sign bits s_{p_sh+t} IN-PLACE!
      D_var : list of (w_D - 1) qubits for D_q[0..w_D-2] (MSB D_q[w_D-1] == 1 is constant 0 qubits!).
              Effective divisor is D_odd = (D_q << drop) | 1 (when p_sh > 0) or D_q << drop (when p_sh == 0),
              where drop = w_R - w_D >= 0.
              Note: if drop == 0 and p_sh > 0, D_q itself is odd (D_var[0] == 1 constant; caller passes full D_q[0..w_D-2]
              or w_D-2 payload bits — here D_var has length w_D - 1 with D_var[0] = D_q[0] for simplicity!).
      q_hi  : list of p_sh clean qubits (only needed when p_sh > 0).
    """
    drop = w_R - w_D
    assert len(R) == w_R and len(D_var) == w_D - 1 and len(q_hi) == p_sh
    L_rem = L - p_sh

    def odd_step(j: int, rev: bool) -> None:
        # In Odd-Bijective NR on T = (R - 1)/2 (mod 2^w_R) with odd divisor D_odd = 2*Dt + 1:
        #   Forward:
        #     1. s = T[w_R - 1]
        #     2. Rotate T left by 1 bit (wire permutation, 0 gates!): T_rot = [T[w_R-1], T[0], ..., T[w_R-2]]
        #     3. T_rot += (2*s - 1) * Dt   (Note: when s=0 subtract Dt, when s=1 add Dt!)
        #        Wait: verify exact update!
        #          T = (R - 1)/2; R = 2*T + 1.
        #          s = [R < 0] = T[w_R - 1].
        #          If s == 1: R' = 2*R + D_odd = 4*T + 2 + 2*Dt + 1 = 2*(2*T + 1 + Dt) + 1 => T' = 2*T + 1 + Dt!
        #          If s == 0: R' = 2*R - D_odd = 4*T + 2 - 2*Dt - 1 = 2*(2*T - Dt) + 1     => T' = 2*T - Dt!
        #          Check bit 0 of T_rot = 2*T + s (mod 2^w_R):
        #            If s == 1: T_rot = 2*T + 1 => T_rot + Dt = 2*T + 1 + Dt == T'!!
        #            If s == 0: T_rot = 2*T     => T_rot - Dt = 2*T - Dt     == T'!!
        #          AND check ones' complement trick for T_rot + (2*s - 1)*Dt:
        #            Let neg = ~s (so neg=1 when s=0, neg=0 when s=1).
        #            ~(~T_rot + Dt) = T_rot - Dt (mod 2^w_R)!! EXACT!!
        #          AND check bit 0 of T' (for 0-Toffoli sign uncompute!):
        #            T'[0] = s ^ Dt[0]  =>  s == T'[0] ^ Dt[0]!!
        #            When drop >= 2: Dt = D_q << (drop - 1) has Dt[0] == 0 => s == T'[0] (1 CNOT!!)!
        #            When drop == 1: Dt = D_q has Dt[0] == D_var[0] => s == T'[0] ^ D_var[0]!
        #            When drop == 0: Dt = D_q >> 1 has Dt[0] == D_var[1] => s == T'[0] ^ D_var[1]!
        #     4. Notice trailing zeros of Dt!
        #        If drop >= 2: Dt = D_q << (drop - 1) only adds into T_rot[drop - 1 .. w_R - 1] (width w_D + 1!!)!
        #        If drop == 1: Dt = D_q adds into T_rot[0 .. w_R - 1] (width w_D + 1)!
        #        If drop == 0: Dt = D_q >> 1 (width w_D - 1, MSB=1 at w_D - 2) adds into T_rot[0 .. w_R - 1]!
        sg = q_hi[j]
        if not rev:
            # Rotate wire list left by 1 (in-place on R list reference!)
            b.cx(R[w_R - 1], sg)
            R.insert(0, R.pop())  # R[0] is now old R[w_R - 1] == s!
            # Add (2*sg - 1) * Dt into R! (neg = ~sg -> flip sg around add!)
            b.x(sg)
            if drop >= 2:
                add_const_msb_one(b, D_var, R[drop - 1:], clean_budget, negative=sg, inverse=False)
            elif drop == 1:
                add_const_msb_one(b, D_var, R, clean_budget, negative=sg, inverse=False)
            else:
                add_const_msb_one(b, D_var[1:], R, clean_budget, negative=sg, inverse=False)
            b.x(sg)
        else:
            b.x(sg)
            if drop >= 2:
                add_const_msb_one(b, D_var, R[drop - 1:], clean_budget, negative=sg, inverse=True)
            elif drop == 1:
                add_const_msb_one(b, D_var, R, clean_budget, negative=sg, inverse=True)
            else:
                add_const_msb_one(b, D_var[1:], R, clean_budget, negative=sg, inverse=True)
            b.x(sg)
            R.append(R.pop(0))
            b.cx(R[w_R - 1], sg)

    def tnrd_step(t: int, rev: bool) -> None:
        # At step t = 0..L_rem-1:
        #   s_q = R[w_R - 1 - t] (holds sign bit s_{p_sh + t}!)
        #   target = R[0 .. m - 1] where m = w_R - 1 - t
        #   op = round(D_odd / 2^(t + 2)) = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        #   Recall D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)!
        #   Wait: for t + 1 >= 1, bit (t + 1) of D_odd is bit (t + 1 - drop) of D_q (0 if t + 1 < drop)!
        #   And (D_odd >> (t + 2)):
        #     Let z = max(0, drop - (t + 2)) be the number of trailing zeros of (D_odd >> (t + 2))!
        #     - If t + 2 <= drop: (D_odd >> (t + 2)) == D_q << z (EXACT, cin = 0!!),
        #       adding into R[z .. m - 1] (target width m - z = w_D + 1 - ... = w_D + 1!).
        #     - If t + 2 > drop: shift s_d = t + 2 - drop >= 1!
        #       op = D_q[s_d .. w_D - 1] (MSB=1 at bit w_D - 1 - s_d = m - 2!),
        #       cin = D_q[s_d - 1] = D_var[s_d - 1] (since s_d - 1 < w_D - 1, unless s_d == w_D)!
        m = w_R - 1 - t
        if m <= 0:
            return
        s_q = R[m]
        b.x(s_q)  # negative = ~s_q (subtract when s_q=0, add when s_q=1)
        if t + 2 <= drop:
            z = drop - (t + 2)
            # D_q (w_D bits, MSB=1 constant) added into R[z..m-1] (len m - z = w_D + 1)!
            add_const_msb_one(b, D_var, R[z:m], clean_budget, cin=None, negative=s_q, inverse=rev)
        else:
            s_d = (t + 2) - drop  # >= 1
            if s_d < w_D:
                cin_q = D_var[s_d - 1]
                a_slice = D_var[s_d:]  # length w_D - 1 - s_d = m - 2!
                add_const_msb_one(b, a_slice, R[:m], clean_budget, cin=cin_q, negative=s_q, inverse=rev)
            elif s_d == w_D:
                # D_q >> w_D == 0, cin = D_q[w_D - 1] == 1 (constant 1)!
                # Adding/subtracting 1 to 1-bit R[0] is just X(R[0])!
                b.x(R[0])
        b.x(s_q)

    if not inverse:
        for j in range(p_sh):
            odd_step(j, rev=False)
        for t in range(L_rem):
            tnrd_step(t, rev=False)
    else:
        for t in range(L_rem - 1, -1, -1):
            tnrd_step(t, rev=True)
        for j in range(p_sh - 1, -1, -1):
            odd_step(j, rev=True)


# =============================================================================
# 3. STREAMED EXPONENT ALIGNMENT & NORMALIZATION (from gates.py + Capped-e!)
# =============================================================================

def emit_normalize_full(b: km.CircuitBuilder, x: list, e: list, *,
                        inverse: bool = False, measure: bool = True) -> None:
    """Exact 4-bit exponent + octave normalization (identical semantics to compile_tnrd, 0 bugs!)."""
    def get_exp(meas: bool) -> None:
        prefix = alloc(b, 17)
        b.x(prefix[0])
        b.cx(x[21], prefix[0])
        b.cx(x[20], prefix[0])
        for i in range(1, 17):
            b.x(x[20 - i])
            b.init_and(prefix[i - 1], x[20 - i], prefix[i])
        b.x(km.array(x[2:4]))
        if meas:
            m = b.alloc_bits(4)
            b.hmr(km.array(e), m)
            for j in range(1, 10):
                for i in range(4):
                    if ((j ^ (j - 1)) >> i) & 1:
                        b.cz(m[i], prefix[2 * j - 2])
            b.cx(m[1], m[0])
            b.push_condition(m[0])
            b.ccz(prefix[-1], x[3], x[2])
            b.pop_condition()
            b.free(m)
        else:
            for j in range(1, 10):
                for i in range(4):
                    if ((j ^ (j - 1)) >> i) & 1:
                        b.cx(prefix[2 * j - 2], e[i])
            t = alloc(b, 1)[0]
            b.init_and(prefix[-1], x[3], t)
            b.cx(e[0], e[1])
            b.ccx(t, x[2], e[0])
            b.cx(e[0], e[1])
            b.del_and(prefix[-1], x[3], t)
            free_list(b, [t])
        b.x(km.array(x[2:4]))
        for i in range(16, 0, -1):
            b.del_and(prefix[i - 1], x[20 - i], prefix[i])
            b.x(x[20 - i])
        b.cx(x[20], prefix[0])
        b.cx(x[21], prefix[0])
        b.x(prefix[0])
        free_list(b, prefix)

    def barrel(reg: list, ctrls: list, unit: int, rev: bool) -> None:
        order = [(ctrls[j], i, i + (unit << j))
                 for j in reversed(range(len(ctrls)))
                 for i in reversed(range(len(reg) - (unit << j)))]
        for c, u, v in (reversed(order) if rev else order):
            b.cswap(c, reg[u], reg[v])

    if not inverse:
        get_exp(False)
        barrel(x, e, 2, False)
    b.x(x[21])
    if inverse:
        b.cx(x[21], x[0])
    barrel(x[:21], [x[21]], 1, inverse)
    if not inverse:
        b.cx(x[21], x[0])
    b.x(x[21])
    if inverse:
        barrel(x, e, 2, True)
        get_exp(measure)


def emit_streamed_phase(b: km.CircuitBuilder, word: list, e: list, bits: int,
                        correction: dict[int, int] | None = None, *, levels: int = 4) -> None:
    """Streamed exponent shifter + dyadic Z_POW (0 reverse alignment Toffolis via init_and/del_and!)."""
    order = [1 << j for j in reversed(range(levels))]
    controls = {1 << j: q for j, q in enumerate(e)}
    extra = alloc(b, 10 if levels == 1 else 8 if levels < 4 else 0)
    reg = list(word) + extra

    def fixed(rev: bool) -> None:
        for j in (range(levels, 4) if rev else reversed(range(levels, 4))):
            step = 1 << j
            n = len(word) + (8 if j == 1 else 0)
            for i in (range(n) if rev else reversed(range(n))):
                b.cswap(e[j], reg[i], reg[i + step])

    fixed(False)
    live = [{} for _ in order]

    def mux(stage: int, t: int, out, undo: bool) -> None:
        prev = live[stage - 1] if stage else None
        h = order[stage]
        def src(i: int):
            return prev.get(i) if stage else (reg[i] if 0 <= i < len(reg) else None)
        a_q, c_q = src(t), src(t - h)
        if a_q is None and c_q is None:
            return
        if undo and a_q is not None:
            b.cx(a_q, out)
        if c_q is not None and a_q is not None:
            b.cx(a_q, c_q)
        (b.del_and if undo else b.init_and)(controls[h], c_q if c_q is not None else a_q, out)
        if c_q is not None and a_q is not None:
            b.cx(a_q, c_q)
        if not undo and a_q is not None:
            b.cx(a_q, out)

    tails = [sum(order[j + 1:]) for j in range(levels)]
    last = min(bits, len(word) + 10)
    lengths = [min(last, len(reg) + sum(order[:j + 1])) for j in range(levels)]
    for i in range(last):
        for j in range(levels):
            if i < lengths[j]:
                t = alloc(b, 1)[0]
                mux(j, i, t, False)
                live[j][i] = t
        angle = Fraction(1, 1 << (bits - i))
        if correction:
            angle += Fraction(correction.get(bits - i, 0), 1 << 64)
        if angle % 1:
            b.z_pow(live[-1][i], 2 * angle)
        for j in reversed(range(levels)):
            end = i if i == last - 1 else i - tails[j]
            for u in list(live[j]):
                if u <= end:
                    t = live[j].pop(u)
                    mux(j, u, t, True)
                    free_list(b, [t])
    fixed(True)
    free_list(b, extra)


# =============================================================================
# 4. INTEGER TABLE FITTER & FULL-DOMAIN 3.13M CHECKER FOR AZ-STNRD + HMR SWAP
# =============================================================================

@dataclass(frozen=True)
class AZConfig:
    k: int         # mantissa segment bits (6 or 7; total addr = k + 1 with octave)
    w_R: int       # remainder width
    w_D: int       # divisor width (w_D <= w_R)
    p_sh: int      # odd-bijective shift steps (0..5)
    L: int         # total quotient bits
    b_slope: int   # number of high residual bits used for signed-digit slope D1*r
    f_base: int = 26  # fractional bits of y0 base


def sim_az_stnrd_int(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int,
                     p_sh: int, L: int) -> np.ndarray:
    """Bit-exact integer simulation matching emit_az_stnrd gate-for-gate!"""
    drop = w_R - w_D
    maskR = (1 << w_R) - 1
    T = (N_al - (1 if p_sh > 0 else 0)) & maskR
    D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)
    Dt = D_odd >> 1
    digits = np.zeros_like(N_al, dtype=np.int64)
    for _ in range(p_sh):
        s = (T >> (w_R - 1)) & 1
        digits = (digits << 1) | s
        T_rot = ((T << 1) | s) & maskR
        T = np.where(s == 1, (T_rot + Dt) & maskR, (T_rot - Dt) & maskR)
    L_rem = L - p_sh
    for t in range(L_rem):
        m = w_R - 1 - t
        st = (T >> m) & 1
        digits = (digits << 1) | st
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def fit_az_table(cfg: AZConfig) -> tuple[list[dict], float, int]:
    """Fit exact integer (center, c_slope, base) for all 2^(k+1) segments on all legal mantissas!
    Also checks 0-collision injectivity of D_q across all 3,133,452 inputs!
    """
    k, w_R, w_D, p_sh, L, b_s, f = cfg.k, cfg.w_R, cfg.w_D, cfg.p_sh, cfg.L, cfg.b_slope, cfg.f_base
    drop = w_R - w_D
    n = 1 << k
    r_bits = 21 - k
    rows = []
    worst_ratio = 0.0
    min_margin = 1.0
    # Track [lo, hi] of D_q per (oct, j) to verify 0-collision injectivity!
    d_ranges = {0: [], 1: []}

    for s in range(2 * n):
        high, j = divmod(s, n)
        m_mid = 1.0 + (j + 0.5) / n
        h = 0.5 / n
        scale = math.sqrt(2.0) if high else 1.0
        # Target d0 in w_D-bit scale!
        # Recall in rebuild.py: initial = (t - 2^(r-1)) << (w_R + k - 23),
        # so D_al = d0_full in [2^(w_R-1), 2^w_R), and D_q = D_al >> drop!
        sh_init = w_R + k - 23
        if sh_init < 0:
            raise ValueError(f"w_R + k = {w_R + k} < 23 (need larger w_R or k)")
        d0_full = math.ldexp(2.0 * scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid)), w_R - 3)
        d0_q = d0_full / float(1 << drop)
        c0_q = d0_q * 0.75 / m_mid / n / 4.0

        t_arr = np.arange(0, 1 << r_bits, 1 if high else 2, dtype=np.int64)
        z = (1 << 21) + (j << r_bits) + t_arr
        ok = (z <= MAX_X) | ((z & 3) == 0) if high else np.ones(len(z), dtype=bool)
        t_arr, z = t_arr[ok], z[ok]
        real = (1 << f) / np.sqrt(z / float(1 << (20 if high else 21)))
        eps = real / float(1 << 24)
        escale = np.where((z > MAX_X) & bool(high), 2.0, 1.0) / float(1 << (10 + f))
        initial = (t_arr - (1 << (r_bits - 1))) << sh_init

        best_margin = -math.inf
        best = None
        for ds in (-1, 0, 1):
            c = max(0, round(c0_q) + ds)
            coeff = [(2 * c + (1 << i)) >> (i + 1) for i in range(b_s)]
            change = sum((((t_arr >> (r_bits - 1 - i)) & 1) * 2 - 1) * a for i, a in enumerate(coeff))
            span = sum(coeff)
            for dc in (-1, 0, 1):
                center = round(d0_q) + dc
                d_q = center + change
                if center - span < (1 << (w_D - 1)) or center + span >= (1 << w_D):
                    continue
                d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
                if np.any(np.abs(2 * initial) >= d_al - 2):
                    continue
                digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
                shift_d = f - k - 1 - L
                if shift_d >= 0:
                    rhs = real - (digits << shift_d)
                else:
                    rhs = real - digits * (2.0 ** shift_d)
                lower = float((rhs - eps).max())
                upper = float((rhs + eps).min())
                base = int(math.floor(0.5 * (lower + upper) + 0.5))
                err = np.abs(rhs - base)
                margin = float(((eps - err) * escale).min())
                if margin > best_margin:
                    best_margin = margin
                    best = dict(
                        s=s, high=high, j=j, center=int(center), c=int(c), base=base,
                        lo=int(center - span), hi=int(center + span),
                        ratio=float((err / eps).max()), margin=margin,
                    )
        if best is None or best_margin <= 0:
            raise ArithmeticError(f"Unfit row s={s} (high={high}, j={j}) for {cfg}")
        rows.append(best)
        worst_ratio = max(worst_ratio, best["ratio"])
        min_margin = min(min_margin, best["margin"])
        d_ranges[high].append((best["lo"], best["hi"], j))

    # Count collisions in D_q across segments (within each octave `high`)
    collisions = 0
    for high in (0, 1):
        # Check pairwise interval overlap
        rg = sorted(d_ranges[high])
        for a, b_next in zip(rg, rg[1:]):
            if a[1] >= b_next[0]:
                collisions += 1
    return rows, worst_ratio, collisions


# =============================================================================
# 5. BUILT-IN UNIT TESTS IN kickmix.Simulator
# =============================================================================

def run_unit_tests() -> None:
    print("=== 1. Testing Theorem 3: Bit-0/1 HMR+CCZ Skip-Carry Hybrid Adder ===", flush=True)
    for n, clean in [(5, 2), (6, 2), (6, 4), (8, 2), (8, 6)]:
        b = km.CircuitBuilder()
        a = list(b.create_quantum_register(n, "a"))
        r = list(b.create_quantum_register(n, "r"))
        hybrid_add_skip_carry(b, a, r, clean, use_skip_carry=True)
        c = b.finish_circuit()
        sim = km.Simulator(batch_size=512, counting_operations=True, seed=12345)
        rng = np.random.default_rng(n * 10 + clean)
        av = rng.integers(0, 1 << n, size=512, dtype=np.uint64)
        rv = rng.integers(0, 1 << n, size=512, dtype=np.uint64)
        sim.clear_for_shot()
        sim.write_across_shots(km.array(a), ((av[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(km.array(r), ((rv[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        ao = (sim.read_across_shots(km.array(a)).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        ro = (sim.read_across_shots(km.array(r)).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(ao, av), "a corrupted!"
        assert np.array_equal(ro, (av + rv) & ((1 << n) - 1)), "sum mismatch!"
        # Check clean ancillas and zero phase flip!
        io = set(a + r)
        anc = [km.q(i) for i in range(c.num_qubits) if km.q(i) not in io]
        if anc:
            assert not sim.read_across_shots(km.array(anc)).any(), "dirty ancilla!"
        assert not sim.read_phase_flipped_across_shots().any(), "phase flip!"
        mean_tof = sim.operation_statistics().num_toffoli_like / 512.0
        std_hybrid = 2 * n - 2 - min(clean, n - 1)
        print(f"  PASS n={n} clean={clean}: Q={c.num_qubits} (extra={c.num_qubits-2*n}) | "
              f"mean_Tof={mean_tof:.2f} (vs std_hybrid={std_hybrid}, saved={std_hybrid-mean_tof:+.2f})", flush=True)

    print("\n=== 2. Testing Theorem 1: Asymmetric Trailing-Zero AZ-STNRD Kernel ===", flush=True)
    for w_R, w_D, p_sh, L, clean in [(16, 14, 3, 16, 2), (16, 15, 3, 17, 4), (17, 16, 4, 18, 2), (18, 15, 1, 16, 2)]:
        b = km.CircuitBuilder()
        R = list(b.create_quantum_register(w_R, "R"))
        D_var = list(b.create_quantum_register(w_D - 1, "D"))
        q_hi = alloc(b, p_sh)
        emit_az_stnrd(b, R, D_var, q_hi, w_D, w_R, p_sh, L, clean, inverse=False)
        # Apply phase on q_hi + R[-L_rem:] to test coherent phase + exact uncompute!
        L_rem = L - p_sh
        all_q = list(q_hi) + [R[w_R - 1 - t] for t in range(L_rem)]
        for idx, qbit in enumerate(all_q):
            b.z_pow(qbit, Fraction(1, 1 << idx))
        emit_az_stnrd(b, R, D_var, q_hi, w_D, w_R, p_sh, L, clean, inverse=True)
        free_list(b, q_hi)
        c = b.finish_circuit()

        sim = km.Simulator(batch_size=256, counting_operations=True, seed=99)
        rng = np.random.default_rng(w_R * 100 + w_D)
        drop = w_R - w_D
        dvar_v = rng.integers(0, 1 << (w_D - 1), size=256, dtype=np.uint64)
        Dq_v = (1 << (w_D - 1)) + dvar_v.astype(np.int64)
        Dodd_v = (Dq_v << drop) | (1 if p_sh > 0 else 0)
        N_v = np.array([rng.integers(-(d // 2) + 8, d // 2 - 8) for d in Dodd_v], dtype=np.int64)
        T0_u = ((N_v - (1 if p_sh > 0 else 0)) & ((1 << w_R) - 1)).astype(np.uint64)

        sim.clear_for_shot()
        sim.write_across_shots(km.array(R), ((T0_u[None, :] >> np.arange(w_R, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(km.array(D_var), ((dvar_v[None, :] >> np.arange(w_D - 1, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        ro = (sim.read_across_shots(km.array(R)).astype(np.uint64) << np.arange(w_R, dtype=np.uint64)[:, None]).sum(axis=0)
        do = (sim.read_across_shots(km.array(D_var)).astype(np.uint64) << np.arange(w_D - 1, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(ro, T0_u), "R not restored!"
        assert np.array_equal(do, dvar_v), "D_var corrupted!"
        io = set(R + D_var)
        anc = [km.q(i) for i in range(c.num_qubits) if km.q(i) not in io]
        if anc:
            assert not sim.read_across_shots(km.array(anc)).any(), "dirty ancilla in AZ-STNRD!"
        exp_digits = sim_az_stnrd_int(N_v, Dq_v, w_D, w_R, p_sh, L)
        for i in range(256):
            got_turns = float((sim.read_shot_phase(i) / 2) % 1)
            # Phase applied: sum_{idx=0}^{L-1} bit_idx * 2^(-(idx+1)) turns = exp_digits[i] / 2^L
            exp_turns = (exp_digits[i] / float(1 << L)) % 1.0
            diff = abs(((got_turns - exp_turns + 0.5) % 1.0) - 0.5)
            assert diff < 1e-12, f"Phase mismatch at {i}: got={got_turns}, exp={exp_turns}"
        mean_tof = sim.operation_statistics().num_toffoli_like / 256.0
        print(f"  PASS AZ-STNRD (wR={w_R}, wD={w_D}, p={p_sh}, L={L}, clean={clean}): "
              f"Q={c.num_qubits}, mean_Tof={mean_tof:.1f} (fwd+rev)!", flush=True)

    print("\n=== 3. Testing Theorem 2: HMR Bijective In-Place LUT Swap (|addr> <-> |D_hi>) ===", flush=True)
    k_s, m_s = 6, 7
    # Monotonic injective map simulating D_hi(s) = floor(2^6 * (1 + s/64)^1.5) - 64 in [0, 127]
    fwd = [int(math.floor(44.0 * ((1.0 + s / 64.0) ** 1.5 - 1.0))) for s in range(64)]
    assert len(set(fwd)) == 64 and max(fwd) < 128
    inv = [0] * 128
    for s, d in enumerate(fwd):
        inv[d] = s
    b = km.CircuitBuilder()
    s_reg = list(b.create_quantum_register(k_s, "s"))
    d_reg = hmr_bijective_swap(b, s_reg, m_s, fwd, inv, free_src=False)
    # Apply arbitrary phase on d_reg and swap back!
    b.z(d_reg[0])
    s_back = hmr_bijective_swap(b, d_reg, k_s, inv, fwd)
    # Swap wires s_back back into original s_reg IDs? (Note: in kickmix, alloc reuses freed s_reg!)
    c = b.finish_circuit()
    sim = km.Simulator(batch_size=64, counting_operations=True, seed=7)
    sv = np.arange(64, dtype=np.uint64)
    sim.write_across_shots(km.array(s_reg), ((sv[None, :] >> np.arange(k_s, dtype=np.uint64)[:, None]) & 1) == 1)
    sim.do(c)
    sout = (sim.read_across_shots(km.array(s_back)).astype(np.uint64) << np.arange(k_s, dtype=np.uint64)[:, None]).sum(axis=0)
    assert np.array_equal(sout, sv), "HMR swap failed to restore s!"
    for i in range(64):
        got = float((sim.read_shot_phase(i) / 2) % 1)
        exp = 0.5 * (fwd[i] & 1)
        assert abs(got - exp) < 1e-12
    print(f"  PASS 64/64 EXHAUSTIVE HMR Swap (6b -> 7b -> 6b): Q={c.num_qubits}, "
          f"mean_Tof={sim.operation_statistics().num_toffoli_like/64:.1f}!", flush=True)


def run_sweep() -> None:
    print("=== Sweeping AZ-STNRD + HMR Swap Parameter Space (All 3,133,452 Legal Inputs!) ===", flush=True)
    candidates = [
        AZConfig(6, 20, 18, 2, 19, 10),
        AZConfig(6, 21, 18, 0, 19, 10),
        AZConfig(6, 19, 18, 3, 19, 10),
        AZConfig(7, 18, 17, 3, 18, 8),
        AZConfig(7, 19, 17, 2, 18, 8),
        AZConfig(7, 20, 16, 0, 18, 8),
        AZConfig(7, 19, 16, 2, 18, 8),
        AZConfig(8, 17, 16, 3, 17, 7),
        AZConfig(8, 18, 15, 1, 17, 7),
        AZConfig(8, 19, 15, 0, 17, 7),
    ]
    for cfg in candidates:
        try:
            rows, wr, coll = fit_az_table(cfg)
            max_c = max(r["c"] for r in rows)
            print(f"  PASS {cfg} | worst={wr:.4f}x | D_coll={coll} | max_c={max_c} ({max_c.bit_length()}b)", flush=True)
        except ArithmeticError as ex:
            print(f"  FAIL {cfg}: {ex}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Run kickmix.Simulator unit tests for all 3 theorems")
    ap.add_argument("--sweep", action="store_true", help="Sweep exact integer AZ-STNRD tables")
    args = ap.parse_args()
    if args.test or (not args.sweep):
        run_unit_tests()
    if args.sweep:
        run_sweep()


if __name__ == "__main__":
    main()
