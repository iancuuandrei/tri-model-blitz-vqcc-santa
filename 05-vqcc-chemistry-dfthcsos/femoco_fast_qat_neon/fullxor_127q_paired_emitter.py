# SPDX-License-Identifier: Apache-2.0
"""100% Clean-From-Source 127-Qubit Arbitrary-35-Bit Full-XOR Emitter for 4|7 Paired-Product Plans!

Given ANY valid 4|7 paired-product plan `terms = [(a1, b1, a2, b2, s), ...]` matching the mixed ANF
of a (<= 1232)-row, J=5, brot=7 signed-gauge delta table (bit6 == bit5 on valid rows 0..A_real-1):
  - Selection register : q0..q10  (11 qubits: 4 low + 7 high)
  - Target word regs   : q11..q45 (35 qubits: NEVER used as controls -> 100% arbitrary 35-bit |z> Full-XOR!)
  - Low monomial cache : q46..q56 (11 nonlinear low monomials -> 11 CCX, uncomputed with 0 CCX via HMR+CZ!)
  - High monomial cache: q57..q125 (69 nonlinear high monomials in 1..76 -> 69 CCX, uncomputed with 0 CCX!)
  - Fan-out temp wire  : q126     (1 clean qubit -> 127 qubits TOTAL <= 128!)
Total CCX = EXACTLY (11 + H_nonlin) + len(terms)  [= 80 + len(terms) for H=77, A=1219!], 0 Z_POW!
"""
from __future__ import annotations

import numpy as np
import kickmix as km


def _set_bits(x: int):
    while x:
        b = (x & -x).bit_length() - 1
        yield b
        x &= x - 1


def _mobius_anf_prefix(vals: np.ndarray) -> np.ndarray:
    """Exact GF(2) Mobius transform on a downward-closed prefix 0..n-1 (any n >= 1).
    Since 0..n-1 is closed under bitwise subsets, c[m] = XOR_{x subset m} vals[x] recovers the unique
    ANF coefficients on monomials 0..n-1 such that vals[x] = XOR_{m subset x} c[m] for all 0 <= x < n!
    """
    n = len(vals)
    c = vals.astype(np.uint8).copy()
    nbits = max(1, (n - 1).bit_length())
    ids = np.arange(n)
    for b in range(nbits):
        rows = ids[(ids & (1 << b)) != 0]
        c[rows] ^= c[rows ^ (1 << b)]
    return c


def emit_127q_fullxor_circuit(
    delta: np.ndarray,
    terms: list[tuple[int, int, int, int, int]],
    A_real: int,
    brot: int = 7,
    lowbits: int = 4,
) -> tuple[km.Circuit, dict]:
    """Emit a fresh 100% Full-XOR KickMix circuit from paired-product terms (a1, b1, a2, b2, s).
    Returns (circuit, stats_dict).
    """
    delta_real = np.asarray(delta[:A_real], dtype=np.int64)
    assert delta_real.shape == (A_real, 5), f"Expected ({A_real}, 5), got {delta_real.shape}"
    # Verify signed gauge bit6 == bit5 on all valid rows
    for j in range(5):
        b5 = (delta_real[:, j] >> (brot - 2)) & 1
        b6 = (delta_real[:, j] >> (brot - 1)) & 1
        assert np.array_equal(b5, b6), f"Signed gauge bit6==bit5 violated on word {j}!"

    L = 1 << lowbits
    H = (A_real + L - 1) // L
    n_sel = (A_real - 1).bit_length()
    assert n_sel <= 11 and lowbits == 4, f"Expected n_sel<=11, lowbits=4, got {n_sel}, {lowbits}"
    n_hi = n_sel - lowbits

    # Build downward-closed low cache (1..L-1) and high cache (1..H-1)
    low_wire: dict[int, int] = {}
    low_build: list[tuple[int, int, int]] = []  # (target_q, ctrl_a, ctrl_b)
    next_q = n_sel + 5 * brot  # 11 + 35 = 46

    for b in range(lowbits):
        low_wire[1 << b] = b
    for m in range(1, L):
        if m in low_wire:
            continue
        lsb = m & -m
        rest = m ^ lsb
        q = next_q
        next_q += 1
        low_wire[m] = q
        low_build.append((q, low_wire[rest], low_wire[lsb]))

    hi_wire: dict[int, int] = {}
    hi_build: list[tuple[int, int, int]] = []
    for b in range(n_hi):
        hi_wire[1 << b] = lowbits + b
    for m in range(1, H):
        if m in hi_wire:
            continue
        lsb = m & -m
        rest = m ^ lsb
        q = next_q
        next_q += 1
        hi_wire[m] = q
        hi_build.append((q, hi_wire[rest], hi_wire[lsb]))

    temp_q = next_q
    total_qubits = temp_q + 1
    assert total_qubits <= 128, f"Exceeded 128 qubits: {total_qubits}"

    # Precompute bit-sliced truth tables of every low wire (len L) and high wire (len H)
    # plus full-address truth table over 0..A_real-1 for exact residual verification!
    addrs = np.arange(A_real, dtype=np.int64)
    lo_a = addrs & (L - 1)
    hi_a = addrs >> lowbits

    low_mon_tt = np.zeros((L, L), dtype=np.uint8)
    for m in range(L):
        low_mon_tt[m] = ((np.arange(L) & m) == m).astype(np.uint8)
    hi_mon_tt = np.zeros((H, H), dtype=np.uint8)
    for m in range(H):
        hi_mon_tt[m] = ((np.arange(H) & m) == m).astype(np.uint8)

    # Map wire_id -> (is_high, monomial_idx)
    wire_info: dict[int, tuple[bool, int]] = {}
    for m, q in low_wire.items():
        wire_info[q] = (False, m)
    for m, q in hi_wire.items():
        wire_info[q] = (True, m)

    def eval_wire_set_on_addrs(ws: set[int]) -> np.ndarray:
        acc = np.zeros(A_real, dtype=np.uint8)
        for q in ws:
            is_h, m = wire_info[q]
            if is_h:
                acc ^= hi_mon_tt[m, hi_a]
            else:
                acc ^= low_mon_tt[m, lo_a]
        return acc

    # Start emitting KickMix text
    cb = km.CircuitBuilder()
    cb.create_quantum_register(n_sel, "selection")
    for j in range(5):
        cb.create_quantum_register(brot, f"word_{j}")
    cb.alloc_qubits(total_qubits - (n_sel + 5 * brot))
    lines = [str(cb.finish_circuit()).strip()]
    mid = 0

    # 1. Build low and high monomial caches
    for q, qa, qb in low_build:
        lines.append(f"CCX q{qa} q{qb} q{q}")
    for q, qa, qb in hi_build:
        lines.append(f"CCX q{qa} q{qb} q{q}")

    # Track exact emitted values for all 30 reduced outputs (j*6 + b, b=0..5) on 0..A_real-1
    m_out = 5 * (brot - 1)
    emitted = np.zeros((m_out, A_real), dtype=np.uint8)

    def target_qubits_of_mask(s_mask: int) -> list[int]:
        tqs = []
        for o in _set_bits(s_mask):
            j, b = o // (brot - 1), o % (brot - 1)
            q_dst = n_sel + j * brot + b
            tqs.append(q_dst)
            if b == brot - 2:
                # Signed gauge bit6 == bit5: fan out simultaneously!
                tqs.append(n_sel + j * brot + (brot - 1))
        return tqs

    # 2. Emit every paired product term (a1, b1, a2, b2, s) with 1 CCX and 0 word controls!
    prod_ccx = 0
    for a1, b1, a2, b2, s in terms:
        if s == 0:
            continue
        supp_A = {low_wire[l + 1] for l in _set_bits(a1)} | {hi_wire[h + 1] for h in _set_bits(b2)}
        supp_B = {low_wire[l + 1] for l in _set_bits(a2)} | {hi_wire[h + 1] for h in _set_bits(b1)}
        if not supp_A or not supp_B:
            continue
        # Handle subset/equality cleanly: A & B == (A & (B ^ A)) ^ A (linear part absorbed at end!)
        if supp_A == supp_B:
            continue  # A & A = A is purely linear, handled by exact pure-low/pure-high fixup!
        if supp_A.issubset(supp_B):
            supp_B = supp_B - supp_A  # A & B' = A&B ^ A; linear A absorbed into exact pure fixup!
        elif supp_B.issubset(supp_A):
            supp_A = supp_A - supp_B  # A' & B = A&B ^ B; linear B absorbed into exact pure fixup!

        only_A = supp_A - supp_B
        only_B = supp_B - supp_A
        assert only_A and only_B
        pA = min(only_A)
        pB = min(only_B)
        others_A = sorted(supp_A - {pA})
        others_B = sorted(supp_B - {pB})

        # Compute A into pA (pB not in supp_A), then B into pB (pA not in supp_B)
        for q in others_A:
            lines.append(f"CX q{q} q{pA}")
        for q in others_B:
            lines.append(f"CX q{q} q{pB}")
        lines.append(f"CCX q{pA} q{pB} q{temp_q}")
        prod_ccx += 1
        for wq in target_qubits_of_mask(s):
            lines.append(f"CX q{temp_q} q{wq}")
        lines.append(f"HMR q{temp_q} b{mid}")
        lines.append(f"CZ q{pA} q{pB} if b{mid}")
        mid += 1
        for q in reversed(others_B):
            lines.append(f"CX q{q} q{pB}")
        for q in reversed(others_A):
            lines.append(f"CX q{q} q{pA}")

        # Update exact emitted truth table
        prod_val = eval_wire_set_on_addrs(supp_A) & eval_wire_set_on_addrs(supp_B)
        for o in _set_bits(s):
            emitted[o] ^= prod_val

    # 3. Exact pure-low + pure-high + constant linear fixup (0 CCX!)
    for o in range(m_out):
        j, b = o // (brot - 1), o % (brot - 1)
        desired_o = ((delta_real[:, j] >> b) & 1).astype(np.uint8)
        diff = desired_o ^ emitted[o]
        # Verify diff(lo, hi) = f_lo(lo) ^ f_hi(hi) ^ c0 on ALL valid addresses 0..A_real-1!
        c0 = int(diff[0])
        f_lo = diff[:L] ^ c0                      # valid since A_real >= L
        f_hi = diff[np.arange(H) * L] ^ c0        # valid since (H-1)*L < A_real!
        recon = (f_lo[lo_a] ^ f_hi[hi_a] ^ c0)
        assert np.array_equal(recon, diff), f"Mixed residual non-zero on output o={o} (j={j}, b={b})! mismatches={int((recon != diff).sum())}"

        anf_lo = _mobius_anf_prefix(f_lo)
        anf_hi = _mobius_anf_prefix(f_hi)
        dst_qs = [n_sel + j * brot + b]
        if b == brot - 2:
            dst_qs.append(n_sel + j * brot + (brot - 1))
        for dq in dst_qs:
            if c0:
                lines.append(f"X q{dq}")
            for m in range(1, L):
                if anf_lo[m]:
                    lines.append(f"CX q{low_wire[m]} q{dq}")
            for m in range(1, H):
                if anf_hi[m]:
                    lines.append(f"CX q{hi_wire[m]} q{dq}")

    # 4. Uncompute high cache and low cache in reverse order with 0 CCX!
    for q, qa, qb in reversed(hi_build):
        lines.append(f"HMR q{q} b{mid}")
        lines.append(f"CZ q{qa} q{qb} if b{mid}")
        mid += 1
    for q, qa, qb in reversed(low_build):
        lines.append(f"HMR q{q} b{mid}")
        lines.append(f"CZ q{qa} q{qb} if b{mid}")
        mid += 1

    circ = km.Circuit("\n".join(lines))
    cache_ccx = len(low_build) + len(hi_build)
    total_ccx = cache_ccx + prod_ccx
    stats = dict(
        qubits=total_qubits,
        cache_ccx=cache_ccx,
        low_cache_ccx=len(low_build),
        hi_cache_ccx=len(hi_build),
        prod_ccx=prod_ccx,
        total_ccx=total_ccx,
        measurements=mid,
        H=H,
        A_real=A_real,
    )
    return circ, stats
