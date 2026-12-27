"""Verified `kickmix` `.kmb` Compiler & Full Resource Model for DF-THC-SOS `Angles_k` Oracles.

Implements THREE verified reversible XOR-oracle compilers for:
    Angles_k : |a>|z>  |-->  |a>|z XOR Delta_theta_a^[k]>
with named registers `selection`, `word_0`, ..., `word_{J-1}`, HARD qubit cap <= 128,
ZERO `Z_POW` instructions, and ZERO residual phase/workspace garbage!

Compilers:
  1. `compile_unary_baseline`: Standard `kickmix` Unary Iteration over range(A).
  2. `compile_sparse_prefix_unary`: Lossless column compression (zero/constant/duplicate/
     complement columns via free X/CX) + recursive dyadic-block collapsing & zero-subtree
     skipping Unary Iteration!
  3. `compile_super_qroam`: Column-Compressed Single-CSWAP SelectSwap QROAM + O(sqrt(A))
     Craig-Gidney/Berry Measurement-Based (`HMR`) Phase Uncomputation!
       - Strips all-zero columns (e.g., gauge-sign zero MSBs + adaptive zero LSBs!)
       - Loads lambda = 2^m lanes in parallel via high-bit Unary Iteration
       - Single forward CSWAP mux tree ((lambda - 1) * W_eff Toffolis, NO reverse CSWAP!)
       - Free CX/X fanout into `word_0..word_{J-1}`
       - `HMR` all lambda * W_eff lane qubits (0 Toffolis, immediately freeing them!)
       - O(sqrt(A)) phase uncompute via `binary_to_unary` + high-bit Z-lookup (`CZ if phi`)
         + 0-Toffoli measurement-based `unary_to_binary`!
       - Automatically selects the globally optimal (lambda, uncompute_split) inside <= 128 qubits!

Verification & Cost Model:
  - `verify_angle_circuit`: Exhaustive 64-shot FORWARD & REVERSE simulation on EVERY valid
    address a in [0, A) with arbitrary nonzero initial word registers, checking:
      (a) exact XOR output on `word_0..word_{J-1}` and exact restoration of `selection`
      (b) zero workspace garbage on ALL qubits outside named registers
      (c) zero phase flip across ALL 64 measurement trajectories
      (d) `num_qubits <= 128` and `num_z_pow() == 0`
      (e) `.kmb` binary file round-trip & SHA-256 digest!
  - `decode_words_from_circuits`: Simulates the actual compiled `.kmb` circuits to extract
    every single angle word directly from `kickmix.Simulator` (end-to-end physics verification!).
  - `evaluate_full_dfthcsos_score`: Combines exact `.kmb` `Angles_k` Toffoli/qubit counts with
    exact Givens-rotation `C_fixed` (using adaptive per-edge `2*b_t - 1`!) and Low et al.
    (PRX 2025 Table 3) coherent alias-sampling heuristics for `Outer`/`Inner` to compute
    T_tot, Q_tot, and the official Benchmark III score S = lambda_eff * T_tot * Q_tot!
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import ceil, log2
from pathlib import Path
from typing import Optional

import kickmix as km
import numpy as np

from hamiltonian_femoco import ElectronicStructureHamiltonian
from sos_optimizer import DFTHCFactorization, PhysicsMetrics


MAX_ANGLE_ORACLE_QUBITS = 128


@dataclass
class CompiledOracleStats:
    batch_index: int
    strategy: str
    num_qubits: int
    num_bits: int
    num_toffolis: int
    num_instructions: int
    num_z_pow: int
    lane_count: int
    uncompute_split: int
    nominal_width: int
    effective_width: int
    workspace_qubits: int
    kmb_bytes: int = 0
    kmb_sha256: str = ""

    def to_dict(self) -> dict:
        return {
            "batch_index": self.batch_index,
            "strategy": self.strategy,
            "num_qubits": self.num_qubits,
            "num_bits": self.num_bits,
            "num_toffolis": self.num_toffolis,
            "num_instructions": self.num_instructions,
            "num_z_pow": self.num_z_pow,
            "lane_count": self.lane_count,
            "uncompute_split": self.uncompute_split,
            "nominal_width": self.nominal_width,
            "effective_width": self.effective_width,
            "workspace_qubits": self.workspace_qubits,
            "kmb_bytes": self.kmb_bytes,
            "kmb_sha256": self.kmb_sha256,
        }


# ---------------------------------------------------------------------------
# Lossless Column Compression (Zero Toffolis!)
# ---------------------------------------------------------------------------


@dataclass
class CompressedTable:
    A: int
    W_nominal: int
    W_eff: int
    eff_table: list[int]  # length A, each value in [0, 2**W_eff)
    # Mapping for each original column c in 0..W_nominal-1:
    #   ('zero', None)          -> bit is always 0
    #   ('one', None)           -> bit is always 1 (emit X)
    #   ('copy', eff_idx)       -> bit equals eff_table[a] bit eff_idx (emit CX)
    #   ('invert', eff_idx)     -> bit equals 1 ^ eff_table[a] bit eff_idx (emit X + CX)
    col_map: list[tuple[str, Optional[int]]]
    eff_care: list[int]   # length A, care bitmask in [0, 2**W_eff)


def compress_table_columns(
    table: np.ndarray | list[int],
    W: int,
    care_table: Optional[np.ndarray | list[int]] = None,
) -> CompressedTable:
    """Factors out all-zero, constant-one, duplicate, and complementary output columns
    (with optional exact Boolean don't-care masks `care_table` where 1=care, 0=don't-care!).
    """
    A = len(table)
    vals = [int(x) for x in table]

    col_map: list[tuple[str, Optional[int]]] = []
    if care_table is None:
        seen: dict[int, int] = {}
        all_ones_mask = (1 << A) - 1
        eff_cols: list[int] = []

        for c in range(W):
            col_mask = 0
            for a, v in enumerate(vals):
                if (v >> c) & 1:
                    col_mask |= 1 << a
            if col_mask == 0:
                col_map.append(("zero", None))
            elif col_mask == all_ones_mask:
                col_map.append(("one", None))
            elif col_mask in seen:
                col_map.append(("copy", seen[col_mask]))
            elif (all_ones_mask ^ col_mask) in seen:
                col_map.append(("invert", seen[all_ones_mask ^ col_mask]))
            else:
                eff_idx = len(eff_cols)
                seen[col_mask] = eff_idx
                eff_cols.append(col_mask)
                col_map.append(("copy", eff_idx))

        W_eff = len(eff_cols)
        eff_table = [0] * A
        for b, cmask in enumerate(eff_cols):
            m = cmask
            while m:
                lsb = m & -m
                a = lsb.bit_length() - 1
                eff_table[a] |= 1 << b
                m ^= lsb
        full_care = (1 << W_eff) - 1
        eff_care = [full_care] * A
        return CompressedTable(
            A=A,
            W_nominal=W,
            W_eff=W_eff,
            eff_table=eff_table,
            col_map=col_map,
            eff_care=eff_care,
        )

    # Exact Don't-Care-aware column compression!
    cares = [int(x) for x in care_table]
    eff_req0: list[int] = []
    eff_req1: list[int] = []
    for c in range(W):
        req0 = 0
        req1 = 0
        for a in range(A):
            if (cares[a] >> c) & 1:
                if (vals[a] >> c) & 1:
                    req1 |= 1 << a
                else:
                    req0 |= 1 << a
        if req1 == 0:
            col_map.append(("zero", None))
            continue
        if req0 == 0:
            col_map.append(("one", None))
            continue
        matched = False
        for e in range(len(eff_req0)):
            if (req0 & eff_req1[e]) == 0 and (req1 & eff_req0[e]) == 0:
                eff_req0[e] |= req0
                eff_req1[e] |= req1
                col_map.append(("copy", e))
                matched = True
                break
            if (req0 & eff_req0[e]) == 0 and (req1 & eff_req1[e]) == 0:
                eff_req0[e] |= req1
                eff_req1[e] |= req0
                col_map.append(("invert", e))
                matched = True
                break
        if not matched:
            e = len(eff_req0)
            eff_req0.append(req0)
            eff_req1.append(req1)
            col_map.append(("copy", e))

    W_eff = len(eff_req0)
    eff_table = [0] * A
    eff_care = [0] * A
    for b in range(W_eff):
        m1 = eff_req1[b]
        while m1:
            lsb = m1 & -m1
            a = lsb.bit_length() - 1
            eff_table[a] |= 1 << b
            eff_care[a] |= 1 << b
            m1 ^= lsb
        m0 = eff_req0[b]
        while m0:
            lsb = m0 & -m0
            a = lsb.bit_length() - 1
            eff_care[a] |= 1 << b
            m0 ^= lsb

    return CompressedTable(
        A=A,
        W_nominal=W,
        W_eff=W_eff,
        eff_table=eff_table,
        col_map=col_map,
        eff_care=eff_care,
    )


def _declare_standard_registers(
    builder: km.CircuitBuilder,
    num_sel_bits: int,
    J: int,
    beta: int,
) -> tuple[km.array, list[km.array], list[km.q]]:
    """Declares exact VQCC Benchmark III named registers `selection`, `word_0`..`word_{J-1}`."""
    sel = builder.create_quantum_register(num_sel_bits, name="selection")
    word_regs: list[km.array] = []
    flat_out: list[km.q] = []
    for j in range(J):
        w_reg = builder.create_quantum_register(beta, name=f"word_{j}")
        word_regs.append(w_reg)
        for bit_idx in range(beta):
            flat_out.append(w_reg[bit_idx])
    return sel, word_regs, flat_out


def _emit_fanout_from_src(
    builder: km.CircuitBuilder,
    src_qubits: list[km.q],
    flat_out: list[km.q],
    comp: CompressedTable,
) -> None:
    """Applies free X/CX fanout from W_eff source qubits into all W nominal output qubits."""
    for c, (kind, idx) in enumerate(comp.col_map):
        if kind == "zero":
            continue
        elif kind == "one":
            builder.x(flat_out[c])
        elif kind == "copy":
            assert idx is not None
            builder.cx(src_qubits[idx], flat_out[c])
        elif kind == "invert":
            assert idx is not None
            builder.x(flat_out[c])
            builder.cx(src_qubits[idx], flat_out[c])


def _emit_fanout_from_match(
    builder: km.CircuitBuilder,
    match_qubit: km.q,
    eff_val: int,
    flat_out: list[km.q],
    eff_to_out_targets: list[list[km.q]],
) -> None:
    """Emits CX(match_qubit, out_q) for every output bit whose effective bit is set in `eff_val`."""
    m = eff_val
    while m:
        lsb = m & -m
        b = lsb.bit_length() - 1
        for tgt in eff_to_out_targets[b]:
            builder.cx(match_qubit, tgt)
        m ^= lsb


# ---------------------------------------------------------------------------
# Compiler 1: Baseline Standard Unary Iteration
# ---------------------------------------------------------------------------


def compile_unary_baseline(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    batch_index: int = 0,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Standard sequential Unary Iteration QROM over range(A) (baseline comparator)."""
    A = len(table)
    W = J * beta
    vals = [int(x) for x in table]

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)

    with builder.unary_iteration(sel, range(A)) as it:
        for a, match_q in it:
            v = vals[a]
            while v:
                lsb = v & -v
                c = lsb.bit_length() - 1
                builder.cx(match_q, flat_out[c])
                v ^= lsb

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy="unary_baseline",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=1,
        uncompute_split=0,
        nominal_width=W,
        effective_width=W,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Compiler 2: Column-Compressed Sparse-Prefix Dyadic-Block Unary Iteration
# ---------------------------------------------------------------------------


def _emit_and_init(builder: km.CircuitBuilder, c1: km.q, c2: km.q, tgt: km.q) -> None:
    builder.reset(tgt)
    builder.ccx(c1, c2, tgt)


def _emit_and_del(builder: km.CircuitBuilder, c1: km.q, c2: km.q, tgt: km.q, m_bit: km.b) -> None:
    builder.hmr(tgt, m_bit)
    builder.ccz(c1, c2, m_bit)


def compile_sparse_prefix_unary(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    batch_index: int = 0,
    care_table: Optional[np.ndarray | list[int]] = None,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Column-compressed Don't-Care-aware recursive dyadic-block-collapsing Unary Iteration!

    Whenever ALL valid addresses inside a dyadic subtree [lo, hi) have no conflicting care
    bits (`req0 & req1 == 0`), the ENTIRE subtree collapses to the single constant `req1`
    (or 0 gates when `req1 == 0`!), saving up to 2^d - 1 Toffolis per collapsed block!
    """
    A = len(table)
    W = J * beta
    comp = compress_table_columns(table, W, care_table=care_table)

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)

    eff_to_out: list[list[km.q]] = [[] for _ in range(comp.W_eff)]
    for c, (kind, idx) in enumerate(comp.col_map):
        if kind == "one":
            builder.x(flat_out[c])
        elif kind == "copy":
            assert idx is not None
            eff_to_out[idx].append(flat_out[c])
        elif kind == "invert":
            assert idx is not None
            builder.x(flat_out[c])
            eff_to_out[idx].append(flat_out[c])

    if comp.W_eff > 0 and A > 0:
        anc = builder.alloc_qubits(num_sel_bits)
        m_bit = builder.alloc_bits(1)[0]

        def recurse(bit_pos: int, base_addr: int, ctrl_q: Optional[km.q]):
            span = 1 << (bit_pos + 1) if bit_pos >= 0 else 1
            hi = min(A, base_addr + span)
            if base_addr >= hi:
                return

            req0 = 0
            req1 = 0
            for a in range(base_addr, hi):
                ca = comp.eff_care[a]
                va = comp.eff_table[a]
                req0 |= ca & (~va)
                req1 |= ca & va

            if (req0 & req1) == 0:
                if req1 == 0:
                    return
                if ctrl_q is None:
                    m = req1
                    while m:
                        lsb = m & -m
                        b = lsb.bit_length() - 1
                        for tgt in eff_to_out[b]:
                            builder.x(tgt)
                        m ^= lsb
                else:
                    _emit_fanout_from_match(builder, ctrl_q, req1, flat_out, eff_to_out)
                return

            half = 1 << bit_pos
            left_lo, left_hi = base_addr, min(A, base_addr + half)
            right_lo, right_hi = base_addr + half, hi

            # Trailing out-of-range folding: if NO valid address lies in [right_lo, hi),
            # ctrl_q ALREADY selects [left_lo, left_hi) with ZERO Toffolis!
            if right_lo >= A:
                recurse(bit_pos - 1, left_lo, ctrl_q)
                return

            left_nonzero = any(
                (comp.eff_care[a] & comp.eff_table[a]) != 0 for a in range(left_lo, left_hi)
            )
            right_nonzero = right_lo < right_hi and any(
                (comp.eff_care[a] & comp.eff_table[a]) != 0 for a in range(right_lo, right_hi)
            )

            q_bit = sel[bit_pos]
            if ctrl_q is None:
                if left_nonzero:
                    builder.x(q_bit)
                    recurse(bit_pos - 1, left_lo, q_bit)
                    builder.x(q_bit)
                if right_nonzero:
                    recurse(bit_pos - 1, right_lo, q_bit)
            else:
                a_q = anc[bit_pos]
                if left_nonzero and right_nonzero:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    builder.x(q_bit)
                    recurse(bit_pos - 1, left_lo, a_q)
                    builder.cx(ctrl_q, a_q)
                    recurse(bit_pos - 1, right_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                elif left_nonzero:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    recurse(bit_pos - 1, left_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                    builder.x(q_bit)
                elif right_nonzero:
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    recurse(bit_pos - 1, right_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)

        recurse(num_sel_bits - 1, 0, None)
        builder.free(anc)
        builder.free(m_bit)

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy="sparse_prefix_unary",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=1,
        uncompute_split=0,
        nominal_width=W,
        effective_width=comp.W_eff,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Exact binary_to_unary / 0-Toffoli HMR unary_to_binary (Gidney / Berry et al.)
# ---------------------------------------------------------------------------


def _emit_binary_to_unary(builder: km.CircuitBuilder, targets: list[km.q]) -> None:
    """In-place binary -> one-hot unary decoder on 2**s qubits (cost: 2**s - s - 1 CSWAPs!).

    Exact transcription of `gen_binary_to_unary` from Qualtran's `kickmix/gen/lookup/gen_lookup.cc`:
      Input:  targets[0..s-1] hold s-bit binary integer x; targets[s..2**s-1] are clean |0>.
      Output: targets[x] == |1> and all other targets[k] == |0>.
    """
    n = len(targets)
    num_bits = n.bit_length() - 1
    assert (1 << num_bits) == n

    for q in targets[num_bits:]:
        builder.reset(q)
    for k in range(num_bits - 1, -1, -1):
        builder.swap(targets[k], targets[(2 << k) - 1])
    builder.x(targets[0])
    for k in range(num_bits):
        m = 1 << k
        c = 2 * m - 1
        for j in range(m - 1):
            builder.cswap(targets[c], targets[j], targets[j + m])
        for j in range(m - 1):
            builder.cx(targets[j + m], targets[c])
        builder.cx(targets[c], targets[m - 1])


def _emit_unary_to_binary_hmr(
    builder: km.CircuitBuilder,
    targets: list[km.q],
    m_bit: km.b,
) -> None:
    """Measurement-based inverse of `_emit_binary_to_unary`: ZERO TOFFOLIS!

    Exact transcription of `gen_unary_to_binary` from `gen_lookup.cc`, replacing every
    AND uncompute with `HMR` + `CZ if m_bit` and the final `X` uncompute with `HMR` + `NEG if m_bit`!
    Restores targets[0..s-1] = |x>, targets[s..2**s-1] = |0> with ZERO residual phase!
    """
    n = len(targets)
    num_bits = n.bit_length() - 1
    assert (1 << num_bits) == n

    swapped = list(targets)
    for k in range(num_bits - 1, -1, -1):
        m = 1 << k
        c = 2 * m - 1
        builder.cx(swapped[c], swapped[m - 1])
        for j in range(m - 2, -1, -1):
            builder.cx(swapped[j + m], swapped[c])
        for j in range(m - 2, -1, -1):
            builder.cx(swapped[j + m], swapped[j])
            # Uncompute swapped[j + m] == (swapped[c] & swapped[j]) with 0 Toffolis!
            builder.hmr(swapped[j + m], m_bit)
            builder.ccz(swapped[c], swapped[j], m_bit)
    # Uncompute swapped[0] == |1> with 0 Toffolis!
    builder.hmr(swapped[0], m_bit)
    builder.neg_if(m_bit)

    for k in range(num_bits):
        k2 = (2 << k) - 1
        builder.swap(targets[k], targets[k2])


def _simulate_mux_permutation(lane_bits: int, ell: int) -> list[int]:
    """Exact lane permutation pi_ell after the single-direction (lambda - 1)-CSWAP mux tree.

    Returns `slot` of length lambda = 2**lane_bits such that after the mux tree runs on
    low address `ell`, lane `j` holds the value initially loaded into lane `slot[j]`.
    Guaranteed: `slot[0] == ell`!
    """
    lam = 1 << lane_bits
    slot = list(range(lam))
    for r in range(lane_bits):
        if (ell >> r) & 1:
            step = 1 << (r + 1)
            half = 1 << r
            for j in range(0, lam, step):
                slot[j], slot[j + half] = slot[j + half], slot[j]
    assert slot[0] == ell
    return slot


# ---------------------------------------------------------------------------
# Compiler 3: Super-QROAM (Single-CSWAP + O(sqrt(A)) HMR Phase Uncompute!)
# ---------------------------------------------------------------------------


def compile_super_qroam(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    lane_bits: int,
    uncompute_split: int,
    batch_index: int = 0,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Column-Compressed Single-CSWAP SelectSwap QROAM + O(sqrt(A)) HMR Phase Uncompute!

    Toffoli count:
        <= (ceil(A / 2^m) - 2)               [Forward high-address unary iteration, zero-row skipping]
         + (2^m - 1) * W_eff                 [Single forward CSWAP mux tree; NO reverse CSWAP!]
         + (2^s - s - 1)                     [binary_to_unary for HMR phase uncompute]
         + (ceil(A / 2^s) - 2)               [High-bit Z-lookup with free CZ if phi[a]]
         + 0                                 [HMR-based unary_to_binary!]
    Peak qubits:
        max( a + W + 2^m * W_eff + (a - m),  a + W + (2^s - s) + (a - s) ) <= 128!
    """
    A = len(table)
    W = J * beta
    lam = 1 << lane_bits
    assert 1 <= lane_bits < num_sel_bits
    assert 1 <= uncompute_split < num_sel_bits

    comp = compress_table_columns(table, W)
    W_eff = comp.W_eff

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)

    if W_eff == 0:
        _emit_fanout_from_src(builder, [], flat_out, comp)
        circuit = builder.finish_circuit()
        stats = circuit.operation_statistics()
        return circuit, CompiledOracleStats(
            batch_index=batch_index,
            strategy="trivial_const",
            num_qubits=circuit.num_qubits,
            num_bits=circuit.num_bits,
            num_toffolis=0,
            num_instructions=int(stats.num_instructions),
            num_z_pow=0,
            lane_count=1,
            uncompute_split=0,
            nominal_width=W,
            effective_width=0,
            workspace_qubits=0,
        )

    # --- Phase 1: Allocate lambda clean lanes of width W_eff ---
    lane_pool = builder.alloc_qubits(lam * W_eff)
    builder.reset(lane_pool)
    lanes = [[lane_pool[j * W_eff + b] for b in range(W_eff)] for j in range(lam)]

    # --- Phase 2: Forward high-address Unary Iteration over h in [0, H) ---
    H = ceil(A / lam)
    sel_high = sel[lane_bits:]
    # Only visit high prefixes h that have at least one nonzero entry across all lambda lanes!
    active_h = []
    for h in range(H):
        base = h * lam
        if any(base + j < A and comp.eff_table[base + j] != 0 for j in range(lam)):
            active_h.append(h)

    if active_h:
        with builder.unary_iteration(sel_high, range(H)) as it:
            for h in active_h:
                it.move_to(h)
                mq = it.match_qubit
                base = h * lam
                for j in range(lam):
                    idx = base + j
                    if idx < A:
                        v = comp.eff_table[idx]
                        while v:
                            lsb = v & -v
                            b = lsb.bit_length() - 1
                            builder.cx(mq, lanes[j][b])
                            v ^= lsb

    # --- Phase 3: Single Forward CSWAP Mux Tree ((lambda - 1) * W_eff Toffolis!) ---
    for r in range(lane_bits):
        ctrl_q = sel[r]
        step = 1 << (r + 1)
        half = 1 << r
        for j in range(0, lam, step):
            lane_a = lanes[j]
            lane_b = lanes[j + half]
            for b in range(W_eff):
                builder.cswap(ctrl_q, lane_a[b], lane_b[b])

    # --- Phase 4: Free CX / X Fanout from Lane 0 into `word_0..word_{J-1}` ---
    _emit_fanout_from_src(builder, lanes[0], flat_out, comp)

    # --- Phase 5: HMR ALL lambda * W_eff Lane Qubits & Compute Classical Phase Table phi[0..A-1] ---
    # Initialize classical phase table phi[0..A-1] to False in one C++ broadcast
    phi_bits = builder.alloc_bits(A)
    builder.bit_store(phi_bits, False)
    m_bit = builder.alloc_bits(1)[0]

    # Precompute mux permutations pi[ell][j]
    mux_perms = [_simulate_mux_permutation(lane_bits, ell) for ell in range(lam)]

    for j in range(lam):
        for b in range(W_eff):
            builder.hmr(lanes[j][b], m_bit)
            # Determine which valid addresses a have bit b == 1 in lane j after mux!
            flips = []
            for a in range(A):
                h = a >> lane_bits
                ell = a & (lam - 1)
                src = (h << lane_bits) | mux_perms[ell][j]
                if src < A and ((comp.eff_table[src] >> b) & 1):
                    flips.append(a)
            if flips:
                # Single C++ broadcast of `BIT_INVERT phi[a] if m_bit` across all flips!
                builder.cx(m_bit, km.array([phi_bits[a] for a in flips]))

    # FREE ALL lambda * W_eff lane qubits BEFORE allocating unary phase-fixup ancillae!
    builder.free(lane_pool)

    # --- Phase 6: O(sqrt(A)) Phase Fixup (-1)^{phi[a]} ---
    s = uncompute_split
    n_unary = 1 << s
    u_anc = builder.alloc_qubits(n_unary - s)
    unary_qubits = [sel[i] for i in range(s)] + [u_anc[i] for i in range(n_unary - s)]

    _emit_binary_to_unary(builder, unary_qubits)

    H_u = ceil(A / n_unary)
    sel_hi_u = sel[s:]
    with builder.unary_iteration(sel_hi_u, range(H_u)) as it:
        for hi_u, mq in it:
            base_u = hi_u << s
            lim = min(n_unary, A - base_u)
            for low_u in range(lim):
                a = base_u | low_u
                builder.ccz(mq, unary_qubits[low_u], phi_bits[a])

    _emit_unary_to_binary_hmr(builder, unary_qubits, m_bit)

    builder.free(u_anc)
    builder.free(phi_bits)
    builder.free(m_bit)

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy=f"super_qroam_L{lam}_S{n_unary}",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=lam,
        uncompute_split=s,
        nominal_width=W,
        effective_width=W_eff,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Compiler 4: In-Place Lane-0 Super-QROAM (Saves W_eff Qubits -> Unlocks Higher lambda!)
# ---------------------------------------------------------------------------


def compile_inplace_super_qroam(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    lane_bits: int,
    uncompute_split: int,
    batch_index: int = 0,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """In-Place Lane-0 SelectSwap QROAM + O(sqrt(A)) HMR Phase Uncompute!

    Reuses the W_eff primary target qubits of `word_0..word_{J-1}` as Lane 0 via an exact
    reversible pre/post CNOT basis change for duplicate/complementary columns!
    Only allocates (lambda - 1) * W_eff ancilla lane qubits (saving a FULL W_eff qubits
    compared to out-of-place Super-QROAM, unlocking lambda=4 or lambda=8 inside <= 128 qubits!).

    Toffoli count:
        <= (ceil(A / 2^m) - 2)               [Forward high-address unary iteration]
         + 2 * (2^m - 1) * W_eff             [Route Lane 0 -> ell, then ell -> Lane 0]
         + (2^s - s - 1) + (ceil(A / 2^s) - 2) [O(sqrt(A)) HMR phase uncompute on lanes 1..lam-1]
    """
    A = len(table)
    W = J * beta
    lam = 1 << lane_bits
    assert 1 <= lane_bits < num_sel_bits
    assert 1 <= uncompute_split < num_sel_bits

    comp = compress_table_columns(table, W)
    W_eff = comp.W_eff

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)

    if W_eff == 0:
        _emit_fanout_from_src(builder, [], flat_out, comp)
        circuit = builder.finish_circuit()
        stats = circuit.operation_statistics()
        return circuit, CompiledOracleStats(
            batch_index=batch_index,
            strategy="trivial_const",
            num_qubits=circuit.num_qubits,
            num_bits=circuit.num_bits,
            num_toffolis=0,
            num_instructions=int(stats.num_instructions),
            num_z_pow=0,
            lane_count=1,
            uncompute_split=0,
            nominal_width=W,
            effective_width=0,
            workspace_qubits=0,
        )

    # Identify the primary output qubit for each effective bit b in 0..W_eff-1
    primary_out: list[Optional[km.q]] = [None] * W_eff
    dup_pairs: list[tuple[km.q, km.q]] = []  # (primary_q, duplicate_q)
    invert_targets: list[km.q] = []
    const_one_targets: list[km.q] = []

    for c, (kind, idx) in enumerate(comp.col_map):
        if kind == "zero":
            continue
        elif kind == "one":
            const_one_targets.append(flat_out[c])
        elif kind in ("copy", "invert"):
            assert idx is not None
            if primary_out[idx] is None:
                primary_out[idx] = flat_out[c]
            else:
                dup_pairs.append((primary_out[idx], flat_out[c]))
            if kind == "invert":
                invert_targets.append(flat_out[c])

    lane0: list[km.q] = [q for q in primary_out if q is not None]
    assert len(lane0) == W_eff

    # Pre-fanout basis change: dup_q ^= primary_q (0 Toffolis!)
    for pq, dq in dup_pairs:
        builder.cx(pq, dq)

    # Allocate ONLY (lambda - 1) clean ancilla lanes!
    anc_pool = builder.alloc_qubits((lam - 1) * W_eff)
    builder.reset(anc_pool)
    lanes: list[list[km.q]] = [lane0] + [
        [anc_pool[(j - 1) * W_eff + b] for b in range(W_eff)] for j in range(1, lam)
    ]

    # Route Lane 0 -> slot ell (reverse level order: r = m-1 down to 0)
    for r in range(lane_bits - 1, -1, -1):
        ctrl_q = sel[r]
        step = 1 << (r + 1)
        half = 1 << r
        for j in range(0, lam, step):
            lane_a = lanes[j]
            lane_b = lanes[j + half]
            for b in range(W_eff):
                builder.cswap(ctrl_q, lane_a[b], lane_b[b])

    # Forward high-address Unary Iteration over h in [0, H)
    H = ceil(A / lam)
    sel_high = sel[lane_bits:]
    active_h = [
        h
        for h in range(H)
        if any(h * lam + j < A and comp.eff_table[h * lam + j] != 0 for j in range(lam))
    ]
    if active_h:
        with builder.unary_iteration(sel_high, range(H)) as it:
            for h in active_h:
                it.move_to(h)
                mq = it.match_qubit
                base = h * lam
                for j in range(lam):
                    idx = base + j
                    if idx < A:
                        v = comp.eff_table[idx]
                        while v:
                            lsb = v & -v
                            b = lsb.bit_length() - 1
                            builder.cx(mq, lanes[j][b])
                            v ^= lsb

    # Reverse CSWAP mux (r = 0 up to m-1): restores Lane 0 = z_prim ^ T_eff[a],
    # and puts T_eff[h*lam + pi_ell[j]] into ancilla lane j (j = 1..lam-1)!
    for r in range(lane_bits):
        ctrl_q = sel[r]
        step = 1 << (r + 1)
        half = 1 << r
        for j in range(0, lam, step):
            lane_a = lanes[j]
            lane_b = lanes[j + half]
            for b in range(W_eff):
                builder.cswap(ctrl_q, lane_a[b], lane_b[b])

    # Post-fanout basis change & constant/invert flips (0 Toffolis!)
    for pq, dq in dup_pairs:
        builder.cx(pq, dq)
    for tq in invert_targets:
        builder.x(tq)
    for tq in const_one_targets:
        builder.x(tq)

    # HMR ONLY ancilla lanes j = 1..lam-1 into classical phase table phi[0..A-1]
    phi_bits = builder.alloc_bits(A)
    builder.bit_store(phi_bits, False)
    m_bit = builder.alloc_bits(1)[0]
    mux_perms = [_simulate_mux_permutation(lane_bits, ell) for ell in range(lam)]

    for j in range(1, lam):
        for b in range(W_eff):
            builder.hmr(lanes[j][b], m_bit)
            flips = []
            for a in range(A):
                h = a >> lane_bits
                ell = a & (lam - 1)
                src = (h << lane_bits) | mux_perms[ell][j]
                if src < A and ((comp.eff_table[src] >> b) & 1):
                    flips.append(a)
            if flips:
                builder.cx(m_bit, km.array([phi_bits[a] for a in flips]))

    builder.free(anc_pool)

    # O(sqrt(A)) Phase Fixup (-1)^{phi[a]}
    s = uncompute_split
    n_unary = 1 << s
    u_anc = builder.alloc_qubits(n_unary - s)
    unary_qubits = [sel[i] for i in range(s)] + [u_anc[i] for i in range(n_unary - s)]

    _emit_binary_to_unary(builder, unary_qubits)
    H_u = ceil(A / n_unary)
    sel_hi_u = sel[s:]
    with builder.unary_iteration(sel_hi_u, range(H_u)) as it:
        for hi_u, mq in it:
            base_u = hi_u << s
            lim = min(n_unary, A - base_u)
            for low_u in range(lim):
                a = base_u | low_u
                builder.ccz(mq, unary_qubits[low_u], phi_bits[a])
    _emit_unary_to_binary_hmr(builder, unary_qubits, m_bit)

    builder.free(u_anc)
    builder.free(phi_bits)
    builder.free(m_bit)

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy=f"inplace_qroam_L{lam}_S{n_unary}",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=lam,
        uncompute_split=s,
        nominal_width=W,
        effective_width=W_eff,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Compiler 5: Generalized m-Bit Reed-Muller Folded QROAM + O(sqrt(A / 2^m)) HMR Uncompute!
# ---------------------------------------------------------------------------


def _complete_block_min_mobius(vals_b: list[int], care_b: list[int], m: int) -> list[int]:
    """Completes don't-care bits inside a 2^m block to minimize high-order GF(2) Möbius terms!"""
    lam = 1 << m
    has_care1 = any(care_b[e] and vals_b[e] for e in range(lam))
    has_care0 = any(care_b[e] and not vals_b[e] for e in range(lam))
    if not has_care1:
        return [0] * lam
    if not has_care0:
        return [1] * lam

    dc_idx = [e for e in range(lam) if not care_b[e]]
    if not dc_idx:
        return list(vals_b)

    # Exact minimum-degree / minimum-weight search when <= 4 don't-cares (handles ALL m=1, m=2!)
    if len(dc_idx) <= 4:
        best_v = list(vals_b)
        best_key = (10**9, 10**9, 10**9)
        for assign in range(1 << len(dc_idx)):
            cand = list(vals_b)
            for k, e in enumerate(dc_idx):
                cand[e] = (assign >> k) & 1
            f = list(cand)
            for bit in range(m):
                step = 1 << bit
                for mask in range(lam):
                    if mask & step:
                        f[mask] ^= f[mask ^ step]
            # Minimize: (count of deg>=2 nonzero terms, count of deg==1 nonzero terms, f[0])
            hi_cnt = sum(1 for mk in range(1, lam) if mk.bit_count() >= 2 and f[mk])
            d1_cnt = sum(1 for mk in range(1, lam) if mk.bit_count() == 1 and f[mk])
            key = (hi_cnt, d1_cnt, f[0])
            if key < best_key:
                best_key = key
                best_v = cand
        return best_v

    # Fast greedy fallback for m >= 3 with > 4 don't-cares: inherit nearest lower-Hamming neighbor
    out = list(vals_b)
    for e in dc_idx:
        out[e] = out[e & (e - 1)] if e > 0 else 0
    return out


def compile_folded_rm_qroam(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    fold_bits: int,
    uncompute_split: int,
    batch_index: int = 0,
    care_table: Optional[np.ndarray | list[int]] = None,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Generalized m-bit Don't-Care-Aware Reed-Muller Folded QROAM + O(sqrt(A/2^m)) HMR Uncompute!

    Upgrades over standard QROAM:
      1. Exact Don't-Care column compression + block-level Möbius-minimal completion.
      2. Buffer-column compression over h in [0, H): constant-0 skipped, constant-1 uses free
         CX(M_S, prim[b]) (0 ancillae, 0 Toffolis!), identical buffer columns share 1 ancilla!
      3. Dyadic-block-collapsing high-address UI over sel[m:] (collapses uniform/zero high
         subtrees to 1 node / 0 Toffolis!).
      4. O(sqrt(A / 2^m)) HMR phase fixup acting ONLY on sel[m:]!
    """
    A = len(table)
    W = J * beta
    m = fold_bits
    lam = 1 << m
    assert 1 <= m < num_sel_bits
    hi_bits = num_sel_bits - m
    assert 1 <= uncompute_split < hi_bits

    comp = compress_table_columns(table, W, care_table=care_table)
    W_eff = comp.W_eff

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)

    if W_eff == 0:
        _emit_fanout_from_src(builder, [], flat_out, comp)
        circuit = builder.finish_circuit()
        stats = circuit.operation_statistics()
        return circuit, CompiledOracleStats(
            batch_index=batch_index,
            strategy="trivial_const",
            num_qubits=circuit.num_qubits,
            num_bits=circuit.num_bits,
            num_toffolis=0,
            num_instructions=int(stats.num_instructions),
            num_z_pow=0,
            lane_count=1,
            uncompute_split=0,
            nominal_width=W,
            effective_width=0,
            workspace_qubits=0,
        )

    primary_out: list[Optional[km.q]] = [None] * W_eff
    dup_pairs: list[tuple[km.q, km.q]] = []
    invert_targets: list[km.q] = []
    const_one_targets: list[km.q] = []

    for c, (kind, idx) in enumerate(comp.col_map):
        if kind == "zero":
            continue
        elif kind == "one":
            const_one_targets.append(flat_out[c])
        elif kind in ("copy", "invert"):
            assert idx is not None
            if primary_out[idx] is None:
                primary_out[idx] = flat_out[c]
            else:
                dup_pairs.append((primary_out[idx], flat_out[c]))
            if kind == "invert":
                invert_targets.append(flat_out[c])

    prim: list[km.q] = [q for q in primary_out if q is not None]
    assert len(prim) == W_eff

    # Precompute Don't-Care-completed GF(2) Möbius transform per high prefix h in [0, H)
    H = ceil(A / lam)
    mobius: list[list[int]] = [[0] * lam for _ in range(H)]
    for h in range(H):
        base = h * lam
        if care_table is None and base + lam <= A:
            # Fast word-level Walsh-Möbius transform over all W_eff bits simultaneously!
            f = [comp.eff_table[base + ell] for ell in range(lam)]
            for bit in range(m):
                step = 1 << bit
                for mask in range(lam):
                    if mask & step:
                        f[mask] ^= f[mask ^ step]
            mobius[h] = f
        else:
            # Bit-level Möbius-minimal Don't-Care completion!
            vals_h = [0] * lam
            for b in range(W_eff):
                vb = [0] * lam
                cb = [0] * lam
                for ell in range(lam):
                    idx = base + ell
                    if idx < A:
                        vb[ell] = (comp.eff_table[idx] >> b) & 1
                        cb[ell] = (comp.eff_care[idx] >> b) & 1
                comp_b = _complete_block_min_mobius(vb, cb, m)
                for ell in range(lam):
                    if comp_b[ell]:
                        vals_h[ell] |= 1 << b
            f = vals_h
            for bit in range(m):
                step = 1 << bit
                for mask in range(lam):
                    if mask & step:
                        f[mask] ^= f[mask ^ step]
            mobius[h] = f

    # Compress buffer columns over h in [0, H): skip 0, constant-1 -> free CX, share duplicates!
    all_h_ones = (1 << H) - 1
    seen_buf: dict[int, int] = {}
    buf_h_masks: list[int] = []
    const1_sb: list[tuple[int, int]] = []          # (S_mask, b) where mobius[h][S]_b === 1
    ccx_ops: list[tuple[int, int, int]] = []       # (S_mask, b, buf_idx)

    for S_mask in range(1, lam):
        for b in range(W_eff):
            h_mask = 0
            for h in range(H):
                if (mobius[h][S_mask] >> b) & 1:
                    h_mask |= 1 << h
            if h_mask == 0:
                continue
            elif h_mask == all_h_ones:
                const1_sb.append((S_mask, b))
            elif h_mask in seen_buf:
                ccx_ops.append((S_mask, b, seen_buf[h_mask]))
            else:
                b_idx = len(buf_h_masks)
                seen_buf[h_mask] = b_idx
                buf_h_masks.append(h_mask)
                ccx_ops.append((S_mask, b, b_idx))

    n_buf = len(buf_h_masks)

    # Pre-fanout basis change: dup_q ^= primary_q (0 Toffolis!)
    for pq, dq in dup_pairs:
        builder.cx(pq, dq)

    buf_pool = builder.alloc_qubits(n_buf) if n_buf > 0 else None
    if buf_pool is not None:
        builder.reset(buf_pool)

    # Build combined Phase-1 payload per h: lower W_eff bits = g(h), upper n_buf bits = buf_pool
    pay_h = [mobius[h][0] for h in range(H)]
    for b_idx, h_mask in enumerate(buf_h_masks):
        shift = W_eff + b_idx
        mm = h_mask
        while mm:
            lsb = mm & -mm
            h = lsb.bit_length() - 1
            pay_h[h] |= 1 << shift
            mm ^= lsb

    phase1_targets: list[km.q] = list(prim) + ([buf_pool[i] for i in range(n_buf)] if buf_pool is not None else [])

    m_bit = builder.alloc_bits(1)[0]

    # --- Phase 1: Dyadic-Block-Collapsed Forward High-Address UI over sel[m:] ---
    sel_hi = sel[m:]
    if any(p != 0 for p in pay_h):
        hi_anc = builder.alloc_qubits(hi_bits)

        def emit_pay(ctrl_q: Optional[km.q], val: int) -> None:
            v = val
            while v:
                lsb = v & -v
                pos = lsb.bit_length() - 1
                if ctrl_q is None:
                    builder.x(phase1_targets[pos])
                else:
                    builder.cx(ctrl_q, phase1_targets[pos])
                v ^= lsb

        def recurse_hi(bit_pos: int, base_h: int, ctrl_q: Optional[km.q]) -> None:
            span = 1 << (bit_pos + 1) if bit_pos >= 0 else 1
            hi_h = min(H, base_h + span)
            if base_h >= hi_h:
                return
            first_p = pay_h[base_h]
            if all(pay_h[h] == first_p for h in range(base_h + 1, hi_h)):
                if first_p != 0:
                    emit_pay(ctrl_q, first_p)
                return

            half = 1 << bit_pos
            l_lo, l_hi = base_h, min(H, base_h + half)
            r_lo, r_hi = base_h + half, hi_h
            if r_lo >= H:
                recurse_hi(bit_pos - 1, l_lo, ctrl_q)
                return
            l_nz = any(pay_h[h] != 0 for h in range(l_lo, l_hi))
            r_nz = r_lo < r_hi and any(pay_h[h] != 0 for h in range(r_lo, r_hi))
            q_bit = sel_hi[bit_pos]

            if ctrl_q is None:
                if l_nz:
                    builder.x(q_bit)
                    recurse_hi(bit_pos - 1, l_lo, q_bit)
                    builder.x(q_bit)
                if r_nz:
                    recurse_hi(bit_pos - 1, r_lo, q_bit)
            else:
                a_q = hi_anc[bit_pos]
                if l_nz and r_nz:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    builder.x(q_bit)
                    recurse_hi(bit_pos - 1, l_lo, a_q)
                    builder.cx(ctrl_q, a_q)
                    recurse_hi(bit_pos - 1, r_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                elif l_nz:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    recurse_hi(bit_pos - 1, l_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                    builder.x(q_bit)
                elif r_nz:
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    recurse_hi(bit_pos - 1, r_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)

        recurse_hi(hi_bits - 1, 0, None)
        builder.free(hi_anc)

    # --- Phase 2: Compute needed low-bit monomials M_S & apply CX (const-1) + CCX (buffered) ---
    needed_masks = set(S_mask for S_mask, _ in const1_sb) | set(S_mask for S_mask, _, _ in ccx_ops)
    monomial_q: dict[int, km.q] = {1 << i: sel[i] for i in range(m)}
    and_chain: list[tuple[int, km.q, km.q, km.q]] = []
    req_multi: set[int] = set()
    for mk in needed_masks:
        cur = mk
        while cur.bit_count() >= 2:
            req_multi.add(cur)
            lsb = cur & -cur
            cur ^= lsb
    req_sorted = sorted(req_multi, key=lambda x: (x.bit_count(), x))
    mono_anc = builder.alloc_qubits(len(req_sorted)) if req_sorted else None
    for idx_m, mk in enumerate(req_sorted):
        lsb = mk & -mk
        rest = mk ^ lsb
        c1 = monomial_q[lsb]
        c2 = monomial_q[rest]
        tq = mono_anc[idx_m]
        _emit_and_init(builder, c1, c2, tq)
        monomial_q[mk] = tq
        and_chain.append((mk, c1, c2, tq))

    for S_mask, b in const1_sb:
        builder.cx(monomial_q[S_mask], prim[b])
    if buf_pool is not None:
        for S_mask, b, b_idx in ccx_ops:
            builder.ccx(monomial_q[S_mask], buf_pool[b_idx], prim[b])

    for _, c1, c2, tq in reversed(and_chain):
        _emit_and_del(builder, c1, c2, tq, m_bit)
    if mono_anc is not None:
        builder.free(mono_anc)

    # Post-fanout basis change & constant/invert flips (0 Toffolis!)
    for pq, dq in dup_pairs:
        builder.cx(pq, dq)
    for tq in invert_targets:
        builder.x(tq)
    for tq in const_one_targets:
        builder.x(tq)

    # --- Phase 3 & 4: HMR all n_buf buffer qubits -> classical phi[0..H-1] & O(sqrt(H)) Fixup ---
    if buf_pool is not None:
        phi_bits = builder.alloc_bits(H)
        builder.bit_store(phi_bits, False)
        active_phi_h = 0
        for b_idx, h_mask in enumerate(buf_h_masks):
            builder.hmr(buf_pool[b_idx], m_bit)
            active_phi_h |= h_mask
            flips = []
            mm = h_mask
            while mm:
                lsb = mm & -mm
                flips.append(lsb.bit_length() - 1)
                mm ^= lsb
            if flips:
                builder.cx(m_bit, km.array([phi_bits[h] for h in flips]))
        builder.free(buf_pool)

        s = uncompute_split
        n_unary = 1 << s
        u_anc = builder.alloc_qubits(n_unary - s)
        unary_qubits = [sel_hi[i] for i in range(s)] + [u_anc[i] for i in range(n_unary - s)]
        _emit_binary_to_unary(builder, unary_qubits)
        H_u = ceil(H / n_unary)
        sel_hi_u = sel_hi[s:]
        with builder.unary_iteration(sel_hi_u, range(H_u)) as it:
            for hi_u in range(H_u):
                base_u = hi_u << s
                lim = min(n_unary, H - base_u)
                # Only visit hi_u if at least one h in this block can have a nonzero phase!
                block_mask = ((1 << lim) - 1) << base_u
                if not (active_phi_h & block_mask):
                    continue
                it.move_to(hi_u)
                mq = it.match_qubit
                for low_u in range(lim):
                    h_idx = base_u | low_u
                    if (active_phi_h >> h_idx) & 1:
                        builder.ccz(mq, unary_qubits[low_u], phi_bits[h_idx])
        _emit_unary_to_binary_hmr(builder, unary_qubits, m_bit)
        builder.free(u_anc)
        builder.free(phi_bits)

    builder.free(m_bit)

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy=f"folded_rm_L{lam}_S{1 << uncompute_split}",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=lam,
        uncompute_split=uncompute_split,
        nominal_width=W,
        effective_width=W_eff,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Compiler 6: Split 1-Body / 2-Body Precision-Decoupled Reed-Muller Folded QROAM!
# ---------------------------------------------------------------------------


def compile_split_1b_2b_folded_rm(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    split_idx: int,
    fold_bits: int,
    uncompute_split: int,
    batch_index: int = 0,
    care_table: Optional[np.ndarray | list[int]] = None,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Splits `table = table_1b (a < split_idx) XOR table_2b (a >= split_idx)` inside ONE circuit!

    When two-body angles are quantized to coarse `beta_2 < brot` (with MSB===0!), `table_2b`
    has ONLY `W_2b_eff <= J * (beta_2 - 1)` active columns (far fewer than full `J * brot`!).
      - Stage A: Pruned sparse-prefix unary on `a < split_idx` (<= split_idx - 2 Toffolis,
        zero workspace left behind!).
      - Stage B: Don't-Care-aware m-bit Reed-Muller Folded QROAM on `a >= split_idx` using
        ONLY `W_2b_eff` active columns (unlocking m=1, 2, 3 inside <= 128 qubits even at large J!),
        with `h < split_idx // 2^m` automatically skipped at 0 Toffolis!
    """
    A = len(table)
    W = J * beta
    m = fold_bits
    lam = 1 << m
    assert 0 < split_idx < A
    assert 1 <= m < num_sel_bits
    hi_bits = num_sel_bits - m
    assert 1 <= uncompute_split < hi_bits

    full_mask = (1 << W) - 1
    vals = [int(x) for x in table]
    cares = [full_mask] * A if care_table is None else [int(x) for x in care_table]

    # Disjoint support decomposition:
    # Stage A MUST output 0 on all a >= split_idx (care = full_mask, val = 0).
    t1 = [vals[a] if a < split_idx else 0 for a in range(A)]
    c1 = [cares[a] if a < split_idx else full_mask for a in range(A)]
    # Stage B MUST output 0 on all a < split_idx (care = full_mask, val = 0).
    t2 = [0 if a < split_idx else vals[a] for a in range(A)]
    c2 = [full_mask if a < split_idx else cares[a] for a in range(A)]

    comp1 = compress_table_columns(t1, W, care_table=c1)
    comp2 = compress_table_columns(t2, W, care_table=c2)

    builder = km.CircuitBuilder()
    builder.set_max_qubits(MAX_ANGLE_ORACLE_QUBITS)
    sel, _, flat_out = _declare_standard_registers(builder, num_sel_bits, J, beta)
    m_bit = builder.alloc_bits(1)[0]

    # --- Stage A: Pruned sparse-prefix unary for a < split_idx (0 on a >= split_idx) ---
    if comp1.W_eff > 0:
        eff1_to_out: list[list[km.q]] = [[] for _ in range(comp1.W_eff)]
        for c, (kind, idx) in enumerate(comp1.col_map):
            if kind == "one":
                builder.x(flat_out[c])
            elif kind == "copy":
                assert idx is not None
                eff1_to_out[idx].append(flat_out[c])
            elif kind == "invert":
                assert idx is not None
                builder.x(flat_out[c])
                eff1_to_out[idx].append(flat_out[c])

        anc1 = builder.alloc_qubits(num_sel_bits)

        def rec1(bit_pos: int, base_addr: int, ctrl_q: Optional[km.q]) -> None:
            span = 1 << (bit_pos + 1) if bit_pos >= 0 else 1
            hi = min(A, base_addr + span)
            if base_addr >= hi:
                return
            req0 = 0
            req1 = 0
            for a in range(base_addr, hi):
                ca = comp1.eff_care[a]
                va = comp1.eff_table[a]
                req0 |= ca & (~va)
                req1 |= ca & va
            if (req0 & req1) == 0:
                if req1 == 0:
                    return
                if ctrl_q is None:
                    mm = req1
                    while mm:
                        lsb = mm & -mm
                        b = lsb.bit_length() - 1
                        for tgt in eff1_to_out[b]:
                            builder.x(tgt)
                        mm ^= lsb
                else:
                    _emit_fanout_from_match(builder, ctrl_q, req1, flat_out, eff1_to_out)
                return

            half = 1 << bit_pos
            l_lo, l_hi = base_addr, min(A, base_addr + half)
            r_lo, r_hi = base_addr + half, hi
            if r_lo >= A:
                rec1(bit_pos - 1, l_lo, ctrl_q)
                return
            l_nz = any((comp1.eff_care[a] & comp1.eff_table[a]) != 0 for a in range(l_lo, l_hi))
            r_nz = r_lo < r_hi and any((comp1.eff_care[a] & comp1.eff_table[a]) != 0 for a in range(r_lo, r_hi))
            q_bit = sel[bit_pos]
            if ctrl_q is None:
                if l_nz:
                    builder.x(q_bit)
                    rec1(bit_pos - 1, l_lo, q_bit)
                    builder.x(q_bit)
                if r_nz:
                    rec1(bit_pos - 1, r_lo, q_bit)
            else:
                a_q = anc1[bit_pos]
                if l_nz and r_nz:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    builder.x(q_bit)
                    rec1(bit_pos - 1, l_lo, a_q)
                    builder.cx(ctrl_q, a_q)
                    rec1(bit_pos - 1, r_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                elif l_nz:
                    builder.x(q_bit)
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    rec1(bit_pos - 1, l_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                    builder.x(q_bit)
                elif r_nz:
                    _emit_and_init(builder, ctrl_q, q_bit, a_q)
                    rec1(bit_pos - 1, r_lo, a_q)
                    _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)

        rec1(num_sel_bits - 1, 0, None)
        builder.free(anc1)

    # --- Stage B: m-bit Reed-Muller Folded QROAM for a >= split_idx (ONLY W_2b_eff columns!) ---
    W2_eff = comp2.W_eff
    if W2_eff > 0:
        primary_out: list[Optional[km.q]] = [None] * W2_eff
        dup_pairs: list[tuple[km.q, km.q]] = []
        invert_targets: list[km.q] = []
        const_one_targets: list[km.q] = []

        for c, (kind, idx) in enumerate(comp2.col_map):
            if kind == "zero":
                continue
            elif kind == "one":
                const_one_targets.append(flat_out[c])
            elif kind in ("copy", "invert"):
                assert idx is not None
                if primary_out[idx] is None:
                    primary_out[idx] = flat_out[c]
                else:
                    dup_pairs.append((primary_out[idx], flat_out[c]))
                if kind == "invert":
                    invert_targets.append(flat_out[c])

        prim: list[km.q] = [q for q in primary_out if q is not None]
        H = ceil(A / lam)
        mobius: list[list[int]] = [[0] * lam for _ in range(H)]
        for h in range(H):
            base = h * lam
            if base + lam <= split_idx:
                continue  # Strictly zero block in a < split_idx!
            vals_h = [0] * lam
            for b in range(W2_eff):
                vb = [0] * lam
                cb = [0] * lam
                for ell in range(lam):
                    idx_a = base + ell
                    if idx_a < A:
                        vb[ell] = (comp2.eff_table[idx_a] >> b) & 1
                        cb[ell] = (comp2.eff_care[idx_a] >> b) & 1
                comp_b = _complete_block_min_mobius(vb, cb, m)
                for ell in range(lam):
                    if comp_b[ell]:
                        vals_h[ell] |= 1 << b
            f = vals_h
            for bit in range(m):
                step = 1 << bit
                for mask in range(lam):
                    if mask & step:
                        f[mask] ^= f[mask ^ step]
            mobius[h] = f

        all_h_ones = (1 << H) - 1
        seen_buf: dict[int, int] = {}
        buf_h_masks: list[int] = []
        const1_sb: list[tuple[int, int]] = []
        ccx_ops: list[tuple[int, int, int]] = []
        for S_mask in range(1, lam):
            for b in range(W2_eff):
                h_mask = 0
                for h in range(H):
                    if (mobius[h][S_mask] >> b) & 1:
                        h_mask |= 1 << h
                if h_mask == 0:
                    continue
                elif h_mask == all_h_ones:
                    const1_sb.append((S_mask, b))
                elif h_mask in seen_buf:
                    ccx_ops.append((S_mask, b, seen_buf[h_mask]))
                else:
                    b_idx = len(buf_h_masks)
                    seen_buf[h_mask] = b_idx
                    buf_h_masks.append(h_mask)
                    ccx_ops.append((S_mask, b, b_idx))

        n_buf = len(buf_h_masks)
        for pq, dq in dup_pairs:
            builder.cx(pq, dq)
        buf_pool = builder.alloc_qubits(n_buf) if n_buf > 0 else None
        if buf_pool is not None:
            builder.reset(buf_pool)

        pay_h = [mobius[h][0] for h in range(H)]
        for b_idx, h_mask in enumerate(buf_h_masks):
            shift = W2_eff + b_idx
            mm = h_mask
            while mm:
                lsb = mm & -mm
                h = lsb.bit_length() - 1
                pay_h[h] |= 1 << shift
                mm ^= lsb
        phase1_targets: list[km.q] = list(prim) + ([buf_pool[i] for i in range(n_buf)] if buf_pool is not None else [])
        sel_hi = sel[m:]

        if any(p != 0 for p in pay_h):
            hi_anc = builder.alloc_qubits(hi_bits)

            def emit_pay2(ctrl_q: Optional[km.q], val: int) -> None:
                v = val
                while v:
                    lsb = v & -v
                    pos = lsb.bit_length() - 1
                    if ctrl_q is None:
                        builder.x(phase1_targets[pos])
                    else:
                        builder.cx(ctrl_q, phase1_targets[pos])
                    v ^= lsb

            def rec_hi2(bit_pos: int, base_h: int, ctrl_q: Optional[km.q]) -> None:
                span = 1 << (bit_pos + 1) if bit_pos >= 0 else 1
                hi_h = min(H, base_h + span)
                if base_h >= hi_h:
                    return
                first_p = pay_h[base_h]
                if all(pay_h[h] == first_p for h in range(base_h + 1, hi_h)):
                    if first_p != 0:
                        emit_pay2(ctrl_q, first_p)
                    return
                half = 1 << bit_pos
                l_lo, l_hi = base_h, min(H, base_h + half)
                r_lo, r_hi = base_h + half, hi_h
                if r_lo >= H:
                    rec_hi2(bit_pos - 1, l_lo, ctrl_q)
                    return
                l_nz = any(pay_h[h] != 0 for h in range(l_lo, l_hi))
                r_nz = r_lo < r_hi and any(pay_h[h] != 0 for h in range(r_lo, r_hi))
                q_bit = sel_hi[bit_pos]
                if ctrl_q is None:
                    if l_nz:
                        builder.x(q_bit)
                        rec_hi2(bit_pos - 1, l_lo, q_bit)
                        builder.x(q_bit)
                    if r_nz:
                        rec_hi2(bit_pos - 1, r_lo, q_bit)
                else:
                    a_q = hi_anc[bit_pos]
                    if l_nz and r_nz:
                        builder.x(q_bit)
                        _emit_and_init(builder, ctrl_q, q_bit, a_q)
                        builder.x(q_bit)
                        rec_hi2(bit_pos - 1, l_lo, a_q)
                        builder.cx(ctrl_q, a_q)
                        rec_hi2(bit_pos - 1, r_lo, a_q)
                        _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                    elif l_nz:
                        builder.x(q_bit)
                        _emit_and_init(builder, ctrl_q, q_bit, a_q)
                        rec_hi2(bit_pos - 1, l_lo, a_q)
                        _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)
                        builder.x(q_bit)
                    elif r_nz:
                        _emit_and_init(builder, ctrl_q, q_bit, a_q)
                        rec_hi2(bit_pos - 1, r_lo, a_q)
                        _emit_and_del(builder, ctrl_q, q_bit, a_q, m_bit)

            rec_hi2(hi_bits - 1, 0, None)
            builder.free(hi_anc)

        needed_masks = set(S_mask for S_mask, _ in const1_sb) | set(S_mask for S_mask, _, _ in ccx_ops)
        monomial_q: dict[int, km.q] = {1 << i: sel[i] for i in range(m)}
        and_chain: list[tuple[int, km.q, km.q, km.q]] = []
        req_multi: set[int] = set()
        for mk in needed_masks:
            cur = mk
            while cur.bit_count() >= 2:
                req_multi.add(cur)
                lsb = cur & -cur
                cur ^= lsb
        req_sorted = sorted(req_multi, key=lambda x: (x.bit_count(), x))
        mono_anc = builder.alloc_qubits(len(req_sorted)) if req_sorted else None
        for idx_m, mk in enumerate(req_sorted):
            lsb = mk & -mk
            rest = mk ^ lsb
            c1 = monomial_q[lsb]
            c2 = monomial_q[rest]
            tq = mono_anc[idx_m]
            _emit_and_init(builder, c1, c2, tq)
            monomial_q[mk] = tq
            and_chain.append((mk, c1, c2, tq))

        for S_mask, b in const1_sb:
            builder.cx(monomial_q[S_mask], prim[b])
        if buf_pool is not None:
            for S_mask, b, b_idx in ccx_ops:
                builder.ccx(monomial_q[S_mask], buf_pool[b_idx], prim[b])

        for _, c1, c2, tq in reversed(and_chain):
            _emit_and_del(builder, c1, c2, tq, m_bit)
        if mono_anc is not None:
            builder.free(mono_anc)

        for pq, dq in dup_pairs:
            builder.cx(pq, dq)
        for tq in invert_targets:
            builder.x(tq)
        for tq in const_one_targets:
            builder.x(tq)

        if buf_pool is not None:
            phi_bits = builder.alloc_bits(H)
            builder.bit_store(phi_bits, False)
            active_phi_h = 0
            for b_idx, h_mask in enumerate(buf_h_masks):
                builder.hmr(buf_pool[b_idx], m_bit)
                active_phi_h |= h_mask
                flips = []
                mm = h_mask
                while mm:
                    lsb = mm & -mm
                    flips.append(lsb.bit_length() - 1)
                    mm ^= lsb
                if flips:
                    builder.cx(m_bit, km.array([phi_bits[h] for h in flips]))
            builder.free(buf_pool)

            s = uncompute_split
            n_unary = 1 << s
            u_anc = builder.alloc_qubits(n_unary - s)
            unary_qubits = [sel_hi[i] for i in range(s)] + [u_anc[i] for i in range(n_unary - s)]
            _emit_binary_to_unary(builder, unary_qubits)
            H_u = ceil(H / n_unary)
            sel_hi_u = sel_hi[s:]
            with builder.unary_iteration(sel_hi_u, range(H_u)) as it:
                for hi_u in range(H_u):
                    base_u = hi_u << s
                    lim = min(n_unary, H - base_u)
                    block_mask = ((1 << lim) - 1) << base_u
                    if not (active_phi_h & block_mask):
                        continue
                    it.move_to(hi_u)
                    mq = it.match_qubit
                    for low_u in range(lim):
                        h_idx = base_u | low_u
                        if (active_phi_h >> h_idx) & 1:
                            builder.ccz(mq, unary_qubits[low_u], phi_bits[h_idx])
            _emit_unary_to_binary_hmr(builder, unary_qubits, m_bit)
            builder.free(u_anc)
            builder.free(phi_bits)

    builder.free(m_bit)
    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    return circuit, CompiledOracleStats(
        batch_index=batch_index,
        strategy=f"split_rm_L{lam}_S{1 << uncompute_split}",
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffolis=int(stats.num_toffoli_like),
        num_instructions=int(stats.num_instructions),
        num_z_pow=int(stats.num_z_pow()),
        lane_count=lam,
        uncompute_split=uncompute_split,
        nominal_width=W,
        effective_width=W2_eff,
        workspace_qubits=circuit.num_qubits - num_sel_bits - W,
    )


# ---------------------------------------------------------------------------
# Auto-Selecting Optimal Per-Batch Oracle Compiler (Strictly <= 128 Qubits!)
# ---------------------------------------------------------------------------


def compile_optimal_angle_oracle(
    table: np.ndarray | list[int],
    num_sel_bits: int,
    J: int,
    beta: int,
    batch_index: int = 0,
    max_qubits: int = MAX_ANGLE_ORACLE_QUBITS,
    care_table: Optional[np.ndarray | list[int]] = None,
    split_idx: Optional[int] = None,
) -> tuple[km.Circuit, CompiledOracleStats]:
    """Automatically selects the lowest-Toffoli verified strategy inside <= max_qubits!

    Evaluates ALL SIX verified XOR-oracle compilers (Don't-Care-aware when `care_table` is set!):
      1. `sparse_prefix_unary` (Don't-Care dyadic-block collapsing + trailing folding + zero-skipping!)
      2. `folded_rm_qroam` (Don't-Care Möbius-minimal m-bit Reed-Muller folding + buffer sharing + dyadic UI + O(sqrt(A/2^m)) HMR!)
      3. `split_1b_2b_folded_rm` (Splits a < split_idx vs a >= split_idx for beta_2-decoupled 2-body folding!)
      4. `super_qroam` (Out-of-place single-CSWAP QROAM + O(sqrt(A)) HMR uncompute)
      5. `inplace_super_qroam` (In-place Lane-0 SelectSwap QROAM + O(sqrt(A)) HMR uncompute)
    across all feasible (lane_bits m, uncompute_split s) fitting strictly inside <= 128 qubits!
    """
    A = len(table)
    W = J * beta
    comp = compress_table_columns(table, W, care_table=care_table)
    W_eff = comp.W_eff

    best_circ, best_stats = compile_sparse_prefix_unary(
        table, num_sel_bits, J, beta, batch_index=batch_index, care_table=care_table
    )

    if W_eff == 0 or num_sel_bits <= 2:
        return best_circ, best_stats

    candidates: list[tuple[int, str, int, int]] = []  # (est_toff, mode, m, s)

    # Check if split 1b/2b has strictly narrower 2-body active width!
    W2_eff = W_eff
    if split_idx is not None and 0 < split_idx < A:
        full_mask = (1 << W) - 1
        t2_probe = [0 if a < split_idx else int(table[a]) for a in range(A)]
        c2_probe = None if care_table is None else [full_mask if a < split_idx else int(care_table[a]) for a in range(A)]
        W2_eff = compress_table_columns(t2_probe, W, care_table=c2_probe).W_eff

    for m in range(1, min(num_sel_bits - 1, 5)):
        lam = 1 << m
        H = ceil(A / lam)
        hi_bits = num_sel_bits - m

        # --- Option C: Global m-bit Reed-Muller Folded QROAM ---
        n_mono_anc = max(0, lam - m - 1)
        q_rm_fwd = num_sel_bits + W + (lam - 1) * W_eff + max(hi_bits, n_mono_anc)
        slack = 24 if care_table is not None else 0
        if q_rm_fwd <= max_qubits + slack and hi_bits >= 2:
            best_s_rm = None
            best_t_rm = 10**18
            for s in range(1, hi_bits):
                n_u = 1 << s
                q_u = num_sel_bits + W + (n_u - s) + (hi_bits - s)
                if q_u > max_qubits:
                    continue
                t_u = (n_u - s - 1) + max(0, ceil(H / n_u) - 2)
                if t_u < best_t_rm:
                    best_t_rm = t_u
                    best_s_rm = s
            if best_s_rm is not None:
                est_rm = max(0, H - 2) + n_mono_anc + (lam - 1) * W_eff + best_t_rm
                candidates.append((est_rm, "folded_rm", m, best_s_rm))

        # --- Option D: Split 1b/2b Precision-Decoupled m-bit Reed-Muller Folded QROAM ---
        if split_idx is not None and 0 < split_idx < A and W2_eff < W_eff and hi_bits >= 2:
            q_srm = num_sel_bits + W + (lam - 1) * W2_eff + max(hi_bits, n_mono_anc)
            if q_srm <= max_qubits + slack:
                best_s_srm = None
                best_t_srm = 10**18
                for s in range(1, hi_bits):
                    n_u = 1 << s
                    q_u = num_sel_bits + W + (n_u - s) + (hi_bits - s)
                    if q_u > max_qubits:
                        continue
                    t_u = (n_u - s - 1) + max(0, ceil(H / n_u) - 2)
                    if t_u < best_t_srm:
                        best_t_srm = t_u
                        best_s_srm = s
                if best_s_srm is not None:
                    H_active = ceil((A - split_idx) / lam)
                    est_srm = (split_idx - 2) + max(0, H_active - 2) + n_mono_anc + (lam - 1) * W2_eff + best_t_srm
                    candidates.append((est_srm, "split_rm", m, best_s_srm))

        # --- Options A & B: Out-of-place & In-place SelectSwap QROAM ---
        best_s = None
        best_uncomp_t = 10**18
        for s in range(1, num_sel_bits):
            n_u = 1 << s
            q_u = num_sel_bits + W + (n_u - s) + (num_sel_bits - s)
            if q_u > max_qubits:
                continue
            t_u = (n_u - s - 1) + max(0, ceil(A / n_u) - 2)
            if t_u < best_uncomp_t:
                best_uncomp_t = t_u
                best_s = s
        if best_s is None:
            continue

        q_oop = num_sel_bits + W + lam * W_eff + hi_bits
        if q_oop <= max_qubits:
            est_oop = max(0, H - 2) + (lam - 1) * W_eff + best_uncomp_t
            candidates.append((est_oop, "oop", m, best_s))

        q_inp = num_sel_bits + W + (lam - 1) * W_eff + hi_bits
        if q_inp <= max_qubits:
            est_inp = max(0, H - 2) + 2 * (lam - 1) * W_eff + best_uncomp_t
            candidates.append((est_inp, "inplace", m, best_s))

    candidates.sort()
    for _, mode, m, s in candidates[:5]:
        try:
            if mode == "folded_rm":
                circ, st = compile_folded_rm_qroam(
                    table,
                    num_sel_bits,
                    J,
                    beta,
                    fold_bits=m,
                    uncompute_split=s,
                    batch_index=batch_index,
                    care_table=care_table,
                )
            elif mode == "split_rm":
                assert split_idx is not None
                circ, st = compile_split_1b_2b_folded_rm(
                    table,
                    num_sel_bits,
                    J,
                    beta,
                    split_idx=split_idx,
                    fold_bits=m,
                    uncompute_split=s,
                    batch_index=batch_index,
                    care_table=care_table,
                )
            elif mode == "oop":
                circ, st = compile_super_qroam(
                    table, num_sel_bits, J, beta, lane_bits=m, uncompute_split=s, batch_index=batch_index
                )
            else:
                circ, st = compile_inplace_super_qroam(
                    table, num_sel_bits, J, beta, lane_bits=m, uncompute_split=s, batch_index=batch_index
                )
            if circ.num_qubits <= max_qubits and st.num_toffolis < best_stats.num_toffolis:
                best_circ, best_stats = circ, st
        except (ValueError, AssertionError):
            continue

    return best_circ, best_stats


# ---------------------------------------------------------------------------
# Exhaustive 64-Shot Forward + Reverse Verification & `.kmb` Serialization
# ---------------------------------------------------------------------------


def verify_angle_circuit(
    circuit: km.Circuit,
    expected_table: np.ndarray | list[int],
    J: int,
    beta: int,
    shots_per_address: int = 64,
    seed: int = 20261225,
    kmb_path: Optional[str | Path] = None,
) -> dict:
    """Exhaustively verifies a compiled `Angles_k` circuit per VQCC Benchmark III rules!

    Checks:
      1. `num_qubits <= 128` and `num_z_pow() == 0`.
      2. Exact named registers: `selection`, `word_0` .. `word_{J-1}` with exact widths.
      3. Optional `.kmb` binary write + reload round-trip + SHA-256 digest.
      4. Exhaustive simulation of ALL valid addresses a in [0, A), BOTH forward and reverse,
         for `shots_per_address` (64) independent HMR measurement trajectories each, starting
         from ARBITRARY RANDOM NONZERO initial `word_0..word_{J-1}` states |z>:
           - Forward: |a>|z>|0>_ws  |-->  |a>|z XOR table[a]>|0>_ws  with ZERO phase flip!
           - Reverse: |a>|z XOR table[a]>|0>_ws  |-->  |a>|z>|0>_ws  with ZERO phase flip!
    """
    A = len(expected_table)
    vals = [int(x) for x in expected_table]
    stats = circuit.operation_statistics()

    assert circuit.num_qubits <= MAX_ANGLE_ORACLE_QUBITS, (
        f"Circuit exceeded 128-qubit cap: {circuit.num_qubits}"
    )
    assert stats.num_z_pow() == 0, f"Forbidden Z_POW gates present: {stats.num_z_pow()}"

    reg_data = circuit.register_data
    assert "selection" in reg_data, "Missing named register 'selection'"
    sel_q = list(reg_data["selection"])
    word_qs = []
    for j in range(J):
        rname = f"word_{j}"
        assert rname in reg_data, f"Missing named register '{rname}'"
        wq = list(reg_data[rname])
        assert len(wq) == beta, f"Register '{rname}' width {len(wq)} != {beta}"
        word_qs.append(wq)

    named_q_ids = set(sel_q)
    for wq in word_qs:
        named_q_ids.update(wq)
    ws_qubits = [km.q(i) for i in range(circuit.num_qubits) if km.q(i) not in named_q_ids]

    # Round-trip `.kmb` serialization if path provided
    kmb_bytes = 0
    kmb_sha256 = ""
    sim_circuit = circuit
    if kmb_path is not None:
        kmb_path = Path(kmb_path)
        kmb_path.parent.mkdir(parents=True, exist_ok=True)
        circuit.to_file(kmb_path, format="kmb")
        raw = kmb_path.read_bytes()
        kmb_bytes = len(raw)
        kmb_sha256 = hashlib.sha256(raw).hexdigest()
        sim_circuit = km.Circuit.from_file(kmb_path, format="kmb")
        assert sim_circuit == circuit, "KMB binary round-trip mismatch!"

    # Vectorized batched SIMD simulation: batch_size = shots_per_address * chunk_addrs
    # Process in chunks of 256 addresses x 64 shots = 16,384 shots at once (blazing fast in C++20 SIMD!)
    rng = np.random.default_rng(seed)
    mask_word = (1 << beta) - 1
    chunk_addrs = min(A, 256)
    total_shots_verified = 0

    for start in range(0, A, chunk_addrs):
        end = min(A, start + chunk_addrs)
        n_a = end - start
        batch_n = n_a * shots_per_address
        addrs = np.repeat(np.arange(start, end, dtype=np.int64), shots_per_address)

        # Random arbitrary nonzero initial words z_j for EVERY shot (proving true XOR oracle!)
        init_words = [
            rng.integers(0, 1 << beta, size=batch_n, dtype=np.int64) for _ in range(J)
        ]
        # Expected XOR deltas per word
        exp_deltas = [
            np.repeat(
                np.array([(vals[a] >> (j * beta)) & mask_word for a in range(start, end)], dtype=np.int64),
                shots_per_address,
            )
            for j in range(J)
        ]
        after_fwd_words = [init_words[j] ^ exp_deltas[j] for j in range(J)]

        sim = km.Simulator(batch_size=batch_n, seed=seed + start * 131)
        sim.use_same_registers_as(sim_circuit)

        # Write selection & initial words across shots (2D bool arrays: width x batch_n)
        sel_bits = ((addrs[None, :] >> np.arange(len(sel_q))[:, None]) & 1).astype(np.bool_)
        sim.write_across_shots("selection", sel_bits)
        for j in range(J):
            w_bits = ((init_words[j][None, :] >> np.arange(beta)[:, None]) & 1).astype(np.bool_)
            sim.write_across_shots(f"word_{j}", w_bits)

        # --- FORWARD RUN ---
        sim.do(sim_circuit)

        # Check selection unchanged
        assert np.array_equal(sim.read_across_shots("selection"), sel_bits), "Selection corrupted on forward pass!"
        # Check every word_j == init_words[j] ^ delta_j
        for j in range(J):
            want_bits = ((after_fwd_words[j][None, :] >> np.arange(beta)[:, None]) & 1).astype(np.bool_)
            got_bits = sim.read_across_shots(f"word_{j}")
            assert np.array_equal(got_bits, want_bits), f"Forward mismatch on word_{j} in chunk [{start},{end})"
        # Check ZERO workspace garbage
        if ws_qubits:
            ws_vals = sim.read_across_shots(ws_qubits, out=int)
            assert not any(ws_vals), f"Nonzero workspace garbage after forward pass!"
        # Check ZERO phase flips across ALL trajectories!
        assert sim.read_phase_flipped_across_shots(out=int) == 0, "Residual phase flip after forward pass!"

        # --- REVERSE RUN (applying self-inverse XOR oracle a second time!) ---
        sim.do(sim_circuit)

        assert np.array_equal(sim.read_across_shots("selection"), sel_bits), "Selection corrupted on reverse pass!"
        for j in range(J):
            want_bits = ((init_words[j][None, :] >> np.arange(beta)[:, None]) & 1).astype(np.bool_)
            got_bits = sim.read_across_shots(f"word_{j}")
            assert np.array_equal(got_bits, want_bits), f"Reverse mismatch on word_{j} in chunk [{start},{end})"
        if ws_qubits:
            ws_vals = sim.read_across_shots(ws_qubits, out=int)
            assert not any(ws_vals), "Nonzero workspace garbage after reverse pass!"
        assert sim.read_phase_flipped_across_shots(out=int) == 0, "Residual phase flip after reverse pass!"

        total_shots_verified += 2 * batch_n

    return {
        "verified": True,
        "addresses_verified": A,
        "shots_per_address": shots_per_address,
        "total_forward_and_reverse_shots": total_shots_verified,
        "num_qubits": circuit.num_qubits,
        "num_toffolis": int(stats.num_toffoli_like),
        "num_z_pow": int(stats.num_z_pow()),
        "kmb_bytes": kmb_bytes,
        "kmb_sha256": kmb_sha256,
    }


def decode_diff_batches_from_circuits(
    circuits: list[km.Circuit],
    A: int,
    J: int,
    beta: int,
    seed: int = 2026,
) -> list[np.ndarray]:
    """Extracts the EXACT table Delta_theta_a^[k] by simulating the actual `.kmb` circuits!"""
    extracted: list[np.ndarray] = []
    for k, circ in enumerate(circuits):
        sim = km.Simulator(batch_size=A, seed=seed + k)
        sim.use_same_registers_as(circ)
        sel_len = len(circ.register_data["selection"])
        addrs = np.arange(A, dtype=np.int64)
        sel_bits = ((addrs[None, :] >> np.arange(sel_len)[:, None]) & 1).astype(np.bool_)
        sim.write_across_shots("selection", sel_bits)
        sim.do(circ)
        assert sim.read_phase_flipped_across_shots(out=int) == 0

        # Read out word_0..word_{J-1} across all A addresses
        packed = [0] * A
        for j in range(J):
            w_bool = sim.read_across_shots(f"word_{j}")  # (beta, A)
            for b in range(beta):
                row_b = w_bool[b]
                shift = j * beta + b
                for a in np.flatnonzero(row_b):
                    packed[int(a)] |= 1 << shift
        extracted.append(np.array(packed, dtype=object))
    return extracted


# ---------------------------------------------------------------------------
# Full Benchmark III Resource & Objective Accounting (Low et al. PRX 2025 + VQCC)
# ---------------------------------------------------------------------------


def _coherent_alias_prep_cost(
    L_entries: int,
    keep_bits: int = 10,
) -> tuple[int, int]:
    """Low et al. (PRX 2025 Table 3) / Babbush et al. (2018) QROAM-optimized coherent alias prep.

    Returns:
        (toffoli_cost_one_way, workspace_qubits)
    """
    if L_entries <= 1:
        return 0, 0
    n_idx = ceil(log2(L_entries))
    data_width = n_idx + keep_bits  # alias index + keep probability
    # Optimize QROAM lane factor lambda = 2^m for minimum Toffolis:
    best_qrom = 10**18
    best_ws = 0
    for m in range(0, min(n_idx, 6) + 1):
        lam = 1 << m
        t_qrom = max(0, ceil(L_entries / lam) - 1) + (lam - 1) * data_width
        ws = lam * data_width + (n_idx - m)
        if t_qrom < best_qrom:
            best_qrom = t_qrom
            best_ws = ws
    # Uniform state prep + QROAM + comparator + controlled-swap of alias index
    t_one_way = 3 * n_idx + best_qrom + keep_bits + n_idx
    ws_tot = best_ws + keep_bits + n_idx + 2
    return int(t_one_way), int(ws_tot)


def evaluate_full_dfthcsos_score(
    ham: ElectronicStructureHamiltonian,
    fac: DFTHCFactorization,
    physics: PhysicsMetrics,
    oracle_stats: list[CompiledOracleStats],
    J: int,
    beta: int,
    edge_bits: Optional[np.ndarray] = None,
    keep_bits: int = 10,
) -> dict:
    """Computes full VQCC Benchmark III score S = lambda_eff * T_tot * Q_tot!

    Accounting (arXiv:2610.23832v2 §3.3.2 & Low et al. PRX 2025 Table 3):
      - `T_ang = 2 * sum_k C_ang_k` (EXACT measured Toffolis from compiled `.kmb` circuits!)
      - `C_fixed`: Controlled Givens rotation adders across all N-1 = 75 edges:
            each b_t-bit controlled Givens adder costs (2 * b_t - 1) Toffolis;
            4 calls per SOSSA walk step (forward + inverse rotation across Majorana/spin pair)
      - `Outer`: coherent alias state preparation over L_out = 1 + R*C terms (nu_out = 2)
      - `Inner`: coherent alias state preparation over L_in = N + R*C*(B + 1) entries (nu_in = 4)
      - `Q_persistent = 2*N + a + ceil(log2(1 + R*C)) + J*beta + beta + 6`
      - `Q_tot = Q_persistent + max(W_out, W_in, max_k W_ang_k)`
      - `S = lambda_eff * T_tot * Q_tot`
    """
    N = ham.N
    A = N + fac.R * fac.B
    a = ceil(log2(max(A, 2)))

    # 1. Exact measured Angle oracle Toffoli cost (forward + reverse = factor 2)
    sum_ang_oneway = sum(st.num_toffolis for st in oracle_stats)
    T_ang = 2 * sum_ang_oneway
    W_ang_max = max((st.workspace_qubits for st in oracle_stats), default=0)

    # 2. Controlled Givens rotation cost C_fixed (adaptive per-edge 2*b_t - 1!)
    if edge_bits is None:
        bits_arr = np.full(N - 1, beta, dtype=np.int32)
    else:
        bits_arr = np.asarray(edge_bits, dtype=np.int32)
    givens_one_pass = int(np.sum(2 * bits_arr - 1))
    C_fixed = 4 * givens_one_pass  # forward + inverse x 2 rotation calls in SOSSA walk

    # 3. Outer & Inner state-preparation heuristics (Low et al. Table 3 coherent alias sampling)
    L_out = 1 + fac.R * fac.C
    C_out_1, W_out = _coherent_alias_prep_cost(L_out, keep_bits=keep_bits)
    nu_out = 2
    T_out = nu_out * C_out_1

    # Inner prepares over (B + 1) weights per (rho, c) + N one-body weights
    L_in = N + fac.R * fac.C * (fac.B + 1)
    C_in_1, W_in = _coherent_alias_prep_cost(L_in, keep_bits=keep_bits)
    nu_in = 4
    T_in = nu_in * C_in_1

    T_tot = T_ang + C_fixed + T_out + T_in

    # 4. Persistent + Peak Workspace Qubits
    n_out_bits = ceil(log2(max(L_out, 2)))
    Q_persistent = 2 * N + a + n_out_bits + J * beta + beta + 6
    Q_ws = max(W_out, W_in, W_ang_max)
    Q_tot = Q_persistent + Q_ws

    S_total = float(physics.lambda_eff) * float(T_tot) * float(Q_tot) if physics.feasible else float("inf")

    return {
        "S_total": S_total,
        "lambda_eff": float(physics.lambda_eff),
        "Lambda": float(physics.Lambda),
        "E_gap": float(physics.E_gap),
        "T_tot": int(T_tot),
        "T_ang": int(T_ang),
        "T_ang_oneway": int(sum_ang_oneway),
        "C_fixed": int(C_fixed),
        "T_out": int(T_out),
        "T_in": int(T_in),
        "Q_tot": int(Q_tot),
        "Q_persistent": int(Q_persistent),
        "Q_workspace": int(Q_ws),
        "W_ang_max": int(W_ang_max),
        "W_out": int(W_out),
        "W_in": int(W_in),
        "max_oracle_qubits": max((st.num_qubits for st in oracle_stats), default=0),
        "num_batches_K": len(oracle_stats),
        "J": J,
        "beta": beta,
        "mean_edge_bits": float(np.mean(bits_arr)),
        "A_addresses": A,
        "selection_bits": a,
    }
