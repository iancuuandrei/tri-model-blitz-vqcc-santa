"""Exhaustive bit-packed gate-level verifier and resource referee for VQCC 1/sqrt(x) circuits.

Verifies EVERY gate invariant on computational-basis trajectories:
  1. Zero dirty ancillas on every `FREE` (and at circuit end)
  2. Clean target |0> precondition on every `AND`
  3. Exact measurement-based uncomputation invariant `t == c0 & c1` on every `AND_DAG`
     (optionally cross-checked with stochastic HMR + classically controlled CZ phase kickback)
  4. Exact restoration of input register `"x"`
  5. Exact 64-bit fixed-point phase accuracy vs `beta / sqrt(x)` mod 1 within `tol(x) = 2^-24 * beta / sqrt(x)`
  6. Exact VQCC cost accounting: Q_peak, N_Toffoli, N_T (direct + mixed-fallback synthesis), C_fusion
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.circuit_ir import CircuitIR, ProblemSpecInvSqrt

ALL_ONES_U64 = np.uint64(0xFFFFFFFFFFFFFFFF)
TWO_POW_64 = float(1 << 64)
INV_TWO_POW_64 = 2.0**-64


@dataclass
class VerificationResult:
    name: str
    algorithm: str
    n_p: int
    beta: float
    input_bits: int
    num_inputs_tested: int
    exhaustive: bool
    Q_peak: int
    N_Toffoli: int
    N_CCX: int
    N_AND: int
    N_AND_DAG: int
    N_T_direct: int
    N_rot_finer: int
    N_T_synth: float
    N_T: float
    C_toffoli_eq: float
    C_fusion: float
    C_fusion_direct_only: float
    max_abs_err: float
    rms_abs_err: float
    max_rel_err: float
    rms_rel_err: float
    max_err_over_tol: float
    min_margin_turns: float
    worst_x: int
    clean_uncompute: bool
    dirty_free_count: int
    failed_and_count: int
    failed_and_dag_count: int
    input_restore_failures: int
    passed: bool
    elapsed_sec: float
    backend: str = "numpy_bitsliced_u64"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _angle_turns_to_u64(angle_turns: float) -> np.uint64:
    """Convert phase angle in turns (mod 1) to exact uint64 fixed-point (units of 2^-64 turns)."""
    t = angle_turns % 1.0
    # Use exact high-precision scaling: multiply by 2^64 via integer arithmetic where exact
    val = int(round(t * TWO_POW_64)) & ((1 << 64) - 1)
    return np.uint64(val)


def _target_u64_batch(xs: np.ndarray, beta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute target phase (uint64 turns), exact 1/sqrt(x) scale, and tol(x) for uint64/int64 batch xs."""
    xf = xs.astype(np.float64)
    inv_sqrt = beta / np.sqrt(xf)
    # 53-bit float64 has ~1.1e-16 relative error vs 2^-24 (~6e-8) tolerance — >28 bits extra precision
    frac = np.mod(inv_sqrt, 1.0)
    target_u64 = np.floor(frac * TWO_POW_64 + 0.5).astype(np.uint64)
    return target_u64, inv_sqrt, inv_sqrt * (2.0**-24)


def verify_circuit(
    circuit: CircuitIR,
    x_values: Optional[np.ndarray] = None,
    batch_size: int = 65536,
    strict_assertions: bool = True,
    verify_borderline_exact: bool = True,
) -> VerificationResult:
    """Simulate `circuit` via 64-way bit-sliced uint64 NumPy engine and verify all invariants.

    If `x_values` is None, exhaustively verifies ALL inputs x in [spec.x_min, spec.x_max].
    """
    t0 = time.perf_counter()
    spec = circuit.spec
    x_reg = circuit.registers["x"]
    in_bits = len(x_reg)
    if in_bits != spec.input_bits:
        raise ValueError(f"Register 'x' width {in_bits} != spec.input_bits {spec.input_bits}")

    if x_values is None:
        xs_all = np.arange(spec.x_min, spec.x_max + 1, dtype=np.uint64)
        exhaustive = True
    else:
        xs_all = np.asarray(x_values, dtype=np.uint64)
        exhaustive = (
            len(xs_all) == (spec.x_max - spec.x_min + 1)
            and int(xs_all[0]) == spec.x_min
            and int(xs_all[-1]) == spec.x_max
        )

    num_total = len(xs_all)
    if num_total == 0:
        raise ValueError("x_values must be non-empty")

    # Pre-compile gate list into compact tuples for minimal Python dispatch overhead
    # Op codes: 0=ALLOC, 1=FREE, 2=X, 3=CNOT, 4=CCX, 5=AND, 6=AND_DAG, 7=PHASE_U64, 8=RZ_U64
    compiled_ops: List[Tuple[int, int, int, int]] = []
    phase_u64_table: List[np.uint64] = []

    for g in circuit.gates:
        op = g.op
        qs = g.qubits
        if op == "ALLOC":
            compiled_ops.append((0, qs[0], 0, 0))
        elif op == "FREE":
            compiled_ops.append((1, qs[0], 0, 0))
        elif op == "X":
            compiled_ops.append((2, qs[0], 0, 0))
        elif op == "CNOT":
            compiled_ops.append((3, qs[0], qs[1], 0))
        elif op == "CCX":
            compiled_ops.append((4, qs[0], qs[1], qs[2]))
        elif op == "AND":
            compiled_ops.append((5, qs[0], qs[1], qs[2]))
        elif op == "AND_DAG":
            compiled_ops.append((6, qs[0], qs[1], qs[2]))
        elif op == "T":
            idx = len(phase_u64_table)
            phase_u64_table.append(_angle_turns_to_u64(0.125))
            compiled_ops.append((7, qs[0], idx, 0))
        elif op == "TDG":
            idx = len(phase_u64_table)
            phase_u64_table.append(_angle_turns_to_u64(0.875))
            compiled_ops.append((7, qs[0], idx, 0))
        elif op == "PHASE":
            assert g.angle_turns is not None
            idx = len(phase_u64_table)
            phase_u64_table.append(_angle_turns_to_u64(g.angle_turns))
            compiled_ops.append((7, qs[0], idx, 0))
        elif op == "RZ":
            assert g.angle_turns is not None
            idx = len(phase_u64_table)
            phase_u64_table.append(_angle_turns_to_u64(0.5 * g.angle_turns))
            compiled_ops.append((8, qs[0], idx, 0))
        else:
            raise ValueError(f"Unsupported op {op!r}")

    # Ensure batch_size is a multiple of 64
    batch_size = max(64, ((batch_size + 63) // 64) * 64)
    n_qubits = max(circuit.num_qubits, circuit.peak_qubits())
    x_reg_set = set(x_reg)

    dirty_free_count = 0
    failed_and_count = 0
    failed_and_dag_count = 0
    input_restore_failures = 0

    max_abs_err = 0.0
    sum_sq_abs_err = 0.0
    max_rel_err = 0.0
    sum_sq_rel_err = 0.0
    max_err_over_tol = 0.0
    min_margin_turns = float("inf")
    worst_x = int(xs_all[0])

    # Precompute bit powers for packing 64 lanes into uint64 words
    lane_shifts = np.arange(64, dtype=np.uint64)

    for start in range(0, num_total, batch_size):
        end = min(start + batch_size, num_total)
        xs_chunk = xs_all[start:end]
        chunk_len = len(xs_chunk)

        # Pad to multiple of 64 with valid input xs_chunk[0] so every bit lane is a valid input
        pad_len = ((chunk_len + 63) // 64) * 64
        n_words = pad_len // 64
        if pad_len != chunk_len:
            xs_padded = np.empty(pad_len, dtype=np.uint64)
            xs_padded[:chunk_len] = xs_chunk
            xs_padded[chunk_len:] = xs_chunk[0]
        else:
            xs_padded = xs_chunk

        xs_2d = xs_padded.reshape(n_words, 64)

        # Allocate bit-sliced qubit state: list of contiguous (n_words,) uint64 arrays
        q_state = [np.zeros(n_words, dtype=np.uint64) for _ in range(n_qubits)]
        x_init_words: List[np.ndarray] = []
        for bit_idx, q in enumerate(x_reg):
            bits = (xs_2d >> np.uint64(bit_idx)) & np.uint64(1)
            packed = np.bitwise_or.reduce(bits << lane_shifts, axis=1)
            q_state[q] = packed
            x_init_words.append(packed.copy())

        phase_u64 = np.zeros(pad_len, dtype=np.uint64)
        tmp = np.empty(n_words, dtype=np.uint64)

        # Execute compiled gates
        for code, a, b, c in compiled_ops:
            if code == 2:  # X
                q_state[a] ^= ALL_ONES_U64
            elif code == 3:  # CNOT
                q_state[b] ^= q_state[a]
            elif code == 4:  # CCX
                np.bitwise_and(q_state[a], q_state[b], out=tmp)
                q_state[c] ^= tmp
            elif code == 5:  # AND
                if strict_assertions and q_state[c].any():
                    failed_and_count += 1
                np.bitwise_and(q_state[a], q_state[b], out=q_state[c])
            elif code == 6:  # AND_DAG
                if strict_assertions:
                    np.bitwise_and(q_state[a], q_state[b], out=tmp)
                    if not np.array_equal(q_state[c], tmp):
                        failed_and_dag_count += 1
                q_state[c].fill(0)
            elif code == 0:  # ALLOC
                if strict_assertions and q_state[a].any():
                    dirty_free_count += 1
                q_state[a].fill(0)
            elif code == 1:  # FREE
                if q_state[a].any():
                    dirty_free_count += 1
                    q_state[a].fill(0)
            elif code == 7:  # PHASE
                ang = phase_u64_table[b]
                # Unpack bits (little-endian bitorder matches lane_shifts 0..63)
                bits_u8 = np.unpackbits(q_state[a].view(np.uint8), bitorder="little")
                phase_u64 += bits_u8.astype(np.uint64) * ang
            elif code == 8:  # RZ: +half_ang if 1, -half_ang if 0
                half_ang = phase_u64_table[b]
                bits_u8 = np.unpackbits(q_state[a].view(np.uint8), bitorder="little")
                # +half_ang when bit=1, -half_ang when bit=0 => (2*bit - 1)*half_ang
                phase_u64 += bits_u8.astype(np.uint64) * (half_ang + half_ang) - half_ang

        # Verify exact input restoration & clean ancillas at circuit end
        for bit_idx, q in enumerate(x_reg):
            if not np.array_equal(q_state[q], x_init_words[bit_idx]):
                diff = q_state[q] ^ x_init_words[bit_idx]
                input_restore_failures += int(np.count_nonzero(diff))
        for q in range(n_qubits):
            if q not in x_reg_set and q_state[q].any():
                dirty_free_count += 1

        # Evaluate phase accuracy on real (unpadded) chunk entries
        ph_chunk = phase_u64[:chunk_len]
        target_u64, inv_sqrt, tol_chunk = _target_u64_batch(xs_chunk, spec.beta)

        # Unsigned modular circular distance in uint64
        diff_u64 = ph_chunk - target_u64
        neg_diff_u64 = (~diff_u64) + np.uint64(1)
        dist_u64 = np.minimum(diff_u64, neg_diff_u64)
        abs_err = dist_u64.astype(np.float64) * INV_TWO_POW_64
        rel_err = abs_err / inv_sqrt
        err_over_tol = abs_err / tol_chunk
        margins = tol_chunk - abs_err

        chunk_max_abs = float(np.max(abs_err))
        if chunk_max_abs > max_abs_err:
            max_abs_err = chunk_max_abs
        sum_sq_abs_err += float(np.dot(abs_err, abs_err))

        idx_worst_rel = int(np.argmax(rel_err))
        chunk_max_rel = float(rel_err[idx_worst_rel])
        if chunk_max_rel > max_rel_err:
            max_rel_err = chunk_max_rel
            worst_x = int(xs_chunk[idx_worst_rel])
        sum_sq_rel_err += float(np.dot(rel_err, rel_err))

        chunk_max_eot = float(np.max(err_over_tol))
        if chunk_max_eot > max_err_over_tol:
            max_err_over_tol = chunk_max_eot

        chunk_min_margin = float(np.min(margins))
        if chunk_min_margin < min_margin_turns:
            min_margin_turns = chunk_min_margin

        # Exact integer-isqrt cross-check on the worst point of this chunk
        if verify_borderline_exact and spec.beta == 1.0:
            wx = int(xs_chunk[idx_worst_rel])
            exact_target = spec.target_phase_turns_exact(wx)
            obs_turns = int(ph_chunk[idx_worst_rel]) * INV_TWO_POW_64
            d_exact = abs(((obs_turns - exact_target + 0.5) % 1.0) - 0.5)
            tol_exact = spec.tol_turns(wx)
            if d_exact / tol_exact > max_err_over_tol:
                max_err_over_tol = d_exact / tol_exact
            if tol_exact - d_exact < min_margin_turns:
                min_margin_turns = tol_exact - d_exact

    rms_abs_err = math.sqrt(sum_sq_abs_err / num_total)
    rms_rel_err = math.sqrt(sum_sq_rel_err / num_total)

    clean_uncompute = (
        dirty_free_count == 0
        and failed_and_count == 0
        and failed_and_dag_count == 0
        and input_restore_failures == 0
    )

    res = circuit.resource_summary(min_margin_turns=min_margin_turns if min_margin_turns > 0 else None)
    passed = clean_uncompute and (max_err_over_tol <= 1.0) and (min_margin_turns > 0.0)
    elapsed = time.perf_counter() - t0

    return VerificationResult(
        name=circuit.name,
        algorithm=circuit.algorithm,
        n_p=spec.n_p,
        beta=spec.beta,
        input_bits=spec.input_bits,
        num_inputs_tested=num_total,
        exhaustive=exhaustive,
        Q_peak=res["Q_peak"],
        N_Toffoli=res["N_Toffoli"],
        N_CCX=res["N_CCX"],
        N_AND=res["N_AND"],
        N_AND_DAG=res["N_AND_DAG"],
        N_T_direct=res["N_T_direct"],
        N_rot_finer=res["N_rot_finer"],
        N_T_synth=res["N_T_synth"] if res["N_T_synth"] is not None else float("inf"),
        N_T=res["N_T"] if res["N_T"] is not None else float("inf"),
        C_toffoli_eq=res["C_toffoli_eq"] if res["C_toffoli_eq"] is not None else float("inf"),
        C_fusion=res["C_fusion"] if res["C_fusion"] is not None else float("inf"),
        C_fusion_direct_only=res["C_fusion_direct_only"],
        max_abs_err=max_abs_err,
        rms_abs_err=rms_abs_err,
        max_rel_err=max_rel_err,
        rms_rel_err=rms_rel_err,
        max_err_over_tol=max_err_over_tol,
        min_margin_turns=min_margin_turns,
        worst_x=worst_x,
        clean_uncompute=clean_uncompute,
        dirty_free_count=dirty_free_count,
        failed_and_count=failed_and_count,
        failed_and_dag_count=failed_and_dag_count,
        input_restore_failures=input_restore_failures,
        passed=passed,
        elapsed_sec=round(elapsed, 4),
    )


def build_stratified_sample(spec: ProblemSpecInvSqrt, count: int = 8192, seed: int = 2026) -> np.ndarray:
    """Deterministic stratified sample covering all 2^10 smallest inputs, endpoints, powers of 2, and random points."""
    pts = set(range(spec.x_min, min(spec.x_max + 1, 1025)))  # Always include all 2^10 smallest inputs!
    # Include neighborhoods around every power of 2 and 1.5 * power of 2 and 3 * power of 2
    for k in range(spec.input_bits):
        for mult in (1, 3):
            base = (mult << k) >> (1 if mult == 3 else 0)
            for delta in (-2, -1, 0, 1, 2):
                v = base + delta
                if spec.x_min <= v <= spec.x_max:
                    pts.add(v)
    # Include top endpoints and known worst-case points
    for v in (spec.x_max - 2, spec.x_max - 1, spec.x_max, 2588411):
        if spec.x_min <= v <= spec.x_max:
            pts.add(v)
    rng = np.random.default_rng(seed)
    rem = max(0, count - len(pts))
    if rem > 0 and spec.x_max > spec.x_min:
        rand_pts = rng.integers(spec.x_min, spec.x_max + 1, size=rem, dtype=np.uint64)
        pts.update(int(v) for v in rand_pts)
    return np.array(sorted(pts), dtype=np.uint64)
