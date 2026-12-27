"""Kaggle VQCC Drop-In Adapter & Official `kickmix` v2 (.kmx/.kmb) Bridge.

Provides:
  1. Lossless translation from our clean JSON `CircuitIR` to official Google Quantum AI
     `kickmix` v2 circuits (`.kmx` text and `.kmb` binary v2), mapping `AND_DAG` to true
     X-basis measurement-based uncomputation (`HMR q b0; CZ c0 c1 if b0`) and `ALLOC`/`FREE`
     to `R` (triggering kickmix's built-in dirty-ancilla anti-cheat trap if any ancilla != |0>).
  2. High-speed C++20 SIMD verification via `kickmix.Simulator` with `shots_per_x = 64`
     randomized HMR measurement outcomes and Fiat-Shamir SHA-256 digest reporting.
  3. Drop-in loader for the official Kaggle competition data bundle (`data/verifiers/` and
     `data/sample_submission/invsqrt.kmb`) once downloaded from Kaggle.
"""

from __future__ import annotations

from decimal import Decimal
import hashlib
import importlib.util
import io
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.circuit_ir import CircuitIR, ProblemSpecInvSqrt, classify_phase_angle

try:
    import kickmix as km

    KICKMIX_AVAILABLE = True
except ImportError:  # pragma: no cover
    KICKMIX_AVAILABLE = False


def _format_kmx_exponent(half_turns: float) -> str:
    """Format half-turn exponent for kickmix `.kmx` without scientific notation (exact to >128 bits)."""
    # Normalize to [0, 2) half turns
    t = half_turns % 2.0
    # Convert exact binary float to exact Decimal representation!
    d = Decimal.from_float(t)
    s = format(d, "f")
    if "." not in s:
        s += ".0"
    else:
        s = s.rstrip("0")
        if s.endswith("."):
            s += "0"
    return s


def circuit_ir_to_kmx_text(circuit: CircuitIR) -> str:
    """Serialize `CircuitIR` to official kickmix v2 `.kmx` text assembly."""
    lines: List[str] = [
        f"# VQCC kickmix v2 circuit exported from CircuitIR: {circuit.name}",
        f"# Algorithm: {circuit.algorithm} | n_p={circuit.spec.n_p} | beta={circuit.spec.beta}",
    ]
    x_reg = circuit.registers["x"]
    for q in x_reg:
        lines.append(f"APPEND_TO_REGISTER q{q} r0")
    lines.append('REGISTER r0 "x"')

    for g in circuit.gates:
        op = g.op
        qs = g.qubits
        if op == "ALLOC":
            lines.append(f"R q{qs[0]}")
        elif op == "FREE":
            lines.append(f"R q{qs[0]}")
        elif op == "X":
            lines.append(f"X q{qs[0]}")
        elif op == "CNOT":
            lines.append(f"CX q{qs[0]} q{qs[1]}")
        elif op == "CCX":
            lines.append(f"CCX q{qs[0]} q{qs[1]} q{qs[2]}")
        elif op == "AND":
            lines.append(f"R q{qs[2]}")
            lines.append(f"CCX q{qs[0]} q{qs[1]} q{qs[2]}")
        elif op == "AND_DAG":
            # Gidney measurement-based uncomputation: X-basis demolition + classically controlled CZ fixup
            lines.append(f"HMR q{qs[2]} b0")
            lines.append(f"CZ q{qs[0]} q{qs[1]} if b0")
        elif op == "T":
            lines.append(f"Z_POW q{qs[0]} 0.25")
        elif op == "TDG":
            lines.append(f"Z_POW q{qs[0]} 1.75")
        elif op == "PHASE":
            assert g.angle_turns is not None
            half_turns = (2.0 * g.angle_turns) % 2.0
            if abs(half_turns) < 1e-15 or abs(half_turns - 2.0) < 1e-15:
                continue
            if abs(half_turns - 1.0) < 1e-15:
                lines.append(f"Z q{qs[0]}")
            else:
                lines.append(f"Z_POW q{qs[0]} {_format_kmx_exponent(half_turns)}")
        elif op == "RZ":
            assert g.angle_turns is not None
            # Up to global phase -angle/2, diagonal on |1> vs |0>; emit Z_POW for relative phase
            half_turns = (2.0 * g.angle_turns) % 2.0
            lines.append(f"Z_POW q{qs[0]} {_format_kmx_exponent(half_turns)}")
        else:
            raise ValueError(f"Unsupported op for kmx export: {op!r}")

    return "\n".join(lines) + "\n"


def circuit_ir_to_kickmix(circuit: CircuitIR) -> Any:
    """Convert `CircuitIR` into a native `kickmix.Circuit` object."""
    if not KICKMIX_AVAILABLE:
        raise RuntimeError("kickmix package is not installed in this Python environment.")
    kmx_text = circuit_ir_to_kmx_text(circuit)
    return km.Circuit.from_file(io.StringIO(kmx_text), format="kmx")


def export_kmb(circuit: CircuitIR, path: str | Path) -> Tuple[Path, str]:
    """Export `CircuitIR` to official binary v2 `.kmb` file and return (path, sha256_hex)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    km_circ = circuit_ir_to_kickmix(circuit)
    km_circ.to_file(str(out_path), format="kmb")
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return out_path, sha256


def export_kmx(circuit: CircuitIR, path: str | Path) -> Path:
    """Export `CircuitIR` to official text `.kmx` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(circuit_ir_to_kmx_text(circuit), encoding="utf-8")
    return out_path


def verify_with_kickmix(
    circuit: CircuitIR,
    x_values: Optional[np.ndarray] = None,
    shots_per_x: int = 64,
    batch_inputs: int = 64,
) -> Dict[str, Any]:
    """Cross-verify `CircuitIR` inside Google's official C++20 SIMD `kickmix.Simulator`.

    Runs `shots_per_x` independent randomized HMR/R trajectories per input `x`, verifying:
      - input register "x" restored identically on every shot,
      - every scratch qubit returned to |0> on every shot (and zero random sign flips from R/HMR!),
      - tracked phase within tol(x) = 2^-24 * beta / sqrt(x) turns on every shot.
    """
    if not KICKMIX_AVAILABLE:
        return {"kickmix_available": False}

    t0 = time.perf_counter()
    spec = circuit.spec
    km_circ = circuit_ir_to_kickmix(circuit)
    buf = io.BytesIO()
    km_circ.to_file(buf, format="kmb")
    kmb_bytes = buf.getvalue()
    kmb_sha256 = hashlib.sha256(kmb_bytes).hexdigest()

    if x_values is None:
        xs = np.arange(spec.x_min, spec.x_max + 1, dtype=np.uint64)
        exhaustive = True
    else:
        xs = np.asarray(x_values, dtype=np.uint64)
        exhaustive = len(xs) == (spec.x_max - spec.x_min + 1)

    num_qubits = km_circ.num_qubits
    x_reg_ids = circuit.registers["x"]
    scratch_ids = [km.q(q) for q in range(num_qubits) if q not in set(x_reg_ids)]

    total_shots = len(xs) * shots_per_x
    batch_shots = batch_inputs * shots_per_x
    # Round batch_shots to multiple of 64 for SIMD alignment
    batch_shots = max(64, ((batch_shots + 63) // 64) * 64)
    eff_batch_inputs = max(1, batch_shots // shots_per_x)
    sim = km.Simulator(batch_size=eff_batch_inputs * shots_per_x)
    sim.use_same_registers_as(km_circ)

    failed_shots = 0
    max_rel_err = 0.0
    max_err_over_tol = 0.0
    min_margin_turns = float("inf")
    worst_x = int(xs[0])

    # Pre-query operation statistics
    stats = km_circ.operation_statistics()
    q_x_objs = [km.q(q) for q in x_reg_ids]

    for start in range(0, len(xs), eff_batch_inputs):
        chunk = xs[start : start + eff_batch_inputs]
        n_c = len(chunk)
        # Repeat each input `shots_per_x` times across the SIMD batch
        x_rep = np.repeat(chunk, shots_per_x)
        n_rep = len(x_rep)
        if n_rep < sim.batch_size:
            x_pad = np.empty(sim.batch_size, dtype=np.uint64)
            x_pad[:n_rep] = x_rep
            x_pad[n_rep:] = chunk[0]
        else:
            x_pad = x_rep

        # Reset simulator qubits/phase across all shots and write x
        zeros_1d = np.zeros(sim.batch_size, dtype=np.bool_)
        for q in range(num_qubits):
            sim.write_across_shots(km.q(q), zeros_1d)
        for shot_i in range(sim.batch_size):
            sim.write_shot_phase(shot_i, 0)
        for bit_idx, qobj in enumerate(q_x_objs):
            bit_vals = ((x_pad >> np.uint64(bit_idx)) & np.uint64(1)).astype(np.bool_)
            sim.write_across_shots(qobj, bit_vals)

        # Execute full circuit in C++20 SIMD
        sim.do(km_circ)

        # Check input restoration on active shots
        for bit_idx, qobj in enumerate(q_x_objs):
            expected = ((x_pad[:n_rep] >> np.uint64(bit_idx)) & np.uint64(1)).astype(np.bool_)
            got = np.asarray(sim.read_across_shots(qobj), dtype=np.bool_)[:n_rep]
            if not np.array_equal(got, expected):
                failed_shots += int(np.count_nonzero(got != expected))

        # Check all scratch qubits are cleanly |0>
        for sq in scratch_ids:
            got_s = np.asarray(sim.read_across_shots(sq), dtype=np.bool_)[:n_rep]
            if got_s.any():
                failed_shots += int(np.count_nonzero(got_s))

        # Check tracked phases (read_shot_phase returns phase in HALF turns!)
        for idx_in_chunk in range(n_c):
            xv = int(chunk[idx_in_chunk])
            inv_s = spec.beta / math.sqrt(xv)
            target_turns = inv_s % 1.0
            tol = spec.tol_turns(xv)
            base_s = idx_in_chunk * shots_per_x
            # Check all shots_per_x shots (if any HMR/R failed, phase flips by 0.5 turns!)
            for sh in range(shots_per_x):
                ph_half = float(sim.read_shot_phase(base_s + sh))
                ph_turns = (0.5 * ph_half) % 1.0
                d = abs(((ph_turns - target_turns + 0.5) % 1.0) - 0.5)
                if d > tol:
                    failed_shots += 1
                rel = d / inv_s
                if rel > max_rel_err:
                    max_rel_err = rel
                    worst_x = xv
                eot = d / tol
                if eot > max_err_over_tol:
                    max_err_over_tol = eot
                margin = tol - d
                if margin < min_margin_turns:
                    min_margin_turns = margin

    elapsed = time.perf_counter() - t0
    return {
        "kickmix_available": True,
        "kmb_sha256": kmb_sha256,
        "kmb_size_bytes": len(kmb_bytes),
        "num_qubits": int(km_circ.num_qubits),
        "num_bits": int(km_circ.num_bits),
        "reaction_depth": int(km_circ.reaction_depth()),
        "km_stats": str(stats),
        "num_inputs_tested": int(len(xs)),
        "shots_per_x": int(shots_per_x),
        "total_shots": int(total_shots),
        "exhaustive": exhaustive,
        "failed_shots": int(failed_shots),
        "passed": failed_shots == 0 and max_err_over_tol <= 1.0,
        "max_rel_err": max_rel_err,
        "max_err_over_tol": max_err_over_tol,
        "min_margin_turns": min_margin_turns,
        "worst_x": worst_x,
        "elapsed_sec": round(elapsed, 4),
    }


def inspect_kaggle_data_dir(data_dir: str | Path = "data") -> Dict[str, Any]:
    """Detect official Kaggle VQCC assets (`verifiers/` & `sample_submission/invsqrt.kmb`) in `data/`."""
    root = Path(data_dir)
    verifier_candidates = [
        root / "verifiers" / "verify_submission_invsqrt.py",
        root / "verify_submission_invsqrt.py",
    ]
    sample_candidates = [
        root / "sample_submission" / "invsqrt.kmb",
        root / "invsqrt.kmb",
    ]
    verifier_path = next((p for p in verifier_candidates if p.exists()), None)
    sample_path = next((p for p in sample_candidates if p.exists()), None)

    status: Dict[str, Any] = {
        "data_dir": str(root.resolve()),
        "data_dir_exists": root.exists(),
        "verifier_found": verifier_path is not None,
        "verifier_path": str(verifier_path) if verifier_path else None,
        "sample_kmb_found": sample_path is not None,
        "sample_kmb_path": str(sample_path) if sample_path else None,
        "kickmix_available": KICKMIX_AVAILABLE,
        "ready_for_official_kaggle_scoring": verifier_path is not None and KICKMIX_AVAILABLE,
    }
    if sample_path is not None and KICKMIX_AVAILABLE:
        km_sample = km.Circuit.from_file(str(sample_path), format="kmb")
        status["sample_kmb_info"] = {
            "num_qubits": int(km_sample.num_qubits),
            "reaction_depth": int(km_sample.reaction_depth()),
            "sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        }
    return status


def run_official_kaggle_verifier(
    circuit: CircuitIR,
    data_dir: str | Path = "data",
    out_kmb_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Drop-in bridge to run official Kaggle `verifiers/verify_submission_invsqrt.py` when available."""
    status = inspect_kaggle_data_dir(data_dir)
    if not status["verifier_found"]:
        return {
            "status": "awaiting_kaggle_data",
            "message": (
                f"Official Kaggle verifier not yet found under {status['data_dir']}. "
                "Download the competition zip into data/ so data/verifiers/verify_submission_invsqrt.py "
                "and data/sample_submission/invsqrt.kmb exist, then re-run."
            ),
            "inspection": status,
        }

    kmb_path = Path(out_kmb_path) if out_kmb_path else Path("results/circuits") / f"{circuit.name}.kmb"
    exported_path, sha256 = export_kmb(circuit, kmb_path)

    # Dynamically load official verifier module
    vpath = Path(status["verifier_path"])
    spec_mod = importlib.util.spec_from_file_location("official_verify_invsqrt", str(vpath))
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    # Invoke standard official entrypoint if present
    result: Dict[str, Any] = {
        "status": "loaded_official_verifier",
        "verifier_path": str(vpath),
        "exported_kmb": str(exported_path),
        "kmb_sha256": sha256,
        "available_symbols": [a for a in dir(mod) if not a.startswith("_")],
    }
    if hasattr(mod, "verify_submission"):
        result["official_result"] = mod.verify_submission(str(exported_path))
    elif hasattr(mod, "verify_circuit") and KICKMIX_AVAILABLE:
        km_c = km.Circuit.from_file(str(exported_path), format="kmb")
        prob_cls = getattr(mod, "ProblemSpecInvSqrt", None)
        if prob_cls is not None and hasattr(prob_cls, "for_n_p"):
            result["official_result"] = mod.verify_circuit(km_c, prob_cls.for_n_p(circuit.spec.n_p))
    return result
