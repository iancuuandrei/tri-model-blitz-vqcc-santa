"""
Independent Zero-Trust Verifier for Verifiable Quantum Circuit Compilation (VQCC).

Author: Agent D3 (Antigravity / Gemini Neon)
Dependencies: Python 3.13 standard library + NumPy only.

Supports:
  1. Standard gate-list JSON circuits (X, CNOT/CX, CCX, AND, AND_DAG, T, TDG,
     RZ, PHASE, Z_POW, Z, S, SDG, CZ, CCZ, SWAP, CSWAP, NEG, HMR, R,
     ALLOC, FREE, plus classical bit ops & conditional execution).
  2. Native kickmix v2 text (.kmx) circuits.

Zero-Trust Security Guarantees:
  - Completely ignores self-reported costs/qubit counts in input metadata (and
    flags tampering if self-reported metrics understate independently verified counts).
  - Independently tracks qubit liveness on every gate: rejects unallocated use,
    use-after-free, double-allocation, freeing input qubits, non-disjoint targets,
    and end-of-circuit qubit leaks.
  - Verifies FREE (and end-of-circuit scratch in flat mode) sees |0> on EVERY
    tested input trajectory, catching dirty ancillas and broken uncomputation.
  - Enforces AND clean-target precondition (tgt == |0>) and AND_DAG exact
    uncomputation precondition (tgt == c1 & c2) PLUS stochastic HMR+CZ kickback.
  - Inspects actual numerical angles of every PHASE/RZ/Z_POW gate so hidden T
    gates (e.g. PHASE(pi/4), RZ(pi/4)) or non-Clifford rotations can NEVER bypass
    T-count / Kliuchnikov synthesis pricing.
  - Verifies exact input register restoration and signed 1/sqrt(x) phase accuracy
    using exact integer square-root arithmetic (math.isqrt) in 64-bit fixed point.
  - Produces deterministic SHA-256 verification receipts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Canonical Problem Specs
# ---------------------------------------------------------------------------

TWO_PI = 2.0 * math.pi
MASK64 = (1 << 64) - 1
HALF_TURN_U64 = np.uint64(1 << 63)
QUARTER_TURN_U64 = np.uint64(1 << 62)
THREE_QUARTER_TURN_U64 = np.uint64(3 << 62)
EIGHTH_TURN_U64 = np.uint64(1 << 61)
SEVEN_EIGHTH_TURN_U64 = np.uint64(7 << 61)
DEFAULT_REL_TOL = 2.0**-24  # Exact VQCC Benchmark I relative tolerance (~5.96e-8)

# Official arXiv:2610.23832v2 / arXiv:2612.20052v1 reference scores
INVSQRT_REFERENCE_SCORES = {
    10: 2_076_774.0,
    6: 1_629_315.0,
}

# Canonical gate alias mapping
OP_ALIASES: dict[str, str] = {
    "X": "X",
    "NOT": "X",
    "CNOT": "CNOT",
    "CX": "CNOT",
    "CCX": "CCX",
    "TOFFOLI": "CCX",
    "CCNOT": "CCX",
    "AND": "AND",
    "INIT_AND": "AND",
    "AND_DAG": "AND_DAG",
    "DEL_AND": "AND_DAG",
    "UNCOMPUTE_AND": "AND_DAG",
    "T": "T",
    "TDG": "TDG",
    "T_DAG": "TDG",
    "TDAG": "TDG",
    "S": "S",
    "SDG": "SDG",
    "S_DAG": "SDG",
    "SDAG": "SDG",
    "Z": "Z",
    "CZ": "CZ",
    "CCZ": "CCZ",
    "SWAP": "SWAP",
    "CSWAP": "CSWAP",
    "FREDKIN": "CSWAP",
    "RZ": "RZ",
    "PHASE": "PHASE",
    "P": "PHASE",
    "R1": "PHASE",
    "Z_POW": "Z_POW",
    "NEG": "NEG",
    "HMR": "HMR",
    "R": "R",
    "RESET": "R",
    "ALLOC": "ALLOC",
    "FREE": "FREE",
    "BIT_INVERT": "BIT_INVERT",
    "BIT_STORE0": "BIT_STORE0",
    "BIT_STORE1": "BIT_STORE1",
    "PUSH_CONDITION": "PUSH_CONDITION",
    "POP_CONDITION": "POP_CONDITION",
}

EXPECTED_QUBIT_ARITY: dict[str, int] = {
    "X": 1,
    "CNOT": 2,
    "CCX": 3,
    "AND": 3,
    "AND_DAG": 3,
    "T": 1,
    "TDG": 1,
    "S": 1,
    "SDG": 1,
    "Z": 1,
    "CZ": 2,
    "CCZ": 3,
    "SWAP": 2,
    "CSWAP": 3,
    "RZ": 1,
    "PHASE": 1,
    "Z_POW": 1,
    "NEG": 0,
    "HMR": 1,
    "R": 1,
    "ALLOC": 1,
    "FREE": 1,
    "BIT_INVERT": 0,
    "BIT_STORE0": 0,
    "BIT_STORE1": 0,
    "PUSH_CONDITION": 0,
    "POP_CONDITION": 0,
}

PROBABILISTIC_OPS = frozenset({"AND_DAG", "HMR", "R"})


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate:
    """Canonical representation of a single verifiable circuit instruction."""

    op: str
    qubits: tuple[int, ...] = ()
    # For PHASE / RZ / Z_POW:
    #   rel_turns is the relative phase |1> vs |0> in full turns [0, 1).
    #   global_turns is the phase applied to |0> in full turns [0, 1) (nonzero for RZ).
    rel_turns: float = 0.0
    rel_turns_u64: int = 0
    global_turns_u64: int = 0
    target_bit: int | None = None
    cond_bit: int | None = None
    raw_index: int = -1


@dataclass
class CircuitSpec:
    """Parsed circuit plus declared input register metadata."""

    name: str
    gates: list[Gate]
    input_qubits: tuple[int, ...]
    n_p: int | None = None
    beta: float = 1.0
    max_x: int | None = None
    num_qubits_declared: int | None = None
    source_format: str = "json"
    source_path: str | None = None
    raw_bytes: bytes = b""
    claimed_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationViolation:
    """Structured failure record for zero-trust auditing."""

    code: str
    message: str
    gate_index: int | None = None
    qubit: int | None = None
    witness_x: int | None = None


@dataclass
class CostReport:
    """Independently recounted resource & VQCC cost metrics."""

    Q_peak: int
    Q_input: int
    Q_ancilla_peak: int
    N_gates_total: int
    N_Toffoli: int
    N_CCX: int
    N_AND: int
    N_AND_DAG: int
    N_CCZ: int
    N_CSWAP: int
    N_T_direct: int
    N_rot_nonclifford: int
    N_T_synth: float
    N_T: float  # N_T_direct + N_T_synth
    T_equiv: float  # N_Toffoli + N_T / 4.0
    C_fusion: float  # Q_peak * (N_Toffoli + N_T / 4.0)
    C_fusion_direct_only: float  # Q_peak * (N_Toffoli + N_T_direct / 4.0)
    synthesis_eps: float | None = None
    synthesis_T_per_rot: float | None = None
    metadata_tampering_warnings: list[str] = field(default_factory=list)


@dataclass
class AccuracyReport:
    """Phase accuracy & register preservation diagnostics."""

    n_p: int | None
    beta: float
    rel_tol: float
    domain_min: int
    domain_max: int
    coverage_mode: str
    num_inputs_tested: int
    shots_per_x: int
    max_abs_err_turns: float
    max_rel_err: float
    worst_err_to_tol_ratio: float
    min_margin_turns: float
    worst_x: int | None
    input_restored: bool
    all_ancillas_clean: bool


@dataclass
class VerificationResult:
    """Full zero-trust verification outcome and cryptographic receipt."""

    valid: bool
    circuit_name: str
    source_path: str | None
    circuit_sha256: str
    receipt_sha256: str
    violations: list[VerificationViolation]
    cost: CostReport
    accuracy: AccuracyReport | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Exact Math Helpers
# ---------------------------------------------------------------------------


def invsqrt_domain_max(n_p: int) -> int:
    """Exact ProblemSpecInvSqrt.for_n_p(n_p) upper bound: 3 * (2^n_p - 2)^2."""
    if n_p < 2:
        # For tiny synthetic unit-test circuits (n_p=1), use full nonzero register
        return (1 << (2 * n_p + 2)) - 1
    return 3 * ((1 << n_p) - 2) ** 2


def invsqrt_input_width(n_p: int) -> int:
    """Exact register width: 2 * n_p + 2."""
    return 2 * n_p + 2


def turns_to_u64(turns: float | Decimal) -> tuple[float, int]:
    """
    Convert phase in full turns to normalized (float_in_[0,1), uint64_fixed_point).
    Uses exact Decimal scaling when Decimal is supplied (e.g. from .kmx Z_POW).
    """
    if isinstance(turns, Decimal):
        with localcontext() as ctx:
            ctx.prec = 50
            mod_turns = turns % Decimal(1)
            if mod_turns < 0:
                mod_turns += Decimal(1)
            scaled = (mod_turns * Decimal(1 << 64)).to_integral_value()
        u64 = int(scaled) & MASK64
        return float(mod_turns), u64

    val = float(turns)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite phase turns: {turns}")
    mod_val = val % 1.0
    if mod_val >= 1.0:
        mod_val = 0.0
    u64 = int(round(mod_val * float(1 << 64))) & MASK64
    return mod_val, u64


def classify_relative_turns(rel_turns: float, tol: float = 1e-12) -> str:
    """
    Classify a single-qubit Z-axis relative phase (in full turns) for cost accounting:
      - 'clifford': multiple of 1/4 turn (I, S, Z, Sdg) -> 0 T
      - 'T':        odd multiple of 1/8 turn (T, ST, ZT, SdgT) -> 1 T
      - 'non_clifford_rot': finer rotation -> analytic Kliuchnikov synthesis T cost
    """
    t = rel_turns % 1.0
    scaled8 = t * 8.0
    nearest = round(scaled8)
    if abs(scaled8 - nearest) <= tol * 8.0:
        k = nearest % 8
        if k % 2 == 0:
            return "clifford"
        return "T"
    return "non_clifford_rot"


def exact_invsqrt_target_u64(xs: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """
    Exact 64-bit fixed-point target phase theta(x) = (beta / sqrt(x)) mod 1
    in uint64 units of 2^-64 turns, using exact integer square root math.isqrt:
      floor(2^65 * beta / sqrt(x)) = isqrt(floor(2^130 * beta^2 / x))
    Matches arXiv:2610.23832v2 Section 3.1.3.
    """
    frac = Fraction(str(beta))
    num = (frac.numerator * frac.numerator) << 130
    den = frac.denominator * frac.denominator
    sign_neg = frac.numerator < 0

    isqrt = math.isqrt
    out = np.empty(len(xs), dtype=np.uint64)
    if den == 1:
        for i, xv in enumerate(xs.tolist()):
            val65 = isqrt(num // xv)
            u64 = ((val65 + 1) >> 1) & MASK64
            if sign_neg:
                u64 = (-u64) & MASK64
            out[i] = u64
    else:
        for i, xv in enumerate(xs.tolist()):
            val65 = isqrt(num // (den * xv))
            u64 = ((val65 + 1) >> 1) & MASK64
            if sign_neg:
                u64 = (-u64) & MASK64
            out[i] = u64
    return out


def kliuchnikov_t_per_rot(eps: float) -> float:
    """Mixed fallback synthesis T-count per rotation: 0.56 * log2(1/eps) + 5.3."""
    if eps <= 0.0 or not math.isfinite(eps):
        return float("inf")
    return 0.56 * math.log2(1.0 / eps) + 5.3


# ---------------------------------------------------------------------------
# Circuit Loaders (JSON + .kmx)
# ---------------------------------------------------------------------------


def _parse_qubits_field(raw: dict[str, Any]) -> list[int]:
    """Normalize diverse JSON qubit target representations into an ordered list."""
    for key in ("qubits", "targets", "wires", "q"):
        if key in raw and raw[key] is not None:
            val = raw[key]
            if isinstance(val, int):
                return [val]
            return [int(v) for v in val]

    # Control(s) + target form (e.g. {"op": "CNOT", "control": 0, "target": 1})
    qs: list[int] = []
    if "controls" in raw and raw["controls"] is not None:
        qs.extend(int(c) for c in raw["controls"])
    elif "control" in raw and raw["control"] is not None:
        qs.append(int(raw["control"]))
    if "target" in raw and raw["target"] is not None:
        if isinstance(raw["target"], list):
            qs.extend(int(t) for t in raw["target"])
        else:
            qs.append(int(raw["target"]))
    if "qubit" in raw and raw["qubit"] is not None:
        qs.append(int(raw["qubit"]))
    return qs


def _extract_angle_turns(op: str, raw: dict[str, Any]) -> tuple[float, int, int]:
    """
    Extract (rel_turns_float, rel_turns_u64, global_turns_u64) for PHASE/RZ/Z_POW.
    """
    # Relative turns specification
    turns_val: float | Decimal | None = None
    if "turns" in raw and raw["turns"] is not None:
        v = raw["turns"]
        turns_val = Decimal(v) if isinstance(v, str) else float(v)
    elif "exponent" in raw and raw["exponent"] is not None:
        v = raw["exponent"]
        turns_val = (Decimal(v) / Decimal(2)) if isinstance(v, str) else (float(v) / 2.0)
    elif "z_pow" in raw and raw["z_pow"] is not None:
        v = raw["z_pow"]
        turns_val = (Decimal(v) / Decimal(2)) if isinstance(v, str) else (float(v) / 2.0)
    elif "t" in raw and raw["t"] is not None and op == "Z_POW":
        v = raw["t"]
        turns_val = (Decimal(v) / Decimal(2)) if isinstance(v, str) else (float(v) / 2.0)
    else:
        for key in ("angle", "angle_rad", "theta", "phi", "phase", "phase_rad"):
            if key in raw and raw[key] is not None:
                rad = float(raw[key])
                turns_val = rad / TWO_PI
                break

    if turns_val is None:
        raise ValueError(f"Gate {op} is missing angle/turns/exponent field: {raw}")

    rel_f, rel_u64 = turns_to_u64(turns_val)
    if op == "RZ":
        # RZ(theta) = diag(exp(-i theta/2), exp(+i theta/2))
        #           = exp(-i theta/2) * diag(1, exp(+i theta))
        # Relative phase between |1> and |0> is theta/(2*pi) turns = rel_turns.
        # Global phase on |0> is -rel_turns / 2 turns.
        if isinstance(turns_val, Decimal):
            _, g_u64 = turns_to_u64(-turns_val / Decimal(2))
        else:
            _, g_u64 = turns_to_u64(-float(turns_val) / 2.0)
        return rel_f, rel_u64, g_u64

    return rel_f, rel_u64, 0


def parse_circuit_dict(
    data: dict[str, Any],
    *,
    source_path: str | None = None,
    raw_bytes: bytes | None = None,
) -> CircuitSpec:
    """Parse a gate-list JSON dict into a canonical CircuitSpec."""
    if raw_bytes is None:
        raw_bytes = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")

    # Locate gate list
    raw_gates: list[Any] | None = None
    for key in ("gates", "operations", "ops", "instructions", "circuit"):
        if key in data and isinstance(data[key], list):
            raw_gates = data[key]
            break
    if raw_gates is None:
        raise ValueError("JSON object does not contain a gate list ('gates'/'operations'/'ops').")

    name = str(data.get("name") or (Path(source_path).stem if source_path else "unnamed_circuit"))
    n_p = int(data["n_p"]) if data.get("n_p") is not None else None
    beta = float(data.get("beta", 1.0))
    max_x = int(data["max_x"]) if data.get("max_x") is not None else None

    # Determine input register qubits
    input_qubits: tuple[int, ...]
    if "input_qubits" in data and data["input_qubits"] is not None:
        input_qubits = tuple(int(q) for q in data["input_qubits"])
    elif isinstance(data.get("registers"), dict) and "x" in data["registers"]:
        input_qubits = tuple(int(q) for q in data["registers"]["x"])
    elif any(k in data and data[k] is not None for k in ("num_input_qubits", "n_input", "input_width")):
        w = int(
            next(
                data[k]
                for k in ("num_input_qubits", "n_input", "input_width")
                if k in data and data[k] is not None
            )
        )
        input_qubits = tuple(range(w))
    elif n_p is not None:
        input_qubits = tuple(range(invsqrt_input_width(n_p)))
    else:
        raise ValueError(
            "Circuit JSON must specify 'input_qubits', 'registers.x', 'num_input_qubits', or 'n_p'."
        )

    num_qubits_declared = None
    for k in ("num_qubits", "n_qubits", "total_qubits"):
        if k in data and data[k] is not None:
            num_qubits_declared = int(data[k])
            break

    # Capture any self-reported claims ONLY for tamper-detection warnings (never trusted!)
    claimed_metrics: dict[str, Any] = {}
    for k in (
        "reported_qubits",
        "reported_toffoli",
        "reported_toffolis",
        "reported_t",
        "reported_t_gates",
        "reported_cost",
        "claimed_cost",
        "metrics",
        "stats",
    ):
        if k in data and data[k] is not None:
            claimed_metrics[k] = data[k]

    gates: list[Gate] = []
    for idx, entry in enumerate(raw_gates):
        if isinstance(entry, (list, tuple)):
            if not entry:
                raise ValueError(f"Empty gate tuple at index {idx}")
            raw_op = str(entry[0]).strip().upper()
            op = OP_ALIASES.get(raw_op, raw_op)
            if op in ("PHASE", "RZ", "Z_POW"):
                if len(entry) < 3:
                    raise ValueError(f"Compact gate {entry} at {idx} missing angle")
                qlist = [int(entry[1])]
                if op == "Z_POW":
                    rel_f, rel_u64, g_u64 = _extract_angle_turns(op, {"exponent": entry[2]})
                else:
                    rel_f, rel_u64, g_u64 = _extract_angle_turns(op, {"angle": entry[2]})
                gates.append(
                    Gate(
                        op=op,
                        qubits=tuple(qlist),
                        rel_turns=rel_f,
                        rel_turns_u64=rel_u64,
                        global_turns_u64=g_u64,
                        raw_index=idx,
                    )
                )
            else:
                qlist = [int(q) for q in entry[1:]]
                gates.append(Gate(op=op, qubits=tuple(qlist), raw_index=idx))
            continue

        if not isinstance(entry, dict):
            raise ValueError(f"Unsupported gate entry type at index {idx}: {type(entry)}")

        raw_op_val = None
        for key in ("op", "gate", "name", "type"):
            if key in entry and entry[key] is not None:
                raw_op_val = str(entry[key]).strip().upper()
                break
        if not raw_op_val:
            raise ValueError(f"Gate at index {idx} missing 'op'/'gate' field: {entry}")

        op = OP_ALIASES.get(raw_op_val, raw_op_val)
        qlist = _parse_qubits_field(entry)
        cond_bit = None
        for ck in ("if", "cond", "condition", "cond_bit"):
            if ck in entry and entry[ck] is not None:
                cond_bit = int(entry[ck])
                break
        target_bit = None
        for bk in ("bit", "target_bit", "cbit", "out_bit"):
            if bk in entry and entry[bk] is not None:
                target_bit = int(entry[bk])
                break

        rel_f, rel_u64, g_u64 = 0.0, 0, 0
        if op in ("PHASE", "RZ", "Z_POW"):
            rel_f, rel_u64, g_u64 = _extract_angle_turns(op, entry)

        gates.append(
            Gate(
                op=op,
                qubits=tuple(qlist),
                rel_turns=rel_f,
                rel_turns_u64=rel_u64,
                global_turns_u64=g_u64,
                target_bit=target_bit,
                cond_bit=cond_bit,
                raw_index=idx,
            )
        )

    return CircuitSpec(
        name=name,
        gates=gates,
        input_qubits=input_qubits,
        n_p=n_p,
        beta=beta,
        max_x=max_x,
        num_qubits_declared=num_qubits_declared,
        source_format="json",
        source_path=source_path,
        raw_bytes=raw_bytes,
        claimed_metrics=claimed_metrics,
    )


_KMX_QUOTED_RE = re.compile(r'"([^"#\n\r]*)"')


def parse_kmx_text(
    text: str,
    *,
    name: str = "kmx_circuit",
    source_path: str | None = None,
    raw_bytes: bytes | None = None,
    n_p: int | None = None,
    beta: float = 1.0,
) -> CircuitSpec:
    """Parse an official kickmix v2 text (.kmx) file into a CircuitSpec."""
    if raw_bytes is None:
        raw_bytes = text.encode("utf-8")

    gates: list[Gate] = []
    reg_qubits: dict[int, list[int]] = {}
    reg_names: dict[int, str] = {}
    max_q = -1

    for line_no, raw_line in enumerate(text.splitlines()):
        # Strip comment (# is disallowed inside quotes by .kmx spec)
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        # Extract optional quoted string
        quoted: str | None = None
        m_q = _KMX_QUOTED_RE.search(line)
        if m_q:
            quoted = m_q.group(1)
            line = (line[: m_q.start()] + " " + line[m_q.end() :]).strip()

        tokens = line.split()
        if not tokens:
            continue
        raw_op = tokens[0].upper()
        rest = tokens[1:]

        if raw_op == "INFO_TAG" or raw_op == "DEBUG_PRINT":
            continue
        if raw_op == "REGISTER":
            rid = int(rest[0][1:])
            reg_qubits.setdefault(rid, [])
            if quoted is not None:
                reg_names[rid] = quoted
            continue
        if raw_op == "APPEND_TO_REGISTER":
            target_tok, reg_tok = rest[0], rest[1]
            rid = int(reg_tok[1:])
            reg_qubits.setdefault(rid, [])
            if target_tok.startswith("q"):
                qid = int(target_tok[1:])
                reg_qubits[rid].append(qid)
                if qid > max_q:
                    max_q = qid
            continue

        op = OP_ALIASES.get(raw_op, raw_op)
        cond_bit: int | None = None
        if "if" in rest:
            if_idx = rest.index("if")
            cond_tok = rest[if_idx + 1]
            if not cond_tok.startswith("b"):
                raise ValueError(f"Line {line_no + 1}: expected bit id after 'if', got {cond_tok}")
            cond_bit = int(cond_tok[1:])
            arg_tokens = rest[:if_idx]
        else:
            arg_tokens = rest

        qlist: list[int] = []
        target_bit: int | None = None
        rel_f, rel_u64, g_u64 = 0.0, 0, 0

        if op == "Z_POW":
            if len(arg_tokens) != 2 or not arg_tokens[0].startswith("q"):
                raise ValueError(f"Line {line_no + 1}: invalid Z_POW arguments {arg_tokens}")
            qid = int(arg_tokens[0][1:])
            qlist.append(qid)
            max_q = max(max_q, qid)
            try:
                exp_dec = Decimal(arg_tokens[1])
            except InvalidOperation as exc:
                raise ValueError(f"Line {line_no + 1}: invalid Z_POW exponent {arg_tokens[1]}") from exc
            rel_f, rel_u64 = turns_to_u64(exp_dec / Decimal(2))
        else:
            for tok in arg_tokens:
                if tok.startswith("q"):
                    qid = int(tok[1:])
                    qlist.append(qid)
                    max_q = max(max_q, qid)
                elif tok.startswith("b"):
                    target_bit = int(tok[1:])
                else:
                    raise ValueError(f"Line {line_no + 1}: unexpected token '{tok}'")

        gates.append(
            Gate(
                op=op,
                qubits=tuple(qlist),
                rel_turns=rel_f,
                rel_turns_u64=rel_u64,
                global_turns_u64=g_u64,
                target_bit=target_bit,
                cond_bit=cond_bit,
                raw_index=len(gates),
            )
        )

    # Identify input register "x" (or r0 fallback)
    x_qubits: tuple[int, ...] | None = None
    for rid, rname in reg_names.items():
        if rname == "x":
            x_qubits = tuple(reg_qubits.get(rid, []))
            break
    if x_qubits is None and 0 in reg_qubits and reg_qubits[0]:
        x_qubits = tuple(reg_qubits[0])
    if x_qubits is None:
        if n_p is not None:
            x_qubits = tuple(range(invsqrt_input_width(n_p)))
        else:
            raise ValueError("KMX file declares no named register 'x' (or r0) and no n_p provided.")

    if n_p is None and len(x_qubits) >= 4 and len(x_qubits) % 2 == 0:
        n_p = (len(x_qubits) - 2) // 2

    return CircuitSpec(
        name=name,
        gates=gates,
        input_qubits=x_qubits,
        n_p=n_p,
        beta=beta,
        num_qubits_declared=max_q + 1 if max_q >= 0 else len(x_qubits),
        source_format="kmx",
        source_path=source_path,
        raw_bytes=raw_bytes,
    )


def load_circuit_file(path: str | Path) -> CircuitSpec:
    """Load a circuit from a .json or .kmx file."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    suffix = p.suffix.lower()
    if suffix == ".kmx":
        return parse_kmx_text(
            raw_bytes.decode("utf-8"),
            name=p.stem,
            source_path=str(p.resolve()),
            raw_bytes=raw_bytes,
        )
    if suffix == ".json":
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}")
        return parse_circuit_dict(data, source_path=str(p.resolve()), raw_bytes=raw_bytes)
    raise ValueError(f"Unsupported circuit file extension '{suffix}' for {p}")


# ---------------------------------------------------------------------------
# Static Liveness, Structural & Cost Audit (Zero-Trust)
# ---------------------------------------------------------------------------


def _audit_structure_and_count_gates(
    spec: CircuitSpec,
) -> tuple[list[VerificationViolation], bool, dict[str, int], int]:
    """
    Independently verify gate arities, supported opcodes, disjoint targets,
    explicit ALLOC/FREE liveness, and count raw gates.

    Returns:
      (violations, explicit_lifecycle_mode, counts_dict, q_peak)
    """
    violations: list[VerificationViolation] = []
    input_set = set(spec.input_qubits)

    if len(input_set) != len(spec.input_qubits):
        violations.append(
            VerificationViolation(
                code="DUPLICATE_INPUT_QUBITS",
                message="Input register contains duplicate qubit indices.",
            )
        )
    if any(q < 0 for q in spec.input_qubits):
        violations.append(
            VerificationViolation(
                code="NEGATIVE_QUBIT_ID",
                message="Input register contains negative qubit index.",
            )
        )

    explicit_mode = any(g.op in ("ALLOC", "FREE") for g in spec.gates)
    live_qubits: set[int] = set(input_set)
    touched_qubits: set[int] = set(input_set)
    max_qubit_id = max(input_set) if input_set else -1
    q_peak = len(live_qubits)

    counts = {
        "N_gates_total": len(spec.gates),
        "N_CCX": 0,
        "N_AND": 0,
        "N_AND_DAG": 0,
        "N_CCZ": 0,
        "N_CSWAP": 0,
        "N_T_direct": 0,
        "N_rot_nonclifford": 0,
    }

    for idx, g in enumerate(spec.gates):
        if g.op not in EXPECTED_QUBIT_ARITY:
            violations.append(
                VerificationViolation(
                    code="UNSUPPORTED_GATE",
                    message=f"Unsupported/unrecognized gate '{g.op}' at index {idx}.",
                    gate_index=idx,
                )
            )
            continue

        expected_arity = EXPECTED_QUBIT_ARITY[g.op]
        if len(g.qubits) != expected_arity:
            violations.append(
                VerificationViolation(
                    code="INVALID_ARITY",
                    message=(
                        f"Gate {g.op} at index {idx} expects {expected_arity} qubit(s), "
                        f"got {len(g.qubits)}: {g.qubits}."
                    ),
                    gate_index=idx,
                )
            )
            continue

        if any(q < 0 for q in g.qubits):
            violations.append(
                VerificationViolation(
                    code="NEGATIVE_QUBIT_ID",
                    message=f"Gate {g.op} at index {idx} references negative qubit id: {g.qubits}.",
                    gate_index=idx,
                )
            )
            continue

        if len(set(g.qubits)) != len(g.qubits):
            violations.append(
                VerificationViolation(
                    code="NON_DISJOINT_TARGETS",
                    message=f"Gate {g.op} at index {idx} has duplicate qubit operands: {g.qubits}.",
                    gate_index=idx,
                )
            )
            continue

        for q in g.qubits:
            touched_qubits.add(q)
            if q > max_qubit_id:
                max_qubit_id = q

        # Lifecycle tracking
        if g.op == "ALLOC":
            q = g.qubits[0]
            if q in input_set:
                violations.append(
                    VerificationViolation(
                        code="ALLOC_INPUT_QUBIT",
                        message=f"ALLOC at index {idx} attempts to allocate input qubit q{q}.",
                        gate_index=idx,
                        qubit=q,
                    )
                )
            elif q in live_qubits:
                violations.append(
                    VerificationViolation(
                        code="DOUBLE_ALLOC",
                        message=f"ALLOC at index {idx} on already-live ancilla q{q}.",
                        gate_index=idx,
                        qubit=q,
                    )
                )
            else:
                live_qubits.add(q)
                if len(live_qubits) > q_peak:
                    q_peak = len(live_qubits)
            continue

        if g.op == "FREE":
            q = g.qubits[0]
            if q in input_set:
                violations.append(
                    VerificationViolation(
                        code="FREE_INPUT_QUBIT",
                        message=f"FREE at index {idx} attempts to free input qubit q{q}.",
                        gate_index=idx,
                        qubit=q,
                    )
                )
            elif q not in live_qubits:
                violations.append(
                    VerificationViolation(
                        code="FREE_UNALLOCATED_QUBIT",
                        message=f"FREE at index {idx} on non-live/unallocated qubit q{q}.",
                        gate_index=idx,
                        qubit=q,
                    )
                )
            else:
                live_qubits.remove(q)
            continue

        # In explicit mode, EVERY referenced qubit MUST currently be live
        if explicit_mode:
            for q in g.qubits:
                if q not in live_qubits:
                    violations.append(
                        VerificationViolation(
                            code="USE_OF_UNALLOCATED_QUBIT",
                            message=(
                                f"Gate {g.op} at index {idx} references unallocated/freed "
                                f"qubit q{q}."
                            ),
                            gate_index=idx,
                            qubit=q,
                        )
                    )

        # Independent zero-trust gate cost counting
        if g.op == "CCX":
            counts["N_CCX"] += 1
        elif g.op == "AND":
            counts["N_AND"] += 1
        elif g.op == "AND_DAG":
            counts["N_AND_DAG"] += 1
        elif g.op == "CCZ":
            counts["N_CCZ"] += 1
        elif g.op == "CSWAP":
            counts["N_CSWAP"] += 1
        elif g.op in ("T", "TDG"):
            counts["N_T_direct"] += 1
        elif g.op in ("PHASE", "RZ", "Z_POW"):
            angle_kind = classify_relative_turns(g.rel_turns)
            if angle_kind == "T":
                counts["N_T_direct"] += 1
            elif angle_kind == "non_clifford_rot":
                counts["N_rot_nonclifford"] += 1

    # End-of-circuit qubit leak check
    if explicit_mode:
        leaked = sorted(live_qubits - input_set)
        if leaked:
            violations.append(
                VerificationViolation(
                    code="QUBIT_LEAK",
                    message=f"Ancilla qubit(s) allocated but never FREE'd: {leaked}.",
                    qubit=leaked[0],
                )
            )
    else:
        # Flat/static circuit (like .kmx): total qubits = max_id + 1 for kmx,
        # or max(len(touched_qubits), declared) for flat JSON.
        if spec.source_format == "kmx":
            q_peak = max_qubit_id + 1 if max_qubit_id >= 0 else 0
        else:
            q_peak = max(len(touched_qubits), spec.num_qubits_declared or 0)

    return violations, explicit_mode, counts, q_peak


# ---------------------------------------------------------------------------
# Bit-Packed 64-Way Vectorized Zero-Trust Simulator
# ---------------------------------------------------------------------------


def _first_nonzero_index(words: np.ndarray) -> int:
    """Return bit index (0-based) of the first set bit in a uint64 word array."""
    nz = np.flatnonzero(words)
    w_idx = int(nz[0])
    w_val = int(words[w_idx])
    lsb = (w_val & -w_val).bit_length() - 1
    return (w_idx << 6) + lsb


def _pack_input_bits(xs: np.ndarray, width: int) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """
    Pack an array of integer inputs xs (length B) into bit-packed uint64 arrays
    per bit position j in [0, width). Also returns valid_mask (uint64 array masking
    unused trailing bits in the final word).
    """
    B = len(xs)
    n_words = (B + 63) >> 6
    valid_mask = np.full(n_words, np.uint64(MASK64), dtype=np.uint64)
    rem = B & 63
    if rem:
        valid_mask[-1] = np.uint64((1 << rem) - 1)

    pad = n_words * 64 - B
    if pad:
        xs_padded = np.concatenate([xs, np.zeros(pad, dtype=xs.dtype)])
    else:
        xs_padded = xs

    xs_2d = xs_padded.reshape(n_words, 64)
    bit_weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))

    packed: dict[int, np.ndarray] = {}
    for j in range(width):
        bits = ((xs_2d >> j) & 1).astype(np.uint64)
        packed[j] = np.sum(bits * bit_weights, axis=1, dtype=np.uint64)
    return packed, valid_mask


def _unpack_words_to_bool(words: np.ndarray, batch_size: int) -> np.ndarray:
    """Unpack bit-packed little-endian uint64 array to a boolean mask of length batch_size."""
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:batch_size].astype(np.bool_, copy=False)


def _simulate_chunk(
    spec: CircuitSpec,
    xs: np.ndarray,
    explicit_mode: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[VerificationViolation]]:
    """
    Execute the circuit on a chunk of inputs xs (one stochastic measurement trajectory
    per input in xs) with full zero-trust invariants checked at EVERY gate.

    Returns:
      (phase_u64, violations)
      where phase_u64[i] is the accumulated phase in uint64 units of 2^-64 turns.
    """
    B = len(xs)
    n_words = (B + 63) >> 6
    width = len(spec.input_qubits)
    packed_in, valid_mask = _pack_input_bits(xs, width)

    state: dict[int, np.ndarray] = {}
    for bit_pos, qid in enumerate(spec.input_qubits):
        state[qid] = packed_in[bit_pos].copy()

    if not explicit_mode:
        # Allocate all non-input qubits referenced in the circuit as clean |0>
        all_qs: set[int] = set(spec.input_qubits)
        for g in spec.gates:
            all_qs.update(g.qubits)
        for qid in all_qs:
            if qid not in state:
                state[qid] = np.zeros(n_words, dtype=np.uint64)

    cbits: dict[int, np.ndarray] = {}
    cond_stack: list[np.ndarray] = []
    stack_mask = valid_mask.copy()

    # Track 180-degree flips in bit-packed uint64 (fast path for Z/CZ/CCZ/NEG/HMR/R)
    # and arbitrary phases in uint64 fixed-point turns (1 turn = 2^64).
    phase_flip_words = np.zeros(n_words, dtype=np.uint64)
    phase_u64 = np.zeros(B, dtype=np.uint64)
    violations: list[VerificationViolation] = []
    u64_max_plus1 = 1 << 64

    def _get_cbit(bid: int) -> np.ndarray:
        arr = cbits.get(bid)
        if arr is None:
            arr = np.zeros(n_words, dtype=np.uint64)
            cbits[bid] = arr
        return arr

    with np.errstate(over="ignore"):
        for idx, g in enumerate(spec.gates):
            op = g.op

            # Control flow ops ignore condition stack per kickmix spec
            if op == "PUSH_CONDITION":
                if g.cond_bit is None:
                    violations.append(
                        VerificationViolation(
                            code="INVALID_CONTROL_FLOW",
                            message=f"PUSH_CONDITION at index {idx} missing condition bit.",
                            gate_index=idx,
                        )
                    )
                    return phase_u64, violations
                cval = _get_cbit(g.cond_bit).copy()
                cond_stack.append(cval)
                stack_mask = stack_mask & cval
                continue
            if op == "POP_CONDITION":
                if cond_stack:
                    cond_stack.pop()
                    stack_mask = valid_mask.copy()
                    for cm in cond_stack:
                        stack_mask &= cm
                continue

            # Lifecycle ops
            if op == "ALLOC":
                q = g.qubits[0]
                state[q] = np.zeros(n_words, dtype=np.uint64)
                continue

            if op == "FREE":
                q = g.qubits[0]
                dirty = state[q] & valid_mask
                if np.any(dirty):
                    bad_i = _first_nonzero_index(dirty)
                    violations.append(
                        VerificationViolation(
                            code="DIRTY_ANCILLA_AT_FREE",
                            message=(
                                f"FREE at gate {idx} on ancilla q{q} saw |1> instead of |0> "
                                f"(first failing witness x={int(xs[bad_i])})."
                            ),
                            gate_index=idx,
                            qubit=q,
                            witness_x=int(xs[bad_i]),
                        )
                    )
                    return phase_u64, violations
                del state[q]
                continue

            # Compute active trajectory mask for this instruction
            if g.cond_bit is not None:
                active = stack_mask & _get_cbit(g.cond_bit)
            else:
                active = stack_mask

            if op == "X":
                state[g.qubits[0]] ^= active
            elif op == "CNOT":
                c, t = g.qubits
                state[t] ^= active & state[c]
            elif op == "SWAP":
                q0, q1 = g.qubits
                diff = active & (state[q0] ^ state[q1])
                state[q0] ^= diff
                state[q1] ^= diff
            elif op == "CCX":
                c1, c2, t = g.qubits
                state[t] ^= active & state[c1] & state[c2]
            elif op == "CSWAP":
                c, q1, q2 = g.qubits
                diff = active & state[c] & (state[q1] ^ state[q2])
                state[q1] ^= diff
                state[q2] ^= diff
            elif op == "AND":
                c1, c2, t = g.qubits
                dirty_t = active & state[t]
                if np.any(dirty_t):
                    bad_i = _first_nonzero_index(dirty_t)
                    violations.append(
                        VerificationViolation(
                            code="DIRTY_TARGET_AT_AND",
                            message=(
                                f"AND (init_and) at gate {idx} requires clean |0> target q{t}, "
                                f"but saw |1> for witness x={int(xs[bad_i])}."
                            ),
                            gate_index=idx,
                            qubit=t,
                            witness_x=int(xs[bad_i]),
                        )
                    )
                    return phase_u64, violations
                state[t] ^= active & state[c1] & state[c2]
            elif op == "AND_DAG":
                c1, c2, t = g.qubits
                expected = state[c1] & state[c2]
                mismatch = active & (state[t] ^ expected)
                if np.any(mismatch):
                    bad_i = _first_nonzero_index(mismatch)
                    violations.append(
                        VerificationViolation(
                            code="AND_DAG_PRECONDITION_VIOLATION",
                            message=(
                                f"AND_DAG (del_and) at gate {idx} on q{t} failed precondition "
                                f"q{t} == (q{c1} & q{c2}) for witness x={int(xs[bad_i])}."
                            ),
                            gate_index=idx,
                            qubit=t,
                            witness_x=int(xs[bad_i]),
                        )
                    )
                    return phase_u64, violations
                # Also physically simulate HMR + classically-controlled CZ fixup
                rand_b = rng.integers(0, u64_max_plus1, size=n_words, dtype=np.uint64) & active
                phase_flip_words ^= rand_b & state[t]
                state[t] &= ~active
                phase_flip_words ^= rand_b & expected
            elif op == "Z":
                phase_flip_words ^= active & state[g.qubits[0]]
            elif op == "CZ":
                q0, q1 = g.qubits
                phase_flip_words ^= active & state[q0] & state[q1]
            elif op == "CCZ":
                q0, q1, q2 = g.qubits
                phase_flip_words ^= active & state[q0] & state[q1] & state[q2]
            elif op == "NEG":
                phase_flip_words ^= active
            elif op == "S":
                mask = _unpack_words_to_bool(active & state[g.qubits[0]], B)
                phase_u64[mask] += QUARTER_TURN_U64
            elif op == "SDG":
                mask = _unpack_words_to_bool(active & state[g.qubits[0]], B)
                phase_u64[mask] += THREE_QUARTER_TURN_U64
            elif op == "T":
                mask = _unpack_words_to_bool(active & state[g.qubits[0]], B)
                phase_u64[mask] += EIGHTH_TURN_U64
            elif op == "TDG":
                mask = _unpack_words_to_bool(active & state[g.qubits[0]], B)
                phase_u64[mask] += SEVEN_EIGHTH_TURN_U64
            elif op in ("PHASE", "Z_POW", "RZ"):
                if g.global_turns_u64 != 0:
                    act_bool = _unpack_words_to_bool(active, B)
                    phase_u64[act_bool] += np.uint64(g.global_turns_u64)
                if g.rel_turns_u64 != 0:
                    mask = _unpack_words_to_bool(active & state[g.qubits[0]], B)
                    phase_u64[mask] += np.uint64(g.rel_turns_u64)
            elif op == "HMR":
                q = g.qubits[0]
                if g.target_bit is None:
                    violations.append(
                        VerificationViolation(
                            code="MISSING_TARGET_BIT",
                            message=f"HMR at gate {idx} missing classical target bit.",
                            gate_index=idx,
                            qubit=q,
                        )
                    )
                    return phase_u64, violations
                rand_b = rng.integers(0, u64_max_plus1, size=n_words, dtype=np.uint64) & active
                cb = _get_cbit(g.target_bit)
                cb[:] = (cb & ~active) | rand_b
                phase_flip_words ^= rand_b & state[q]
                state[q] &= ~active
            elif op == "R":
                # Kickmix R semantics: resetting |1> applies a random sign flip!
                q = g.qubits[0]
                dirty_r = active & state[q]
                if np.any(dirty_r):
                    rand_b = rng.integers(0, u64_max_plus1, size=n_words, dtype=np.uint64) & dirty_r
                    phase_flip_words ^= rand_b
                state[q] &= ~active
            elif op == "BIT_INVERT":
                cb = _get_cbit(g.target_bit if g.target_bit is not None else 0)
                cb[:] ^= active
            elif op == "BIT_STORE0":
                cb = _get_cbit(g.target_bit if g.target_bit is not None else 0)
                cb[:] &= ~active
            elif op == "BIT_STORE1":
                cb = _get_cbit(g.target_bit if g.target_bit is not None else 0)
                cb[:] |= active

        # Fold 180-degree phase flips into uint64 fixed-point turns
        if np.any(phase_flip_words & valid_mask):
            flip_mask = _unpack_words_to_bool(phase_flip_words & valid_mask, B)
            phase_u64[flip_mask] += HALF_TURN_U64

    # Check exact input register restoration
    for bit_pos, qid in enumerate(spec.input_qubits):
        diff = (state[qid] ^ packed_in[bit_pos]) & valid_mask
        if np.any(diff):
            bad_i = _first_nonzero_index(diff)
            violations.append(
                VerificationViolation(
                    code="INPUT_CORRUPTED",
                    message=(
                        f"Input qubit q{qid} (bit {bit_pos} of register x) was not restored "
                        f"at end of circuit for witness x={int(xs[bad_i])}."
                    ),
                    qubit=qid,
                    witness_x=int(xs[bad_i]),
                )
            )
            return phase_u64, violations

    # In flat/static mode, check all non-input scratch qubits end in |0>
    if not explicit_mode:
        input_set = set(spec.input_qubits)
        for qid, arr in sorted(state.items()):
            if qid in input_set:
                continue
            dirty = arr & valid_mask
            if np.any(dirty):
                bad_i = _first_nonzero_index(dirty)
                violations.append(
                    VerificationViolation(
                        code="DIRTY_ANCILLA_AT_END",
                        message=(
                            f"Scratch qubit q{qid} was left in |1> at end of circuit "
                            f"for witness x={int(xs[bad_i])}."
                        ),
                        qubit=qid,
                        witness_x=int(xs[bad_i]),
                    )
                )
                return phase_u64, violations

    return phase_u64, violations


# ---------------------------------------------------------------------------
# Sampling & Full Verification Entry Point
# ---------------------------------------------------------------------------


def _build_test_inputs(
    domain_min: int,
    domain_max: int,
    *,
    mode: str,
    max_samples: int,
    exhaustive_limit: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Select either exhaustive [domain_min, domain_max] or Fiat-Shamir stratified sample."""
    domain_size = domain_max - domain_min + 1
    if mode == "exhaustive" or (mode == "auto" and domain_size <= exhaustive_limit):
        return np.arange(domain_min, domain_max + 1, dtype=np.int64), "exhaustive"

    # Stratified critical corner points + Fiat-Shamir random samples
    critical: set[int] = set()
    # Low & high boundaries
    for v in range(domain_min, min(domain_min + 256, domain_max + 1)):
        critical.add(v)
    for v in range(max(domain_min, domain_max - 255), domain_max + 1):
        critical.add(v)
    # Powers of 2 and 1.5 * 2^k interval boundaries (+/- 2)
    p = 1
    while p <= domain_max:
        for base in (p, (3 * p) // 2):
            for delta in (-2, -1, 0, 1, 2):
                cand = base + delta
                if domain_min <= cand <= domain_max:
                    critical.add(cand)
        p <<= 1
    # Known worst-case reference x for np=10 (arXiv:2610.23832v2)
    if domain_min <= 2_588_411 <= domain_max:
        critical.add(2_588_411)

    n_rand = max(0, max_samples - len(critical))
    if n_rand > 0:
        rand_vals = rng.integers(domain_min, domain_max + 1, size=n_rand, dtype=np.int64)
        all_vals = np.unique(np.concatenate([np.array(sorted(critical), dtype=np.int64), rand_vals]))
    else:
        all_vals = np.array(sorted(critical), dtype=np.int64)
    return all_vals, "fiat_shamir_sampled"


def _check_claimed_metadata_tampering(
    claimed: dict[str, Any],
    q_peak: int,
    n_toffoli: int,
    n_t_total: float,
    c_fusion: float,
) -> list[str]:
    """Warn if self-reported metadata understates independently verified costs."""
    warnings: list[str] = []

    flat: dict[str, Any] = {}
    for k, v in claimed.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                flat[sk.lower()] = sv
        else:
            flat[k.lower()] = v

    def _check_underreport(keys: Sequence[str], actual: float, label: str) -> None:
        for k in keys:
            if k in flat and isinstance(flat[k], (int, float)):
                rep = float(flat[k])
                if rep < actual - 1e-6:
                    warnings.append(
                        f"TAMPER_WARNING: self-reported {label}={rep} < verified {actual:.4g}"
                    )
                break

    _check_underreport(("reported_qubits", "q_peak", "qubits"), float(q_peak), "Q_peak")
    _check_underreport(
        ("reported_toffoli", "reported_toffolis", "n_toffoli", "toffoli", "toffolis"),
        float(n_toffoli),
        "N_Toffoli",
    )
    _check_underreport(("reported_t", "reported_t_gates", "n_t", "t_gates"), float(n_t_total), "N_T")
    _check_underreport(("reported_cost", "claimed_cost", "c_fusion", "score"), float(c_fusion), "C_fusion")
    return warnings


def verify_invsqrt_circuit(
    spec: CircuitSpec,
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    mode: str = "auto",
    max_samples: int = 16_384,
    exhaustive_limit: int = 65_536,
    shots_per_x: int = 8,
    chunk_size: int = 16_384,
    salt: str = "vqcc-zero-trust-v1",
    allow_global_phase: bool = False,
    custom_xs: Sequence[int] | None = None,
) -> VerificationResult:
    """
    Independently verify a candidate invsqrt circuit with zero trust.

    Checks:
      1. Structural validity, gate arities, disjoint targets, and explicit
         ALLOC/FREE qubit liveness (catches leaks, double-alloc, use-after-free).
      2. Independent resource recount (Q_peak, N_Toffoli, N_T, N_rot, C_fusion).
      3. Bit-packed simulation verifying:
         - CLEAN ancillas at every FREE (and end of circuit in flat mode)
         - Clean target on every AND, exact algebraic precondition + HMR kickback on AND_DAG
         - Exact input register |x> restoration
         - Signed 1/sqrt(x) phase accuracy within rel_tol * beta / sqrt(x) turns
           using exact math.isqrt ground truth across randomized measurement shots.
    """
    circuit_sha256 = hashlib.sha256(spec.raw_bytes).hexdigest()

    # Step 1: Structural & static liveness audit + independent gate counting
    violations, explicit_mode, counts, q_peak = _audit_structure_and_count_gates(spec)
    n_toffoli = counts["N_CCX"] + counts["N_AND"] + counts["N_CCZ"] + counts["N_CSWAP"]
    n_t_direct = counts["N_T_direct"]
    n_rot = counts["N_rot_nonclifford"]

    # Determine domain [1, max_x]
    width = len(spec.input_qubits)
    if spec.max_x is not None:
        domain_max = spec.max_x
    elif spec.n_p is not None:
        domain_max = invsqrt_domain_max(spec.n_p)
    else:
        domain_max = (1 << width) - 1
    domain_min = 1

    # Fiat-Shamir deterministic PRNG seeded from SHA-256(circuit_bytes) + salt
    seed_digest = hashlib.sha256(spec.raw_bytes + b"|" + salt.encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_digest[:16], "little")
    rng = np.random.default_rng(seed_int)

    # Check if probabilistic measurement gates exist
    has_prob_ops = any(g.op in PROBABILISTIC_OPS for g in spec.gates)
    effective_shots = max(1, shots_per_x) if has_prob_ops else 1

    accuracy: AccuracyReport | None = None
    min_margin_turns = float("inf")

    if not violations:
        if custom_xs is not None:
            xs_all = np.array(sorted(set(int(v) for v in custom_xs)), dtype=np.int64)
            coverage_mode = "custom"
        else:
            xs_all, coverage_mode = _build_test_inputs(
                domain_min,
                domain_max,
                mode=mode,
                max_samples=max_samples,
                exhaustive_limit=exhaustive_limit,
                rng=rng,
            )

        max_abs_err_turns = 0.0
        max_rel_err = 0.0
        worst_ratio = 0.0
        worst_x: int | None = None
        input_restored = True
        all_ancillas_clean = True
        global_offset_u64: np.uint64 | None = None

        for start in range(0, len(xs_all), chunk_size):
            xs_chunk = xs_all[start : start + chunk_size]
            target_u64 = exact_invsqrt_target_u64(xs_chunk, beta=spec.beta)
            inv_sqrt_x = abs(spec.beta) / np.sqrt(xs_chunk.astype(np.float64))
            tol_turns = rel_tol * inv_sqrt_x

            for shot in range(effective_shots):
                phase_u64, sim_violations = _simulate_chunk(spec, xs_chunk, explicit_mode, rng)
                if sim_violations:
                    violations.extend(sim_violations)
                    for v in sim_violations:
                        if v.code == "INPUT_CORRUPTED":
                            input_restored = False
                        if v.code in (
                            "DIRTY_ANCILLA_AT_FREE",
                            "DIRTY_ANCILLA_AT_END",
                            "DIRTY_TARGET_AT_AND",
                            "AND_DAG_PRECONDITION_VIOLATION",
                        ):
                            all_ancillas_clean = False
                    break

                with np.errstate(over="ignore"):
                    if allow_global_phase:
                        if global_offset_u64 is None:
                            global_offset_u64 = np.uint64(phase_u64[0] - target_u64[0])
                        adj_phase = phase_u64 - global_offset_u64
                    else:
                        adj_phase = phase_u64

                    diff_u64 = adj_phase - target_u64
                    neg_diff_u64 = np.uint64(0) - diff_u64
                    abs_diff_u64 = np.minimum(diff_u64, neg_diff_u64)

                err_turns = abs_diff_u64.astype(np.float64) * (2.0**-64)
                rel_errs = err_turns / inv_sqrt_x
                ratios = err_turns / tol_turns
                margins = tol_turns - err_turns

                chunk_worst_idx = int(np.argmax(ratios))
                if ratios[chunk_worst_idx] >= worst_ratio:
                    worst_ratio = float(ratios[chunk_worst_idx])
                    max_rel_err = float(rel_errs[chunk_worst_idx])
                    worst_x = int(xs_chunk[chunk_worst_idx])

                chunk_max_abs = float(np.max(err_turns))
                if chunk_max_abs > max_abs_err_turns:
                    max_abs_err_turns = chunk_max_abs

                chunk_min_margin = float(np.min(margins))
                if chunk_min_margin < min_margin_turns:
                    min_margin_turns = chunk_min_margin

                if chunk_min_margin < 0.0:
                    bad_idx = int(np.argmin(margins))
                    violations.append(
                        VerificationViolation(
                            code="PHASE_TOLERANCE_EXCEEDED",
                            message=(
                                f"Phase error exceeded tolerance at x={int(xs_chunk[bad_idx])} "
                                f"(shot {shot}): |err|={err_turns[bad_idx]:.4e} turns > "
                                f"tol={tol_turns[bad_idx]:.4e} turns "
                                f"(rel_err={rel_errs[bad_idx]:.4e}, limit={rel_tol:.4e})."
                            ),
                            witness_x=int(xs_chunk[bad_idx]),
                        )
                    )
                    break

            if violations:
                break

        accuracy = AccuracyReport(
            n_p=spec.n_p,
            beta=spec.beta,
            rel_tol=rel_tol,
            domain_min=domain_min,
            domain_max=domain_max,
            coverage_mode=coverage_mode,
            num_inputs_tested=len(xs_all),
            shots_per_x=effective_shots,
            max_abs_err_turns=max_abs_err_turns,
            max_rel_err=max_rel_err,
            worst_err_to_tol_ratio=worst_ratio,
            min_margin_turns=min_margin_turns if math.isfinite(min_margin_turns) else 0.0,
            worst_x=worst_x,
            input_restored=input_restored,
            all_ancillas_clean=all_ancillas_clean,
        )

    # Step 3: Exact Kliuchnikov synthesis T-pricing for non-Clifford rotations
    synthesis_eps: float | None = None
    synthesis_t_per_rot: float | None = None
    n_t_synth = 0.0
    if n_rot > 0:
        if not violations and math.isfinite(min_margin_turns) and min_margin_turns > 0.0:
            synthesis_eps = math.pi * min_margin_turns / float(n_rot)
            synthesis_t_per_rot = kliuchnikov_t_per_rot(synthesis_eps)
            n_t_synth = float(n_rot) * synthesis_t_per_rot
        elif not violations and min_margin_turns <= 0.0:
            violations.append(
                VerificationViolation(
                    code="ZERO_SYNTHESIS_MARGIN",
                    message=(
                        f"Circuit uses {n_rot} non-Clifford rotation(s) but has zero remaining "
                        f"phase-error margin (min_margin={min_margin_turns:.4e} turns); "
                        f"Kliuchnikov synthesis T-cost diverges to +inf."
                    ),
                )
            )
            synthesis_eps = 0.0
            synthesis_t_per_rot = float("inf")
            n_t_synth = float("inf")
        else:
            # Fallback nominal epsilon (at rel_tol / sqrt(domain_max)) for diagnostic pricing
            fallback_margin = rel_tol * abs(spec.beta) / math.sqrt(max(1, domain_max))
            synthesis_eps = math.pi * fallback_margin / float(n_rot)
            synthesis_t_per_rot = kliuchnikov_t_per_rot(synthesis_eps)
            n_t_synth = float(n_rot) * synthesis_t_per_rot

    n_t_total = float(n_t_direct) + n_t_synth
    t_equiv = float(n_toffoli) + n_t_total / 4.0
    c_fusion = float(q_peak) * t_equiv
    c_fusion_direct_only = float(q_peak) * (float(n_toffoli) + float(n_t_direct) / 4.0)

    tamper_warnings = _check_claimed_metadata_tampering(
        spec.claimed_metrics, q_peak, n_toffoli, n_t_total, c_fusion
    )

    cost = CostReport(
        Q_peak=q_peak,
        Q_input=width,
        Q_ancilla_peak=max(0, q_peak - width),
        N_gates_total=counts["N_gates_total"],
        N_Toffoli=n_toffoli,
        N_CCX=counts["N_CCX"],
        N_AND=counts["N_AND"],
        N_AND_DAG=counts["N_AND_DAG"],
        N_CCZ=counts["N_CCZ"],
        N_CSWAP=counts["N_CSWAP"],
        N_T_direct=n_t_direct,
        N_rot_nonclifford=n_rot,
        N_T_synth=n_t_synth,
        N_T=n_t_total,
        T_equiv=t_equiv,
        C_fusion=c_fusion,
        C_fusion_direct_only=c_fusion_direct_only,
        synthesis_eps=synthesis_eps,
        synthesis_T_per_rot=synthesis_t_per_rot,
        metadata_tampering_warnings=tamper_warnings,
    )

    valid = len(violations) == 0

    # Compute deterministic SHA-256 verification receipt over verdict + costs + circuit hash
    receipt_payload = {
        "valid": valid,
        "circuit_sha256": circuit_sha256,
        "Q_peak": cost.Q_peak,
        "N_Toffoli": cost.N_Toffoli,
        "N_T_direct": cost.N_T_direct,
        "N_rot_nonclifford": cost.N_rot_nonclifford,
        "C_fusion": round(cost.C_fusion, 6) if math.isfinite(cost.C_fusion) else "inf",
        "violations": [v.code for v in violations],
        "coverage_mode": accuracy.coverage_mode if accuracy else None,
        "num_inputs_tested": accuracy.num_inputs_tested if accuracy else 0,
        "shots_per_x": accuracy.shots_per_x if accuracy else 0,
    }
    receipt_sha256 = hashlib.sha256(
        json.dumps(receipt_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return VerificationResult(
        valid=valid,
        circuit_name=spec.name,
        source_path=spec.source_path,
        circuit_sha256=circuit_sha256,
        receipt_sha256=receipt_sha256,
        violations=violations,
        cost=cost,
        accuracy=accuracy,
    )


def verify_circuit_file(path: str | Path, **kwargs: Any) -> VerificationResult:
    """Load and independently verify a .json or .kmx circuit file."""
    spec = load_circuit_file(path)
    return verify_invsqrt_circuit(spec, **kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Independent Zero-Trust VQCC Verifier")
    parser.add_argument("circuit_file", help="Path to .json or .kmx circuit file")
    parser.add_argument("--mode", choices=("auto", "exhaustive"), default="auto")
    parser.add_argument("--shots", type=int, default=8, help="Measurement shots per input x")
    parser.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    args = parser.parse_args()

    res = verify_circuit_file(args.circuit_file, mode=args.mode, shots_per_x=args.shots, rel_tol=args.rel_tol)
    print(json.dumps(res.to_dict(), indent=2))
    raise SystemExit(0 if res.valid else 1)
