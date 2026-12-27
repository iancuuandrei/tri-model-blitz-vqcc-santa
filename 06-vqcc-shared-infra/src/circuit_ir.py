"""Clean gate-level reversible + phase-kickback circuit IR and VQCC ProblemSpecInvSqrt.

Schema gate set (JSON-serializable, tournament-verifier compatible):
    X, CNOT, CCX, AND, AND_DAG, T, TDG, RZ, PHASE, ALLOC, FREE

Cost conventions (matching Google Quantum AI VQCC arXiv:2610.23832v2):
    - CCX, AND: 1 Toffoli each
    - AND_DAG: 0 Toffolis (Gidney measurement-based uncomputation: HMR + classically controlled CZ)
    - X, CNOT, ALLOC, FREE: 0 non-Clifford cost
    - T, TDG: 1 direct T-gate (= 0.25 Toffoli-equivalent)
    - PHASE / RZ:
        * Clifford angles (multiples of 1/4 turn): 0 T-gates
        * T-angles (odd multiples of 1/8 turn): 1 direct T-gate
        * Finer non-Clifford angles (n_rot total): priced via Kliuchnikov et al. (2023)
          mixed fallback synthesis at 0.56 * log2(1 / eps) + 5.3 T-gates per rotation,
          where eps = pi * min_x(tol(x) - |error(x)|) / n_rot
    - Spacetime score: C_fusion = Q_peak * (N_Toffoli + N_T / 4)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_OPS = frozenset(
    {"X", "CNOT", "CCX", "AND", "AND_DAG", "T", "TDG", "RZ", "PHASE", "ALLOC", "FREE"}
)

SCHEMA_VERSION = "vqcc-gate-ir-v1"


@dataclass(frozen=True)
class ProblemSpecInvSqrt:
    """Official VQCC Benchmark I specification: |x>|0> -> exp(2*pi*i*beta/sqrt(x)) |x>|0>."""

    n_p: int
    beta: float = 1.0
    rel_tol: float = 2.0**-24

    @classmethod
    def for_n_p(cls, n_p: int, beta: float = 1.0, rel_tol: float = 2.0**-24) -> "ProblemSpecInvSqrt":
        if n_p < 2:
            raise ValueError(f"n_p must be >= 2, got {n_p}")
        return cls(n_p=n_p, beta=beta, rel_tol=rel_tol)

    @property
    def input_bits(self) -> int:
        return 2 * self.n_p + 2

    @property
    def x_min(self) -> int:
        return 1

    @property
    def x_max(self) -> int:
        return 3 * ((1 << self.n_p) - 2) ** 2

    def target_phase_turns_exact(self, x: int) -> float:
        """Exact target phase (beta / sqrt(x)) mod 1 in turns using 65-bit isqrt."""
        if x < 1:
            raise ValueError(f"x must be >= 1, got {x}")
        if self.beta == 1.0:
            # Official VQCC integer arithmetic: floor(2^65 / sqrt(x)) = isqrt(floor(2^130 / x))
            val65 = math.isqrt((1 << 130) // x)
            # Round 65-bit value to 64-bit uint64 turns mod 1
            val64 = ((val65 + 1) >> 1) & ((1 << 64) - 1)
            return val64 / float(1 << 64)
        return (self.beta / math.sqrt(x)) % 1.0

    def tol_turns(self, x: int) -> float:
        """Allowed phase error in turns at input x."""
        return self.rel_tol * self.beta / math.sqrt(x)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec": f"ProblemSpecInvSqrt.for_n_p({self.n_p})",
            "n_p": self.n_p,
            "beta": self.beta,
            "input_bits": self.input_bits,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "rel_tol": self.rel_tol,
            "target_phase_convention": "exp(2*pi*i * beta / sqrt(x))",
        }


@dataclass(frozen=True)
class Gate:
    """Single instruction in the clean JSON gate-list IR."""

    op: str
    qubits: Tuple[int, ...]
    angle_turns: Optional[float] = None

    def __post_init__(self) -> None:
        if self.op not in VALID_OPS:
            raise ValueError(f"Invalid gate op {self.op!r}; allowed: {sorted(VALID_OPS)}")

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"op": self.op, "qubits": list(self.qubits)}
        if self.angle_turns is not None:
            d["angle_turns"] = self.angle_turns
            d["angle_rad"] = self.angle_turns * 2.0 * math.pi
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Gate":
        op = d["op"]
        qubits = tuple(int(q) for q in d["qubits"])
        angle_turns = d.get("angle_turns")
        if angle_turns is None and "angle_rad" in d:
            angle_turns = float(d["angle_rad"]) / (2.0 * math.pi)
        return cls(op=op, qubits=qubits, angle_turns=None if angle_turns is None else float(angle_turns))


def classify_phase_angle(angle_turns: float) -> str:
    """Classify a diagonal rotation angle (in turns) as 'clifford', 't', or 'finer'."""
    t = angle_turns % 1.0
    if abs(round(t * 4.0) - t * 4.0) < 1e-12:
        return "clifford"
    if abs(round(t * 8.0) - t * 8.0) < 1e-12:
        return "t"
    return "finer"


def compute_synthesis_t_count(n_rot_finer: int, min_margin_turns: float) -> float:
    """Mixed fallback synthesis T-count (Kliuchnikov et al. 2023 / VQCC arXiv:2610.23832v2)."""
    if n_rot_finer <= 0:
        return 0.0
    if min_margin_turns <= 0.0:
        return float("inf")
    eps = math.pi * min_margin_turns / float(n_rot_finer)
    t_per_rot = 0.56 * math.log2(1.0 / eps) + 5.3
    return float(n_rot_finer) * t_per_rot


@dataclass
class CircuitIR:
    """Complete immutable compiled circuit with metadata, registers, and gate list."""

    name: str
    algorithm: str
    spec: ProblemSpecInvSqrt
    registers: Dict[str, List[int]]
    num_qubits: int
    gates: List[Gate]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def gate_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {op: 0 for op in sorted(VALID_OPS)}
        n_clifford_phase = 0
        n_t_phase = 0
        n_rot_finer = 0
        for g in self.gates:
            counts[g.op] += 1
            if g.op in ("PHASE", "RZ") and g.angle_turns is not None:
                kind = classify_phase_angle(g.angle_turns)
                if kind == "clifford":
                    n_clifford_phase += 1
                elif kind == "t":
                    n_t_phase += 1
                else:
                    n_rot_finer += 1
        counts["N_Toffoli"] = counts["CCX"] + counts["AND"]
        counts["N_T_direct"] = counts["T"] + counts["TDG"] + n_t_phase
        counts["N_phase_clifford"] = n_clifford_phase
        counts["N_rot_finer"] = n_rot_finer
        counts["total_gates"] = len(self.gates)
        return counts

    def peak_qubits(self) -> int:
        live = set()
        for qs in self.registers.values():
            live.update(qs)
        peak = len(live)
        for g in self.gates:
            if g.op == "ALLOC":
                live.add(g.qubits[0])
                if len(live) > peak:
                    peak = len(live)
            elif g.op == "FREE":
                live.discard(g.qubits[0])
        return max(peak, self.num_qubits)

    def resource_summary(self, min_margin_turns: Optional[float] = None) -> Dict[str, Any]:
        """Compute static + (optionally verified-margin) VQCC resource summary."""
        gc = self.gate_counts()
        q_peak = self.peak_qubits()
        n_toff = gc["N_Toffoli"]
        n_t_dir = gc["N_T_direct"]
        n_rot = gc["N_rot_finer"]

        if min_margin_turns is None:
            # Nominal static margin estimate (half of worst-case tolerance at x_max)
            est_margin = 0.5 * self.spec.tol_turns(self.spec.x_max)
            n_t_synth = compute_synthesis_t_count(n_rot, est_margin)
            margin_source = "nominal_estimate"
        else:
            n_t_synth = compute_synthesis_t_count(n_rot, min_margin_turns)
            margin_source = "verified_exact"

        n_t_total = n_t_dir + n_t_synth
        c_toff_eq = n_toff + n_t_total / 4.0
        c_fusion = q_peak * c_toff_eq
        c_fusion_direct_only = q_peak * (n_toff + n_t_dir / 4.0)

        return {
            "Q_peak": q_peak,
            "num_qubits": self.num_qubits,
            "N_Toffoli": n_toff,
            "N_CCX": gc["CCX"],
            "N_AND": gc["AND"],
            "N_AND_DAG": gc["AND_DAG"],
            "N_CNOT": gc["CNOT"],
            "N_X": gc["X"],
            "N_T_direct": n_t_dir,
            "N_rot_finer": n_rot,
            "N_T_synth": round(n_t_synth, 4) if math.isfinite(n_t_synth) else None,
            "N_T": round(n_t_total, 4) if math.isfinite(n_t_total) else None,
            "C_toffoli_eq": round(c_toff_eq, 4) if math.isfinite(c_toff_eq) else None,
            "C_fusion": round(c_fusion, 2) if math.isfinite(c_fusion) else None,
            "C_fusion_direct_only": round(c_fusion_direct_only, 2),
            "total_gates": gc["total_gates"],
            "margin_source": margin_source,
        }

    def to_dict(self, min_margin_turns: Optional[float] = None) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "algorithm": self.algorithm,
            "problem": self.spec.to_dict(),
            "registers": self.registers,
            "num_qubits": self.num_qubits,
            "metadata": self.metadata,
            "metrics": self.resource_summary(min_margin_turns=min_margin_turns),
            "gates": [g.to_dict() for g in self.gates],
        }

    def save_json(self, path: str | Path, min_margin_turns: Optional[float] = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(min_margin_turns=min_margin_turns), f, separators=(",", ":"))
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "CircuitIR":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        prob = d["problem"]
        spec = ProblemSpecInvSqrt(
            n_p=int(prob["n_p"]),
            beta=float(prob.get("beta", 1.0)),
            rel_tol=float(prob.get("rel_tol", 2.0**-24)),
        )
        gates = [Gate.from_dict(g) for g in d["gates"]]
        return cls(
            name=d["name"],
            algorithm=d.get("algorithm", d["name"]),
            spec=spec,
            registers={k: [int(q) for q in v] for k, v in d["registers"].items()},
            num_qubits=int(d["num_qubits"]),
            gates=gates,
            metadata=dict(d.get("metadata", {})),
        )


class CircuitBuilder:
    """Dynamic-pool reversible + diagonal-phase circuit builder with exact uncomputation."""

    def __init__(self, name: str, algorithm: str, spec: ProblemSpecInvSqrt) -> None:
        self.name = name
        self.algorithm = algorithm
        self.spec = spec
        self.gates: List[Gate] = []
        self._live: set[int] = set()
        self._free_heap: List[int] = []
        self._next_id: int = 0
        self._q_peak: int = 0
        self.registers: Dict[str, List[int]] = {}
        self.metadata: Dict[str, Any] = {}

        # Pre-allocate input register "x" (LSB-first)
        self.x_reg: List[int] = self._declare_input_reg("x", spec.input_bits)

    def _declare_input_reg(self, reg_name: str, width: int) -> List[int]:
        qs = list(range(self._next_id, self._next_id + width))
        self._next_id += width
        self._live.update(qs)
        self._q_peak = max(self._q_peak, len(self._live))
        self.registers[reg_name] = qs
        return qs

    @property
    def num_live(self) -> int:
        return len(self._live)

    @property
    def q_peak(self) -> int:
        return self._q_peak

    def alloc(self) -> int:
        if self._free_heap:
            q = heapq.heappop(self._free_heap)
        else:
            q = self._next_id
            self._next_id += 1
        assert q not in self._live, f"Double alloc of qubit {q}"
        self._live.add(q)
        if len(self._live) > self._q_peak:
            self._q_peak = len(self._live)
        self.gates.append(Gate("ALLOC", (q,)))
        return q

    def alloc_reg(self, width: int) -> List[int]:
        return [self.alloc() for _ in range(width)]

    def free(self, q: int) -> None:
        assert q in self._live, f"Freeing non-live qubit {q}"
        assert q not in self.x_reg, f"Cannot free input register qubit {q}"
        self._live.remove(q)
        heapq.heappush(self._free_heap, q)
        self.gates.append(Gate("FREE", (q,)))

    def free_reg(self, reg: Sequence[int]) -> None:
        for q in reversed(reg):
            self.free(q)

    def x(self, q: int) -> None:
        assert q in self._live
        self.gates.append(Gate("X", (q,)))

    def x_reg_all(self, reg: Sequence[int]) -> None:
        for q in reg:
            self.x(q)

    def cnot(self, c: int, t: int) -> None:
        assert c in self._live and t in self._live and c != t
        self.gates.append(Gate("CNOT", (c, t)))

    def ccx(self, c0: int, c1: int, t: int) -> None:
        assert c0 in self._live and c1 in self._live and t in self._live
        assert len({c0, c1, t}) == 3
        self.gates.append(Gate("CCX", (c0, c1, t)))

    def and_gate(self, c0: int, c1: int, t: int) -> None:
        assert c0 in self._live and c1 in self._live and t in self._live
        assert len({c0, c1, t}) == 3
        self.gates.append(Gate("AND", (c0, c1, t)))

    def and_dag(self, c0: int, c1: int, t: int) -> None:
        assert c0 in self._live and c1 in self._live and t in self._live
        assert len({c0, c1, t}) == 3
        self.gates.append(Gate("AND_DAG", (c0, c1, t)))

    def t_gate(self, q: int) -> None:
        assert q in self._live
        self.gates.append(Gate("T", (q,)))

    def tdg_gate(self, q: int) -> None:
        assert q in self._live
        self.gates.append(Gate("TDG", (q,)))

    def phase(self, q: int, angle_turns: float) -> None:
        """Apply diagonal phase diag(1, exp(2*pi*i*angle_turns)) on qubit q."""
        assert q in self._live
        t = angle_turns % 1.0
        if t < 1e-15 or abs(t - 1.0) < 1e-15:
            return
        if abs(t - 0.125) < 1e-15:
            self.t_gate(q)
            return
        if abs(t - 0.875) < 1e-15:
            self.tdg_gate(q)
            return
        self.gates.append(Gate("PHASE", (q,), angle_turns=t))

    def rz(self, q: int, angle_turns: float) -> None:
        assert q in self._live
        self.gates.append(Gate("RZ", (q,), angle_turns=angle_turns % 1.0))

    def checkpoint(self) -> int:
        return len(self.gates)

    def uncompute_range(self, start_idx: int, end_idx: int) -> None:
        """Emit exact measurement-based reverse uncomputation of gates[start_idx:end_idx].

        Precondition: Every qubit allocated before start_idx that appears in the range
        was NOT freed inside [start_idx, end_idx), and every qubit allocated inside
        [start_idx, end_idx) that remained live past end_idx is STILL live now.
        """
        segment = list(self.gates[start_idx:end_idx])
        qmap: Dict[int, int] = {q: q for q in self._live}

        for g in reversed(segment):
            op = g.op
            if op == "FREE":
                orig_q = g.qubits[0]
                new_q = self.alloc()
                qmap[orig_q] = new_q
            elif op == "ALLOC":
                orig_q = g.qubits[0]
                cur_q = qmap.pop(orig_q)
                self.free(cur_q)
            elif op == "AND":
                c0, c1, t = (qmap[q] for q in g.qubits)
                self.and_dag(c0, c1, t)
            elif op == "AND_DAG":
                c0, c1, t = (qmap[q] for q in g.qubits)
                self.and_gate(c0, c1, t)
            elif op == "X":
                self.x(qmap[g.qubits[0]])
            elif op == "CNOT":
                self.cnot(qmap[g.qubits[0]], qmap[g.qubits[1]])
            elif op == "CCX":
                self.ccx(qmap[g.qubits[0]], qmap[g.qubits[1]], qmap[g.qubits[2]])
            else:
                raise ValueError(f"Cannot classically uncompute non-reversible op {op!r}")

    def build(self) -> CircuitIR:
        if self._live != set(self.x_reg):
            leaked = sorted(self._live - set(self.x_reg))
            raise RuntimeError(f"Circuit {self.name!r} leaked unfreed ancilla qubits: {leaked}")
        return CircuitIR(
            name=self.name,
            algorithm=self.algorithm,
            spec=self.spec,
            registers=self.registers,
            num_qubits=self._next_id,
            gates=list(self.gates),
            metadata=dict(self.metadata),
        )
