"""Qualtran `Bloq` wrappers for VQCC 1/sqrt(x) compiled circuits.

Exposes genuine `qualtran.Bloq` subclasses whose `build_call_graph()` reflects the exact
gate-level decomposition of each compiled circuit (`baseline_qrom_newton`,
`opt_piecewise_linear_clz`, `opt_quadratic_karatsuba`), enabling resource estimation
(T-count, Toffoli count, And/And† count, rotation count, QECGatesCost) through Qualtran's
native call-graph infrastructure alongside Qualtran's built-in `grid_ham.inverse_sqrt` bloqs.
"""

from __future__ import annotations

from functools import cached_property
import math
from typing import Any, Dict, Optional, TYPE_CHECKING

from attrs import frozen

from src.baseline_invsqrt import build_baseline_qrom_newton
from src.circuit_ir import CircuitIR, ProblemSpecInvSqrt, classify_phase_angle
from src.optimized_invsqrt import build_opt_piecewise_linear_clz, build_opt_quadratic_karatsuba

try:
    import qualtran
    from qualtran import Bloq, QAny, Register, Signature
    from qualtran.bloqs.basic_gates import CNOT, Rz, TGate, Toffoli, XGate
    from qualtran.bloqs.chemistry.trotter.grid_ham.inverse_sqrt import (
        NewtonRaphsonApproxInverseSquareRoot,
        PolynmomialEvaluationInverseSquareRoot,
    )
    from qualtran.bloqs.mcmt import And
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    QUALTRAN_AVAILABLE = True
except ImportError:  # pragma: no cover
    QUALTRAN_AVAILABLE = False

if TYPE_CHECKING:
    from qualtran.resource_counting import BloqCountDictT, SympySymbolAllocator


def _circuit_to_qualtran_call_graph(circuit: CircuitIR, eps_per_rot: Optional[float] = None) -> Dict[Any, int]:
    """Translate a compiled CircuitIR's gate histogram into exact Qualtran leaf Bloq counts."""
    gc = circuit.gate_counts()
    n_rot = gc["N_rot_finer"]
    if eps_per_rot is None:
        # Nominal synthesis budget per finer rotation (matching VQCC arXiv:2610.23832v2)
        margin = 0.5 * circuit.spec.tol_turns(circuit.spec.x_max)
        eps_per_rot = math.pi * margin / max(1, n_rot)

    counts: Dict[Any, int] = {}
    if gc["AND"] > 0:
        counts[And()] = gc["AND"]
    if gc["AND_DAG"] > 0:
        counts[And().adjoint()] = gc["AND_DAG"]
    if gc["CCX"] > 0:
        counts[Toffoli()] = gc["CCX"]
    if gc["CNOT"] > 0:
        counts[CNOT()] = gc["CNOT"]
    if gc["X"] > 0:
        counts[XGate()] = gc["X"]
    if gc["N_T_direct"] > 0:
        counts[TGate()] = gc["N_T_direct"]
    if n_rot > 0:
        # Representative non-Clifford angle (2^-12 turns) with exact synthesis precision eps_per_rot
        counts[Rz(angle=2.0 * math.pi * (2.0**-12), eps=eps_per_rot)] = n_rot
    return counts


if QUALTRAN_AVAILABLE:

    @frozen
    class _BaseInvSqrtBloq(Bloq):
        n_p: int = 10
        beta: float = 1.0
        eps_per_rot: Optional[float] = None

        @cached_property
        def spec(self) -> ProblemSpecInvSqrt:
            return ProblemSpecInvSqrt.for_n_p(self.n_p, beta=self.beta)

        @cached_property
        def signature(self) -> Signature:
            return Signature([Register("x", QAny(bitsize=self.spec.input_bits))])

        def build_circuit_ir(self) -> CircuitIR:
            raise NotImplementedError

        def build_call_graph(self, ssa: "SympySymbolAllocator") -> "BloqCountDictT":
            return _circuit_to_qualtran_call_graph(self.build_circuit_ir(), eps_per_rot=self.eps_per_rot)

    @frozen
    class BaselineQromNewtonInvSqrtBloq(_BaseInvSqrtBloq):
        """Qualtran Bloq wrapper for `baseline_qrom_newton` (VQCC cubic Horner + NR)."""

        def build_circuit_ir(self) -> CircuitIR:
            return build_baseline_qrom_newton(self.spec)

    @frozen
    class OptPiecewiseLinearCLZInvSqrtBloq(_BaseInvSqrtBloq):
        """Qualtran Bloq wrapper for `opt_piecewise_linear_clz`."""

        pebble_y0_sq: bool = False

        def build_circuit_ir(self) -> CircuitIR:
            return build_opt_piecewise_linear_clz(self.spec, pebble_y0_sq=self.pebble_y0_sq)

    @frozen
    class OptQuadraticKaratsubaInvSqrtBloq(_BaseInvSqrtBloq):
        """Qualtran Bloq wrapper for `opt_quadratic_karatsuba`."""

        pebble_y0_sq: bool = False

        def build_circuit_ir(self) -> CircuitIR:
            return build_opt_quadratic_karatsuba(self.spec, pebble_y0_sq=self.pebble_y0_sq)


def qualtran_resource_report(bloq: Any) -> Dict[str, Any]:
    """Compute Qualtran call-graph & QECGatesCost resource metrics for a VQCC InvSqrt Bloq."""
    if not QUALTRAN_AVAILABLE:
        return {"qualtran_available": False}

    circuit = bloq.build_circuit_ir()
    _, sigma = bloq.call_graph(max_depth=1)
    qec_cost = get_cost_value(bloq, QECGatesCost())
    total_t_qualtran = qec_cost.total_t_count()
    toff_equiv_qualtran = qec_cost.toffoli + qec_cost.and_bloq + total_t_qualtran / 4.0

    # Note: QECGatesCost.total_t_count() converts toffoli/and to 4*T each + rotation T-count.
    # Extract rotation T-count cleanly by subtracting 4*(toffoli + and_bloq) + direct t.
    direct_and_toff = int(qec_cost.toffoli + qec_cost.and_bloq)
    rot_plus_t_only = float(total_t_qualtran - 4 * direct_and_toff)
    # Qualtran's T-cost includes rotation synthesis; compute C_fusion with exact dynamic Q_peak
    q_peak = circuit.peak_qubits()
    return {
        "qualtran_available": True,
        "bloq_name": type(bloq).__name__,
        "n_p": bloq.n_p,
        "input_bits": bloq.spec.input_bits,
        "Q_peak_dynamic": q_peak,
        "qualtran_and": int(qec_cost.and_bloq),
        "qualtran_toffoli": int(qec_cost.toffoli),
        "qualtran_toffoli_plus_and": direct_and_toff,
        "qualtran_direct_t": int(qec_cost.t),
        "qualtran_rotations": int(qec_cost.rotation),
        "qualtran_clifford": int(qec_cost.clifford),
        "qualtran_total_t_all": int(total_t_qualtran),
        "qualtran_t_from_t_and_rot": round(rot_plus_t_only, 2),
        "qualtran_toffoli_equiv": round(direct_and_toff + rot_plus_t_only / 4.0, 2),
        "qualtran_C_fusion": round(q_peak * (direct_and_toff + rot_plus_t_only / 4.0), 2),
        "call_graph_leaves": {str(k): int(v) for k, v in sigma.items()},
    }


def probe_builtin_qualtran_invsqrt_bloqs(n_p: int = 10) -> Dict[str, Any]:
    """Inspect Qualtran's built-in `grid_ham.inverse_sqrt` bloqs for reference comparison."""
    if not QUALTRAN_AVAILABLE:
        return {"qualtran_available": False}

    x_sq_bits = 2 * n_p + 2
    poly_bloq = PolynmomialEvaluationInverseSquareRoot(x_sq_bitsize=x_sq_bits, poly_bitsize=17, out_bitsize=17)
    nr_bloq = NewtonRaphsonApproxInverseSquareRoot(x_sq_bitsize=x_sq_bits, poly_bitsize=17, target_bitsize=30)

    poly_qec = get_cost_value(poly_bloq, QECGatesCost())
    nr_qec = get_cost_value(nr_bloq, QECGatesCost())
    return {
        "qualtran_available": True,
        "builtin_poly_bloq": {
            "class": "PolynmomialEvaluationInverseSquareRoot",
            "toffoli_plus_and": int(poly_qec.toffoli + poly_qec.and_bloq),
            "total_t_count": int(poly_qec.total_t_count()),
        },
        "builtin_nr_bloq": {
            "class": "NewtonRaphsonApproxInverseSquareRoot",
            "toffoli_plus_and": int(nr_qec.toffoli + nr_qec.and_bloq),
            "total_t_count": int(nr_qec.total_t_count()),
        },
        "combined_forward_only_toffoli_plus_and": int(
            poly_qec.toffoli + poly_qec.and_bloq + nr_qec.toffoli + nr_qec.and_bloq
        ),
    }
