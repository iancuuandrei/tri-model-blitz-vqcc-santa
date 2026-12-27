"""Comprehensive pytest suite for VQCC 1/sqrt(x) compiled circuits, arithmetic, Qualtran Bloqs, and kickmix adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.arithmetic import (
    add_const_inplace,
    add_inplace,
    c_add_inplace_buffered,
    c_add_inplace_low_space,
    qrom_unary_lookup,
    square_truncated,
    sub_inplace,
)
from src.baseline_invsqrt import build_baseline_qrom_newton
from src.circuit_ir import VALID_OPS, CircuitBuilder, CircuitIR, ProblemSpecInvSqrt
from src.kaggle_adapter import (
    KICKMIX_AVAILABLE,
    export_kmb,
    export_kmx,
    inspect_kaggle_data_dir,
    run_official_kaggle_verifier,
    verify_with_kickmix,
)
from src.optimized_invsqrt import (
    build_opt_piecewise_linear_clz,
    build_opt_quadratic_karatsuba,
)
from src.qualtran_bloqs import (
    QUALTRAN_AVAILABLE,
    BaselineQromNewtonInvSqrtBloq,
    OptPiecewiseLinearCLZInvSqrtBloq,
    OptQuadraticKaratsubaInvSqrtBloq,
    probe_builtin_qualtran_invsqrt_bloqs,
    qualtran_resource_report,
)
from src.referee import build_stratified_sample, verify_circuit


def _simulate_classical_reg(circuit: CircuitIR, x_val: int) -> int:
    """Tiny helper to read final classical register bits of a pure-classical CircuitIR."""
    state = [0] * circuit.num_qubits
    for i, q in enumerate(circuit.registers["x"]):
        state[q] = (x_val >> i) & 1
    for g in circuit.gates:
        op, qs = g.op, g.qubits
        if op == "ALLOC":
            assert state[qs[0]] == 0
        elif op == "FREE":
            assert state[qs[0]] == 0, f"Dirty FREE on qubit {qs[0]}"
        elif op == "X":
            state[qs[0]] ^= 1
        elif op == "CNOT":
            state[qs[1]] ^= state[qs[0]]
        elif op == "CCX":
            state[qs[2]] ^= state[qs[0]] & state[qs[1]]
        elif op == "AND":
            assert state[qs[2]] == 0
            state[qs[2]] = state[qs[0]] & state[qs[1]]
        elif op == "AND_DAG":
            assert state[qs[2]] == (state[qs[0]] & state[qs[1]])
            state[qs[2]] = 0
    out = 0
    for i, q in enumerate(circuit.registers["x"]):
        out |= state[q] << i
    return out


# ---------------------------------------------------------------------------
# 1. ProblemSpecInvSqrt & Arithmetic Primitives
# ---------------------------------------------------------------------------

def test_problem_spec_official_values() -> None:
    s10 = ProblemSpecInvSqrt.for_n_p(10)
    assert s10.input_bits == 22
    assert s10.x_min == 1
    assert s10.x_max == 3_133_452
    assert s10.rel_tol == 2.0**-24
    assert s10.target_phase_turns_exact(1) == 0.0
    assert abs(s10.target_phase_turns_exact(4) - 0.5) < 1e-15

    s6 = ProblemSpecInvSqrt.for_n_p(6)
    assert s6.input_bits == 14
    assert s6.x_max == 11_532


@pytest.mark.parametrize("low_space", [False, True])
@pytest.mark.parametrize("m,n", [(1, 5), (3, 5), (5, 5), (2, 2), (1, 1)])
def test_controlled_adders_exhaustive(low_space: bool, m: int, n: int) -> None:
    """Exhaustively test buffered and gated-carry low-space controlled add/sub over all inputs."""
    spec = ProblemSpecInvSqrt.for_n_p(4)  # 10-bit input: [ctrl(1), a(m), b(n)] fits when 1+m+n <= 10
    if 1 + m + n > spec.input_bits:
        spec = ProblemSpecInvSqrt.for_n_p(5)
    b = CircuitBuilder("test_cadd", "test", spec)
    ctrl = b.x_reg[0]
    a_reg = b.x_reg[1 : 1 + m]
    b_reg = b.x_reg[1 + m : 1 + m + n]
    fn = c_add_inplace_low_space if low_space else c_add_inplace_buffered
    fn(b, ctrl, a_reg, b_reg, subtract=False)
    circ = b.build()

    mask_b = (1 << n) - 1
    for c_bit in (0, 1):
        for a_val in range(1 << m):
            for b_val in range(1 << n):
                x_in = c_bit | (a_val << 1) | (b_val << (1 + m))
                x_out = _simulate_classical_reg(circ, x_in)
                got_b = (x_out >> (1 + m)) & mask_b
                exp_b = (b_val + (a_val if c_bit else 0)) & mask_b
                assert got_b == exp_b
                assert ((x_out >> 1) & ((1 << m) - 1)) == a_val
                assert (x_out & 1) == c_bit


def test_add_const_inplace_exhaustive() -> None:
    spec = ProblemSpecInvSqrt.for_n_p(3)  # 8-bit register
    for const in (0, 1, 2, 7, 13, 128, 255):
        b = CircuitBuilder(f"addc_{const}", "test", spec)
        reg = b.x_reg[:6]
        add_const_inplace(b, const, reg)
        circ = b.build()
        for v in range(64):
            got = _simulate_classical_reg(circ, v) & 63
            assert got == ((v + const) & 63)


def test_qrom_unary_lookup_with_pruning() -> None:
    spec = ProblemSpecInvSqrt.for_n_p(4)  # 10-bit: addr=4 bits, target=6 bits
    # Entries 0..3 = None (pruned), 8..15 paired identical (pruned!)
    table = [None, None, None, None, 0x15, 0x2A, 0x33, 0x0F, 0x11, 0x11, 0x22, 0x22, 0x3F, 0x3F, 0x05, 0x05]
    b = CircuitBuilder("test_qrom", "test", spec)
    addr = b.x_reg[:4]
    tgt = b.x_reg[4:10]
    qrom_unary_lookup(b, addr, table, tgt)
    circ = b.build()
    for a_val in range(4, 16):
        got = (_simulate_classical_reg(circ, a_val) >> 4) & 63
        assert got == table[a_val]


# ---------------------------------------------------------------------------
# 2. Exhaustive 10-bit (2^10 - 1 = 1023 inputs) & np=6 (11,532 inputs) Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "builder",
    [
        build_baseline_qrom_newton,
        build_opt_piecewise_linear_clz,
        build_opt_quadratic_karatsuba,
    ],
)
def test_exhaustive_all_2pow10_inputs(builder) -> None:
    """Exhaustively verify ALL 2^10 - 1 = 1,023 nonzero 10-bit inputs (n_p=4)."""
    spec = ProblemSpecInvSqrt.for_n_p(4)
    assert spec.input_bits == 10
    circ = builder(spec)
    all_10bit = np.arange(1, 1 << 10, dtype=np.uint64)
    res = verify_circuit(circ, x_values=all_10bit)
    assert res.num_inputs_tested == 1023
    assert res.clean_uncompute is True
    assert res.dirty_free_count == 0
    assert res.failed_and_count == 0
    assert res.failed_and_dag_count == 0
    assert res.input_restore_failures == 0
    assert res.passed is True
    assert res.max_rel_err < spec.rel_tol


@pytest.mark.parametrize(
    "builder",
    [
        build_baseline_qrom_newton,
        build_opt_piecewise_linear_clz,
        build_opt_quadratic_karatsuba,
    ],
)
def test_exhaustive_np6_all_11532_inputs(builder) -> None:
    """Exhaustively verify ALL 11,532 inputs at proxy scale n_p=6 (14-bit input)."""
    spec = ProblemSpecInvSqrt.for_n_p(6)
    circ = builder(spec)
    res = verify_circuit(circ)
    assert res.exhaustive is True
    assert res.num_inputs_tested == 11_532
    assert res.clean_uncompute is True
    assert res.passed is True
    assert res.max_err_over_tol < 1.0


# ---------------------------------------------------------------------------
# 3. Competition Scale n_p=10 (22-bit) & Higher n_p=12 (26-bit) Tests
# ---------------------------------------------------------------------------

def test_np10_optimized_beats_baseline_and_passes() -> None:
    """Verify all 3 circuits at official n_p=10 and confirm >3x C_fusion reduction."""
    spec10 = ProblemSpecInvSqrt.for_n_p(10)
    xs = build_stratified_sample(spec10, count=4096)

    c_base = build_baseline_qrom_newton(spec10)
    c_lin = build_opt_piecewise_linear_clz(spec10)
    c_quad = build_opt_quadratic_karatsuba(spec10)

    r_base = verify_circuit(c_base, x_values=xs)
    r_lin = verify_circuit(c_lin, x_values=xs)
    r_quad = verify_circuit(c_quad, x_values=xs)

    for r in (r_base, r_lin, r_quad):
        assert r.clean_uncompute is True
        assert r.passed is True
        assert r.max_err_over_tol < 1.0

    # Both optimized circuits achieve >3x reduction in C_fusion over baseline!
    assert r_lin.C_fusion < r_base.C_fusion / 3.0
    assert r_quad.C_fusion < r_base.C_fusion / 3.0
    assert r_lin.Q_peak < r_base.Q_peak // 2
    assert r_quad.Q_peak < r_base.Q_peak // 2


@pytest.mark.parametrize(
    "builder",
    [
        build_baseline_qrom_newton,
        build_opt_piecewise_linear_clz,
        build_opt_quadratic_karatsuba,
    ],
)
def test_higher_np12_parameterization(builder) -> None:
    """Verify clean parameterization and accuracy at higher n_p=12 (26-bit input)."""
    spec12 = ProblemSpecInvSqrt.for_n_p(12)
    circ = builder(spec12)
    xs = build_stratified_sample(spec12, count=1024)
    res = verify_circuit(circ, x_values=xs)
    assert res.clean_uncompute is True
    assert res.passed is True


# ---------------------------------------------------------------------------
# 4. Schema Round-Trip & Dirty-Ancilla Negative Test
# ---------------------------------------------------------------------------

def test_json_schema_roundtrip(tmp_path: Path) -> None:
    spec = ProblemSpecInvSqrt.for_n_p(4)
    circ = build_opt_piecewise_linear_clz(spec)
    out = circ.save_json(tmp_path / "circ.json")
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "vqcc-gate-ir-v1"
    assert set(g["op"] for g in raw["gates"]).issubset(VALID_OPS)
    loaded = CircuitIR.load_json(out)
    assert len(loaded.gates) == len(circ.gates)
    res = verify_circuit(loaded)
    assert res.passed and res.clean_uncompute


def test_dirty_ancilla_detection() -> None:
    """Referee MUST catch a dirty ancilla on FREE and fail clean_uncompute."""
    spec = ProblemSpecInvSqrt.for_n_p(4)
    b = CircuitBuilder("dirty_test", "negative_test", spec)
    anc = b.alloc()
    b.x(anc)  # Intentionally leave ancilla dirty!
    b.free(anc)
    circ = b.build()
    res = verify_circuit(circ, x_values=np.array([1, 2, 3], dtype=np.uint64))
    assert res.clean_uncompute is False
    assert res.dirty_free_count > 0
    assert res.passed is False


# ---------------------------------------------------------------------------
# 5. Qualtran Bloq Wrappers & Official kickmix / Kaggle Adapter Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not QUALTRAN_AVAILABLE, reason="qualtran not installed")
def test_qualtran_bloq_wrappers() -> None:
    b_base = BaselineQromNewtonInvSqrtBloq(n_p=10)
    b_lin = OptPiecewiseLinearCLZInvSqrtBloq(n_p=10)
    b_quad = OptQuadraticKaratsubaInvSqrtBloq(n_p=10)

    r_base = qualtran_resource_report(b_base)
    r_lin = qualtran_resource_report(b_lin)
    r_quad = qualtran_resource_report(b_quad)

    assert r_base["qualtran_toffoli_plus_and"] > r_lin["qualtran_toffoli_plus_and"]
    assert r_base["qualtran_toffoli_plus_and"] > r_quad["qualtran_toffoli_plus_and"]
    assert r_lin["qualtran_C_fusion"] < r_base["qualtran_C_fusion"] / 3.0
    assert r_quad["qualtran_C_fusion"] < r_base["qualtran_C_fusion"] / 3.0

    builtin = probe_builtin_qualtran_invsqrt_bloqs(10)
    assert builtin["qualtran_available"] is True
    assert builtin["combined_forward_only_toffoli_plus_and"] > 0


@pytest.mark.skipif(not KICKMIX_AVAILABLE, reason="kickmix not installed")
def test_kickmix_kmb_export_and_64shot_verification(tmp_path: Path) -> None:
    spec = ProblemSpecInvSqrt.for_n_p(4)
    for builder in (build_baseline_qrom_newton, build_opt_piecewise_linear_clz, build_opt_quadratic_karatsuba):
        circ = builder(spec)
        kmx_p = export_kmx(circ, tmp_path / f"{circ.name}.kmx")
        kmb_p, sha = export_kmb(circ, tmp_path / f"{circ.name}.kmb")
        assert kmx_p.exists() and kmb_p.exists() and len(sha) == 64
        km_res = verify_with_kickmix(circ, shots_per_x=64)
        assert km_res["passed"] is True
        assert km_res["failed_shots"] == 0
        assert km_res["num_qubits"] == circ.peak_qubits()


def test_kaggle_adapter_graceful_status(tmp_path: Path) -> None:
    status = inspect_kaggle_data_dir(tmp_path / "nonexistent_data")
    assert status["verifier_found"] is False
    spec = ProblemSpecInvSqrt.for_n_p(4)
    circ = build_opt_piecewise_linear_clz(spec)
    out = run_official_kaggle_verifier(circ, data_dir=tmp_path / "nonexistent_data")
    assert out["status"] == "awaiting_kaggle_data"
