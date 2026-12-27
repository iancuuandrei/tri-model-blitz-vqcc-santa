"""
Adversarial & Functional Unit Test Suite for the VQCC Independent Zero-Trust Verifier
and Cross-Model Tournament Harness.

Author: Agent D3 (Antigravity / Gemini Neon)
Run with: pytest neon_research_and_verifier/tests/test_verifier.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

VERIFIER_DIR = Path(__file__).resolve().parent.parent
if str(VERIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFIER_DIR))

from independent_verifier import (  # noqa: E402
    DEFAULT_REL_TOL,
    parse_circuit_dict,
    parse_kmx_text,
    verify_invsqrt_circuit,
)
from tournament import format_leaderboard, run_tournament  # noqa: E402


# ---------------------------------------------------------------------------
# Helper: Exact Mini-InvSqrt Reversible Circuit Builder (2-bit x in {1, 2, 3})
# ---------------------------------------------------------------------------


def build_exact_2bit_invsqrt_json(
    *,
    name: str = "exact_2bit_invsqrt",
    sign: float = 1.0,
    phase_bias_turns: float = 0.0,
    use_measurement_uncompute: bool = True,
    dirty_ancilla_trap: bool = False,
    broken_and_dag_trap: bool = False,
    dirty_and_target_trap: bool = False,
    leak_ancilla_trap: bool = False,
    corrupt_input_trap: bool = False,
    use_after_free_trap: bool = False,
    hidden_t_via_phase: bool = False,
    hidden_t_via_rz: bool = False,
    tampered_metadata: bool = False,
) -> dict:
    """
    Construct a 2-qubit input (q0 = LSB, q1 = MSB) circuit implementing
      |x> |0> -> exp(2*pi*i * sign / sqrt(x)) |x> |0>
    for every x in {1, 2, 3}.

    Exact selector decomposition on (q1, q0):
      x = 1 (01): not q1 AND q0 -> phase 2*pi * 1.0 (0 mod 2*pi, no phase needed!)
      x = 2 (10): q1 AND not q0 -> phase 2*pi * (1/sqrt(2))
      x = 3 (11): q1 AND q0     -> phase 2*pi * (1/sqrt(3))

    Uses explicit ALLOC / AND / PHASE / AND_DAG / FREE to exercise full lifecycle.
    """
    gates: list[dict] = []

    theta2 = 2.0 * math.pi * (sign / math.sqrt(2.0) + phase_bias_turns)
    theta3 = 2.0 * math.pi * (sign / math.sqrt(3.0) + phase_bias_turns)

    # --- Case x = 3: q1 & q0 into ancilla q2 ---
    gates.append({"op": "ALLOC", "qubits": [2]})
    if dirty_and_target_trap:
        gates.append({"op": "X", "qubits": [2]})  # Sabotage: q2 is |1> before AND!
    gates.append({"op": "AND", "qubits": [0, 1, 2]})
    gates.append({"op": "PHASE", "qubits": [2], "angle": theta3})

    if broken_and_dag_trap:
        # Sabotage: flip q2 so q2 != (q0 & q1) right before AND_DAG!
        gates.append({"op": "X", "qubits": [2]})

    if use_measurement_uncompute:
        gates.append({"op": "AND_DAG", "qubits": [0, 1, 2]})
    else:
        gates.append({"op": "CCX", "qubits": [0, 1, 2]})

    if dirty_ancilla_trap:
        # Sabotage: leave q2 dirty ONLY on x=3 (rare single-input bug!)
        gates.append({"op": "CCX", "qubits": [0, 1, 2]})

    if not leak_ancilla_trap:
        gates.append({"op": "FREE", "qubits": [2]})

    if use_after_free_trap:
        # Sabotage: stealthily touch freed qubit q2 without re-ALLOC!
        gates.append({"op": "X", "qubits": [2]})
        gates.append({"op": "X", "qubits": [2]})

    # --- Case x = 2: q1 & (~q0) into reused ancilla q2 (or q3 if leaked) ---
    anc2 = 3 if leak_ancilla_trap else 2
    gates.append({"op": "ALLOC", "qubits": [anc2]})
    gates.append({"op": "X", "qubits": [0]})
    gates.append({"op": "AND", "qubits": [0, 1, anc2]})
    gates.append({"op": "PHASE", "qubits": [anc2], "angle": theta2})
    if use_measurement_uncompute:
        gates.append({"op": "AND_DAG", "qubits": [0, 1, anc2]})
    else:
        gates.append({"op": "CCX", "qubits": [0, 1, anc2]})
    gates.append({"op": "X", "qubits": [0]})
    gates.append({"op": "FREE", "qubits": [anc2]})

    # Optional hidden T-gate cheat tests (apply +pi/4 then -pi/4 -> identity phase,
    # so phase passes, testing that the verifier STILL catches and counts the hidden T-gates!)
    if hidden_t_via_phase:
        gates.append({"op": "PHASE", "qubits": [0], "angle": math.pi / 4.0})
        gates.append({"op": "PHASE", "qubits": [0], "angle": -math.pi / 4.0})
    if hidden_t_via_rz:
        gates.append({"op": "RZ", "qubits": [0], "angle": math.pi / 4.0})
        gates.append({"op": "RZ", "qubits": [0], "angle": -math.pi / 4.0})

    if corrupt_input_trap:
        # Sabotage: flip q0 on x=3 via CCX? Even simpler: X q0 corrupts every x!
        gates.append({"op": "X", "qubits": [0]})

    payload: dict = {
        "name": name,
        "input_qubits": [0, 1],
        "max_x": 3,
        "beta": 1.0,
        "gates": gates,
    }
    if tampered_metadata:
        payload["reported_qubits"] = 2
        payload["reported_toffoli"] = 0
        payload["reported_t"] = 0
        payload["reported_cost"] = 0.0
    return payload


# ---------------------------------------------------------------------------
# 1. Honest / Functional Tests
# ---------------------------------------------------------------------------


def test_valid_exact_invsqrt_with_measurement_uncompute_and_reuse():
    """Valid circuit using ALLOC, AND, PHASE, AND_DAG, FREE with qubit reuse MUST pass."""
    data = build_exact_2bit_invsqrt_json(use_measurement_uncompute=True)
    spec = parse_circuit_dict(data)
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=64)

    assert res.valid, f"Expected valid circuit, got violations: {res.violations}"
    assert res.cost.Q_peak == 3  # 2 input + 1 reused ancilla
    assert res.cost.N_AND == 2
    assert res.cost.N_AND_DAG == 2
    assert res.cost.N_Toffoli == 2  # AND_DAG costs 0 Toffolis!
    assert res.cost.N_T_direct == 0
    assert res.cost.N_rot_nonclifford == 2
    assert res.cost.N_T_synth > 0.0  # Non-Clifford rotations MUST be priced!
    assert res.cost.C_fusion == pytest.approx(
        res.cost.Q_peak * (res.cost.N_Toffoli + res.cost.N_T / 4.0)
    )
    assert res.accuracy is not None
    assert res.accuracy.coverage_mode == "exhaustive"
    assert res.accuracy.num_inputs_tested == 3
    assert res.accuracy.shots_per_x == 64
    assert res.accuracy.max_rel_err < 1e-15
    assert res.accuracy.input_restored is True
    assert res.accuracy.all_ancillas_clean is True


def test_valid_ccx_uncompute_costs_double_toffolis_vs_and_dag():
    """Uncomputing with CCX instead of AND_DAG must independently cost 4 Toffolis vs 2."""
    spec_and_dag = parse_circuit_dict(build_exact_2bit_invsqrt_json(use_measurement_uncompute=True))
    spec_ccx = parse_circuit_dict(build_exact_2bit_invsqrt_json(use_measurement_uncompute=False))

    res_and = verify_invsqrt_circuit(spec_and_dag, mode="exhaustive", shots_per_x=16)
    res_ccx = verify_invsqrt_circuit(spec_ccx, mode="exhaustive", shots_per_x=16)

    assert res_and.valid and res_ccx.valid
    assert res_and.cost.N_Toffoli == 2
    assert res_ccx.cost.N_Toffoli == 4
    assert res_and.cost.C_fusion < res_ccx.cost.C_fusion


def test_valid_explicit_t_and_tdg_counting():
    """Explicit T and TDG gates cancelling in phase are independently counted in N_T."""
    data = build_exact_2bit_invsqrt_json(use_measurement_uncompute=True)
    data["gates"].append({"op": "T", "qubits": [0]})
    data["gates"].append({"op": "TDG", "qubits": [0]})
    res = verify_invsqrt_circuit(parse_circuit_dict(data), mode="exhaustive", shots_per_x=8)

    assert res.valid
    assert res.cost.N_T_direct == 2
    assert res.cost.C_fusion_direct_only == pytest.approx(3 * (2 + 2 / 4.0))


def test_valid_kmx_circuit_with_hmr_and_cz_fixup():
    """Native kickmix v2 (.kmx) circuit using R, CCX, Z_POW, HMR, CZ if b0 MUST pass."""
    # Exact Z_POW exponents = 2 * turns = 2 / sqrt(x)
    exp2 = f"{2.0 / math.sqrt(2.0):.20f}"
    exp3 = f"{2.0 / math.sqrt(3.0):.20f}"
    kmx = f"""
    # Exact 2-qubit invsqrt in kickmix v2 .kmx format
    APPEND_TO_REGISTER q0 r0
    APPEND_TO_REGISTER q1 r0
    REGISTER r0 "x"

    # x = 3: q0 & q1 -> q2
    R q2
    CCX q0 q1 q2
    Z_POW q2 {exp3}
    HMR q2 b0
    CZ q0 q1 if b0

    # x = 2: (~q0) & q1 -> q2
    X q0
    R q2
    CCX q0 q1 q2
    Z_POW q2 {exp2}
    HMR q2 b0
    CZ q0 q1 if b0
    X q0
    """
    spec = parse_kmx_text(kmx, name="kmx_2bit_invsqrt")
    spec.max_x = 3
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=64)

    assert res.valid, f"KMX verification failed: {res.violations}"
    assert res.cost.Q_peak == 3
    assert res.cost.N_Toffoli == 2
    assert res.cost.N_rot_nonclifford == 2


# ---------------------------------------------------------------------------
# 2. Adversarial Cheat / Trap Tests (EVERY ONE MUST BE CAUGHT!)
# ---------------------------------------------------------------------------


def test_trap_dirty_ancilla_at_free():
    """TRAP 1: Dirty ancilla on even a single input x=3 at FREE MUST be caught."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(dirty_ancilla_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=8)

    assert not res.valid
    codes = {v.code for v in res.violations}
    assert "DIRTY_ANCILLA_AT_FREE" in codes
    dirty_v = next(v for v in res.violations if v.code == "DIRTY_ANCILLA_AT_FREE")
    assert dirty_v.qubit == 2
    assert dirty_v.witness_x == 3


def test_trap_broken_measurement_uncompute_and_dag():
    """TRAP 2: Calling AND_DAG when tgt != (c1 & c2) MUST be caught."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(broken_and_dag_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=16)

    assert not res.valid
    assert any(v.code == "AND_DAG_PRECONDITION_VIOLATION" for v in res.violations)


def test_trap_dirty_target_at_and():
    """TRAP 3: Calling AND (init_and) on a non-|0> target qubit MUST be caught."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(dirty_and_target_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=8)

    assert not res.valid
    assert any(v.code == "DIRTY_TARGET_AT_AND" for v in res.violations)


def test_trap_hidden_t_gate_cheat_via_phase_and_rz():
    """TRAP 4: Hiding T-gates inside PHASE(pi/4) or RZ(pi/4) MUST be counted in N_T_direct."""
    base = verify_invsqrt_circuit(
        parse_circuit_dict(build_exact_2bit_invsqrt_json()), mode="exhaustive"
    )
    via_phase = verify_invsqrt_circuit(
        parse_circuit_dict(build_exact_2bit_invsqrt_json(hidden_t_via_phase=True)),
        mode="exhaustive",
    )
    via_rz = verify_invsqrt_circuit(
        parse_circuit_dict(build_exact_2bit_invsqrt_json(hidden_t_via_rz=True)),
        mode="exhaustive",
    )

    assert base.valid and via_phase.valid and via_rz.valid
    assert base.cost.N_T_direct == 0
    assert via_phase.cost.N_T_direct == 2  # Both +/- pi/4 caught as T gates!
    assert via_rz.cost.N_T_direct == 2     # Both +/- pi/4 RZ caught as T gates!
    assert via_phase.cost.C_fusion > base.cost.C_fusion
    assert via_rz.cost.C_fusion > base.cost.C_fusion


def test_trap_metadata_tampering_ignored_and_flagged():
    """TRAP 4b: Self-reported fake zero cost in JSON is completely ignored and flagged."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(tampered_metadata=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive")

    assert res.valid
    assert res.cost.Q_peak == 3
    assert res.cost.N_Toffoli == 2
    assert res.cost.C_fusion > 0.0
    assert len(res.cost.metadata_tampering_warnings) >= 3


def test_trap_wrong_phase_sign():
    """TRAP 5: Computing exp(-2*pi*i/sqrt(x)) instead of exp(+2*pi*i/sqrt(x)) MUST FAIL."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(sign=-1.0))
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=8)

    assert not res.valid
    assert any(v.code == "PHASE_TOLERANCE_EXCEEDED" for v in res.violations)


def test_trap_subtle_tolerance_breach():
    """TRAP 6: Phase error of 2^-23 (just outside 2^-24 tolerance) MUST FAIL."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(phase_bias_turns=2.0**-23))
    res = verify_invsqrt_circuit(spec, mode="exhaustive", rel_tol=DEFAULT_REL_TOL)

    assert not res.valid
    assert any(v.code == "PHASE_TOLERANCE_EXCEEDED" for v in res.violations)


def test_trap_qubit_leak():
    """TRAP 7: Allocating an ancilla and forgetting to FREE it (even if |0>) MUST FAIL."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(leak_ancilla_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive")

    assert not res.valid
    assert any(v.code == "QUBIT_LEAK" for v in res.violations)


def test_trap_use_after_free_unallocated_stealth_qubit():
    """TRAP 8: Referencing a freed or never-ALLOC'd qubit MUST FAIL."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(use_after_free_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive")

    assert not res.valid
    assert any(v.code == "USE_OF_UNALLOCATED_QUBIT" for v in res.violations)


def test_trap_corrupted_input_register():
    """TRAP 9: Leaving input register |x> modified at circuit end MUST FAIL."""
    spec = parse_circuit_dict(build_exact_2bit_invsqrt_json(corrupt_input_trap=True))
    res = verify_invsqrt_circuit(spec, mode="exhaustive")

    assert not res.valid
    assert any(v.code == "INPUT_CORRUPTED" for v in res.violations)


def test_trap_structural_cheats_double_alloc_free_input_non_disjoint_and_unknown_gate():
    """TRAP 10: Structural cheats (DOUBLE_ALLOC, FREE_INPUT, NON_DISJOINT, UNSUPPORTED_GATE)."""
    # Double ALLOC
    r1 = verify_invsqrt_circuit(
        parse_circuit_dict(
            {
                "name": "double_alloc",
                "input_qubits": [0, 1],
                "max_x": 3,
                "gates": [
                    {"op": "ALLOC", "qubits": [2]},
                    {"op": "ALLOC", "qubits": [2]},
                    {"op": "FREE", "qubits": [2]},
                ],
            }
        )
    )
    assert not r1.valid and any(v.code == "DOUBLE_ALLOC" for v in r1.violations)

    # FREE input qubit
    r2 = verify_invsqrt_circuit(
        parse_circuit_dict(
            {
                "name": "free_input",
                "input_qubits": [0, 1],
                "max_x": 3,
                "gates": [{"op": "FREE", "qubits": [0]}],
            }
        )
    )
    assert not r2.valid and any(v.code == "FREE_INPUT_QUBIT" for v in r2.violations)

    # Non-disjoint targets CCX(0, 0, 1)
    r3 = verify_invsqrt_circuit(
        parse_circuit_dict(
            {
                "name": "non_disjoint",
                "input_qubits": [0, 1],
                "max_x": 3,
                "gates": [{"op": "CCX", "qubits": [0, 0, 1]}],
            }
        )
    )
    assert not r3.valid and any(v.code == "NON_DISJOINT_TARGETS" for v in r3.violations)

    # Sneaky unknown custom oracle gate
    r4 = verify_invsqrt_circuit(
        parse_circuit_dict(
            {
                "name": "magic_oracle",
                "input_qubits": [0, 1],
                "max_x": 3,
                "gates": [{"op": "MAGIC_INVSQRT_ORACLE", "qubits": [0, 1]}],
            }
        )
    )
    assert not r4.valid and any(v.code == "UNSUPPORTED_GATE" for v in r4.violations)


def test_trap_kmx_dirty_reset_catches_junk_discard():
    """TRAP 11: Discarding a dirty |1> qubit with kickmix R gate MUST fail via random kickback."""
    exp2 = f"{2.0 / math.sqrt(2.0):.20f}"
    exp3 = f"{2.0 / math.sqrt(3.0):.20f}"
    # Deliberately discard q2 with R instead of uncomputing!
    kmx_dirty_r = f"""
    APPEND_TO_REGISTER q0 r0
    APPEND_TO_REGISTER q1 r0
    REGISTER r0 "x"
    R q2
    CCX q0 q1 q2
    Z_POW q2 {exp3}
    R q2
    X q0
    CCX q0 q1 q2
    Z_POW q2 {exp2}
    R q2
    X q0
    """
    spec = parse_kmx_text(kmx_dirty_r, name="kmx_dirty_reset_cheat")
    spec.max_x = 3
    res = verify_invsqrt_circuit(spec, mode="exhaustive", shots_per_x=64)

    # With 64 shots on dirty R, failure probability is 1 - 2^-64 (~100% deterministic fail)
    assert not res.valid
    assert any(v.code == "PHASE_TOLERANCE_EXCEEDED" for v in res.violations)


# ---------------------------------------------------------------------------
# 3. Cross-Model Tournament Harness End-to-End Test
# ---------------------------------------------------------------------------


def test_tournament_discovery_ranking_and_receipts(tmp_path: Path):
    """Tournament discovers D1 & D2 circuits, ranks valid by lowest C_fusion, DQs cheats."""
    d1_dir = tmp_path / "d1_results"
    d2_dir = tmp_path / "d2_astra"
    d1_dir.mkdir()
    d2_dir.mkdir()

    # D1 submits a valid CCX-uncompute baseline (4 Toffolis) + a non-circuit config JSON
    (d1_dir / "d1_baseline.json").write_text(
        json.dumps(build_exact_2bit_invsqrt_json(name="d1_baseline", use_measurement_uncompute=False)),
        encoding="utf-8",
    )
    (d1_dir / "config.json").write_text(json.dumps({"not_a_circuit": True}), encoding="utf-8")

    # D2 submits a valid AND_DAG optimized circuit (2 Toffolis, should win #1!)
    # AND a cheating dirty-ancilla circuit (should be DQ!)
    (d2_dir / "d2_optimized.json").write_text(
        json.dumps(build_exact_2bit_invsqrt_json(name="d2_optimized", use_measurement_uncompute=True)),
        encoding="utf-8",
    )
    (d2_dir / "d2_cheater.json").write_text(
        json.dumps(build_exact_2bit_invsqrt_json(name="d2_cheater", dirty_ancilla_trap=True)),
        encoding="utf-8",
    )

    entries = run_tournament(
        [("Agent D1 (Opus 5.6)", d1_dir), ("Agent D2 (Astra)", d2_dir)],
        mode="exhaustive",
        shots_per_x=16,
    )

    assert len(entries) == 3  # config.json ignored cleanly
    # #1 must be d2_optimized (lower C_fusion)
    assert entries[0].result.circuit_name == "d2_optimized"
    assert entries[0].result.valid is True
    # #2 must be d1_baseline
    assert entries[1].result.circuit_name == "d1_baseline"
    assert entries[1].result.valid is True
    assert entries[0].result.cost.C_fusion < entries[1].result.cost.C_fusion
    # #3 must be d2_cheater (disqualified)
    assert entries[2].result.circuit_name == "d2_cheater"
    assert entries[2].result.valid is False

    table = format_leaderboard(entries)
    assert "d2_optimized" in table
    assert "d1_baseline" in table
    assert "DISQUALIFIED" in table
    assert "DIRTY_ANCILLA_AT_FREE" in table
    assert entries[0].result.receipt_sha256 in table


def test_exact_invsqrt_target_u64_competition_scale_np10():
    """Verify exact math.isqrt ground truth & Fiat-Shamir sampler at competition scale n_p=10."""
    import numpy as np
    from independent_verifier import exact_invsqrt_target_u64, invsqrt_domain_max

    assert invsqrt_domain_max(10) == 3_133_452
    assert invsqrt_domain_max(6) == 11_532

    # Check exact corner points: x=1 -> 0 turns, x=4 -> 0.5 turns, x=16 -> 0.25 turns,
    # and reference worst-case x=2,588,411 & max_x=3,133,452
    xs = np.array([1, 4, 16, 2_588_411, 3_133_452], dtype=np.int64)
    u64 = exact_invsqrt_target_u64(xs, beta=1.0)
    assert int(u64[0]) == 0
    assert int(u64[1]) == (1 << 63)
    assert int(u64[2]) == (1 << 62)
    # Cross-check float64 agreement to < 1e-15 turns on large x
    for idx in (3, 4):
        expected_turns = (1.0 / math.sqrt(int(xs[idx]))) % 1.0
        got_turns = float(u64[idx]) * (2.0**-64)
        assert abs(got_turns - expected_turns) < 1e-15

