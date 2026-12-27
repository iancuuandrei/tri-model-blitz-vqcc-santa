"""
Comprehensive unit & integration test suite for DFTHCSOS QROAM `Angles_k` compiler & verifier.
"""

from __future__ import annotations

from pathlib import Path
import sys

import kickmix as km
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from femoco_model import (
    FEMOCO_EPS_MAX,
    FEMOCO_EGAP_FLOOR,
    FEMOCO_LAMBDA_FLOOR,
    build_balanced_tree,
    build_path_tree,
    canonicalize_vector_signs_for_path,
    decode_angles,
    evaluate_dfthc_physics,
    extract_givens_angles,
    generate_synthetic_femoco,
    get_all_ideal_vectors,
    load_femoco_instance,
    quantize_angles,
    tree_majorana_coefficients,
)
from qroam_compiler import (
    compile_angles_batch,
    compile_angles_family,
    emit_berry_phase_unlookup,
    emit_binary_to_unary,
    emit_pruned_qrom_tree,
    emit_unary_to_binary,
    f2_affine_column_basis_reduce,
    greedy_column_xor_cse,
)
from dfthcsos_verifier import verify_angles_kmb_family


# ---------------------------------------------------------------------------
# 1. Physics & Givens Tree Exactness Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tree_kind", ["path", "balanced"])
def test_givens_tree_exact_roundtrip(tree_kind: str):
    rng = np.random.default_rng(1234)
    N = 20
    edges = build_path_tree(N) if tree_kind == "path" else build_balanced_tree(N)
    raw = rng.standard_normal((50, N))
    # Include sparse edge cases (zero leaves, single-entry vectors, negative root)
    raw[0] = 0.0
    raw[0, 0] = -1.0
    raw[1] = 0.0
    raw[1, 7] = -1.0
    raw[2, 10:] = 0.0
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    vecs = raw / norms

    angles = extract_givens_angles(N, edges, vecs)
    rebuilt = tree_majorana_coefficients(N, edges, angles)
    np.testing.assert_allclose(rebuilt, vecs, atol=1e-13, rtol=1e-13)


def test_z2_canonical_path_gauge_forces_msb_zero():
    rng = np.random.default_rng(5678)
    N = 32
    edges = build_path_tree(N)
    raw = rng.standard_normal((200, N))
    raw[5, 20:] = 0.0  # sparse tail
    raw[6, :] = 0.0
    raw[6, 0] = -1.0
    vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    canon = canonicalize_vector_signs_for_path(vecs)
    # Outer products u u^T must be IDENTICAL!
    for i in range(len(vecs)):
        np.testing.assert_allclose(np.outer(canon[i], canon[i]), np.outer(vecs[i], vecs[i]), atol=1e-14)

    angles = extract_givens_angles(N, edges, canon)
    # Every angle must lie in [0, pi] (modulo tiny floating-point tolerance)
    assert np.all(angles >= -1e-12)
    assert np.all(angles <= np.pi + 1e-12)

    beta = 10
    q = quantize_angles(angles, beta, clamp_half_turn=True)
    # MSB (bit beta - 1) MUST be identically 0 across all 200 vectors and all 31 edges!
    assert np.all((q >> (beta - 1)) == 0)

    # Decoded outer products stay within quantization noise
    rebuilt = tree_majorana_coefficients(N, edges, decode_angles(q, beta))
    errs = [np.linalg.norm(np.outer(rebuilt[i], rebuilt[i]) - np.outer(vecs[i], vecs[i])) for i in range(len(vecs))]
    assert max(errs) < 0.02


# ---------------------------------------------------------------------------
# 2. Low-Level Kickmix Primitives: Binary<->Unary, Berry Phase Unlookup, Pruned QROM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [1, 2, 3, 4])
def test_binary_to_unary_and_zero_toffoli_inverse(h: int):
    b = km.CircuitBuilder()
    sel = b.create_quantum_register(h, "sel")
    anc = list(b.alloc_qubits((1 << h) - h)) if (1 << h) > h else []
    u = list(sel) + anc
    emit_binary_to_unary(b, u, h)
    c_fwd = b.finish_circuit()
    assert c_fwd.operation_statistics().num_toffoli_like == (1 << h) - h - 1

    # Now build roundtrip with measurement-based inverse
    b2 = km.CircuitBuilder()
    sel2 = b2.create_quantum_register(h, "sel")
    anc2 = list(b2.alloc_qubits((1 << h) - h)) if (1 << h) > h else []
    u2 = list(sel2) + anc2
    emit_binary_to_unary(b2, u2, h)
    # Apply Z to u2[k] conditionally via simple test, then uncompute
    emit_unary_to_binary(b2, u2, h)
    if anc2:
        b2.free(anc2)
    c_rt = b2.finish_circuit()
    # Inverse MUST cost ZERO extra Toffolis!
    assert c_rt.operation_statistics().num_toffoli_like == (1 << h) - h - 1
    assert c_rt.operation_statistics()["Z_POW"] == 0

    # Verify across ALL 2^h inputs x 64 random HMR trajectories
    n_vals = 1 << h
    sim = km.Simulator(batch_size=n_vals * 64, seed=42)
    sim.use_same_registers_as(c_rt)
    for v in range(n_vals):
        for s in range(64):
            sim.write_within_shot("sel", v * 64 + s, v)
    sim.do(c_rt)
    assert sim.read_phase_flipped_across_shots(out=int) == 0
    for v in range(n_vals):
        for s in range(64):
            assert sim.read_within_shot("sel", v * 64 + s, out=int) == v
    for q in anc2:
        assert sim.read_across_shots(q, out=int) == 0


@pytest.mark.parametrize("n_sel,A,h", [(4, 11, 2), (5, 25, 2), (5, 25, 3), (6, 45, 3), (4, 13, 0)])
def test_berry_phase_unlookup_exact(n_sel: int, A: int, h: int):
    rng = np.random.default_rng(100 + n_sel * 10 + h)
    target_phases = [int(x) for x in rng.integers(0, 2, size=A)]

    b = km.CircuitBuilder()
    sel = b.create_quantum_register(n_sel, "selection")
    pbits = list(b.alloc_bits(A))
    for a, p in enumerate(target_phases):
        b.bit_store(pbits[a], bool(p))
    emit_berry_phase_unlookup(b, list(sel), pbits, A, h)
    b.free(pbits)
    c = b.finish_circuit()
    assert c.operation_statistics()["Z_POW"] == 0

    sim = km.Simulator(batch_size=A * 32, seed=999)
    sim.use_same_registers_as(c)
    for a in range(A):
        for s in range(32):
            sim.write_within_shot("selection", a * 32 + s, a)
    sim.do(c)

    flipped = sim.read_phase_flipped_across_shots(out=int)
    for a in range(A):
        for s in range(32):
            idx = a * 32 + s
            assert ((flipped >> idx) & 1) == target_phases[a]
            assert sim.read_within_shot("selection", idx, out=int) == a
    # All workspace qubits clean
    for qid in range(n_sel, c.num_qubits):
        assert sim.read_across_shots(km.q(qid), out=int) == 0


def test_pruned_qrom_tree_saves_toffolis_on_constant_subtrees():
    # Table of length 16 with constant halves / quarters
    table = [5, 5, 5, 5, 0, 0, 0, 0, 11, 11, 3, 7, 0, 0, 0, 0]
    b = km.CircuitBuilder()
    sel = b.create_quantum_register(4, "selection")
    tgt = b.create_quantum_register(4, "target")
    pruned = emit_pruned_qrom_tree(b, list(sel), list(tgt), table, use_tree_dp_cnot=True)
    c = b.finish_circuit()
    assert pruned > 0
    # Full 16-entry unary costs 14 Toffolis; pruned must be strictly much smaller!
    assert c.operation_statistics().num_toffoli_like <= 6

    # Verify exact XOR on arbitrary initial target state z!
    rng = np.random.default_rng(77)
    zs = [int(x) for x in rng.integers(0, 16, size=16)]
    sim = km.Simulator(batch_size=16 * 16, seed=77)
    sim.use_same_registers_as(c)
    for a in range(16):
        for s in range(16):
            sim.write_within_shot("selection", a * 16 + s, a)
            sim.write_within_shot("target", a * 16 + s, zs[a])
    sim.do(c)
    assert sim.read_phase_flipped_across_shots(out=int) == 0
    for a in range(16):
        for s in range(16):
            assert sim.read_within_shot("target", a * 16 + s, out=int) == (zs[a] ^ table[a])
            assert sim.read_within_shot("selection", a * 16 + s, out=int) == a
    for qid in range(8, c.num_qubits):
        assert sim.read_across_shots(km.q(qid), out=int) == 0


# ---------------------------------------------------------------------------
# 3. Exhaustive Bit-Exact XOR Verification of All Variants on Arbitrary Non-Zero |z>
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["v0_unary_qrom", "v1_selectswap_128cap", "v2_gray_bitplane_cse"])
@pytest.mark.parametrize(
    "A,n_sel,J,beta,max_q",
    [
        (45, 6, 2, 6, 128),    # Triggers clean_1swap lambda=4 or 8!
        (95, 7, 4, 8, 128),    # Triggers clean_2swap lambda=2 or 4!
        (128, 7, 3, 7, 128),   # Exact power-of-2 triggers Gray code!
        (60, 6, 5, 10, 128),   # Wide output near cap -> triggers clean_2swap lambda=2!
    ],
)
def test_compile_angles_batch_bit_exact_arbitrary_z(
    variant: str, A: int, n_sel: int, J: int, beta: int, max_q: int
):
    rng = np.random.default_rng(2026 + A * 7 + J * 13 + beta)
    W = J * beta
    # Include correlated/linearly-dependent columns AND constant columns to test F2 CSE!
    mat = rng.integers(0, 2, size=(A, W), dtype=np.uint8)
    mat[:, 0] = 0                          # constant 0
    mat[:, 1] = 1                          # constant 1
    if W >= 5:
        mat[:, 3] = mat[:, 2] ^ 1          # affine complement
        mat[:, 4] = mat[:, 2] ^ mat[:, 5 % W]  # linear combo
    table = []
    for a in range(A):
        val = 0
        for b in range(W):
            if mat[a, b]:
                val |= 1 << b
        table.append(val)

    circuit, meta = compile_angles_batch(
        table, n_sel=n_sel, J=J, beta=beta, k=0, variant=variant, max_qubits=max_q
    )
    assert circuit.num_qubits <= max_q
    assert circuit.operation_statistics()["Z_POW"] == 0

    # Verify bit-exact XOR on ALL A addresses with random NON-ZERO initial z and 16 shots each!
    shots = 16
    sim = km.Simulator(batch_size=A * shots, seed=314159)
    sim.use_same_registers_as(circuit)
    init_z = [int(rng.integers(0, 1 << min(beta, 30))) for _ in range(A * J)]
    for a in range(A):
        for s in range(shots):
            idx = a * shots + s
            sim.write_within_shot("selection", idx, a)
            for j in range(J):
                sim.write_within_shot(f"word_{j}", idx, init_z[a * J + j])

    sim.do(circuit)
    assert sim.read_phase_flipped_across_shots(out=int) == 0

    word_mask = (1 << beta) - 1
    for a in range(A):
        for s in range(shots):
            idx = a * shots + s
            assert sim.read_within_shot("selection", idx, out=int) == a
            for j in range(J):
                got = sim.read_within_shot(f"word_{j}", idx, out=int)
                exp_delta = (table[a] >> (j * beta)) & word_mask
                assert got == (init_z[a * J + j] ^ exp_delta)

    # All workspace qubits clean!
    for qid in range(n_sel + W, circuit.num_qubits):
        assert sim.read_across_shots(km.q(qid), out=int) == 0


# ---------------------------------------------------------------------------
# 4. End-to-End Scaled DF-THC-SOS Verification + Negative Tamper / Failure Tests
# ---------------------------------------------------------------------------


def test_end_to_end_scaled_dfthcsos_all_variants_and_dropin_loader(tmp_path: Path):
    # Compact synthetic instance (N=16, R=8, B=14, C=4 -> A=128, n_sel=7) so SelectSwap triggers!
    inst = generate_synthetic_femoco(N=16, eta=20, R=8, B=14, C=4, target_exact_eps2=0.006, seed=42)
    # Test NPZ drop-in roundtrip!
    npz_path = tmp_path / "mini_femoco.npz"
    np.savez(
        npz_path,
        h1=inst.h1,
        h2=inst.h2,
        S0=inst.S0,
        beta1_0=inst.beta1_0,
        eta=inst.eta,
        E_upper=inst.E_upper,
        u_two_body=inst.u_two_body,
        w=inst.w,
        W=inst.W,
    )
    loaded = load_femoco_instance(npz_path)
    assert loaded.N == inst.N and loaded.R == inst.R and loaded.B == inst.B and loaded.C == inst.C

    results = {}
    for var in ("v0_unary_qrom", "v1_selectswap_128cap", "v2_gray_bitplane_cse", "v3_sign_magnitude_pruned"):
        out_dir = tmp_path / var
        fam = compile_angles_family(
            loaded, J=2, beta=11, variant=var, out_dir=out_dir,
            use_balanced_tree=(var == "v3_sign_magnitude_pruned"),
        )
        res = verify_angles_kmb_family(
            loaded,
            fam.edges,
            fam.kmb_paths,
            variant=var,
            shots_per_address=64,
            edge_bitwidths=fam.edge_bitwidths,
        )
        assert res.valid, f"{var} failed verification: {res.violations}"
        assert res.Q_ang_max <= 128
        assert res.Z_POW_total == 0
        assert res.physics["eps_1"] <= FEMOCO_EPS_MAX
        assert res.physics["eps_2"] <= FEMOCO_EPS_MAX
        assert res.physics["Lambda"] > FEMOCO_LAMBDA_FLOOR
        assert res.physics["E_gap"] > FEMOCO_EGAP_FLOOR
        results[var] = res

    # Strict improvement checks across the optimization ladder!
    assert results["v1_selectswap_128cap"].T_ang_total_sim < results["v0_unary_qrom"].T_ang_total_sim
    assert results["v2_gray_bitplane_cse"].CNOT_ang_total_2x < results["v1_selectswap_128cap"].CNOT_ang_total_2x
    assert results["v3_sign_magnitude_pruned"].T_ang_total_sim < results["v0_unary_qrom"].T_ang_total_sim
    assert results["v3_sign_magnitude_pruned"].S_dfthcsos_adaptive_givens < results["v1_selectswap_128cap"].S_dfthcsos_adaptive_givens
    assert results["v3_sign_magnitude_pruned"].S_dfthcsos_adaptive_givens < results["v0_unary_qrom"].S_dfthcsos


def test_verifier_rejects_z_pow_and_over_128_qubits(tmp_path: Path):
    inst = generate_synthetic_femoco(N=12, eta=16, R=2, B=8, C=2, target_exact_eps2=0.005, seed=7)
    fam = compile_angles_family(inst, J=3, beta=11, variant="v0_unary_qrom", out_dir=tmp_path / "ok")

    # Inject forbidden Z_POW into Angles_0
    bad_zpow = fam.circuits[0] + km.Circuit("Z_POW q0 0.25")
    bad_list = [bad_zpow] + fam.circuits[1:]
    res_zpow = verify_angles_kmb_family(inst, fam.edges, bad_list, shots_per_address=8)
    assert not res_zpow.valid
    assert any("Z_POW" in v for v in res_zpow.violations)

    # Inject > 128 qubits into Angles_0
    bad_q = fam.circuits[0] + km.Circuit("X q130\nX q130")
    res_q = verify_angles_kmb_family(inst, fam.edges, [bad_q] + fam.circuits[1:], shots_per_address=8)
    assert not res_q.valid
    assert any("exceeds hard cap 128" in v for v in res_q.violations)


def test_verifier_rejects_over_truncated_frobenius_error():
    inst = generate_synthetic_femoco(N=16, eta=20, R=4, B=12, C=4, target_exact_eps2=0.006, seed=42)
    # beta = 4 is way too coarse -> MUST fail eps_1 / eps_2 <= 0.020 Ha!
    fam = compile_angles_family(inst, J=3, beta=4, variant="v0_unary_qrom")
    res = verify_angles_kmb_family(inst, fam.edges, fam.circuits, shots_per_address=8)
    assert not res.valid
    assert res.S_dfthcsos == float("inf")
    assert any("eps_1" in v or "eps_2" in v for v in res.violations)
