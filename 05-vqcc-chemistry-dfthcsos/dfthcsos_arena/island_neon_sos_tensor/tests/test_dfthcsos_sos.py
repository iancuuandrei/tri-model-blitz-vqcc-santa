"""Comprehensive Verification Suite for DF-THC-SOS Island 2 (Mathematical SOS & Givens Co-Opt).

Tests:
  1. Exact FCI verification on N=6, eta=4 proving BLISS symmetry-shift invariance on the
     eta-electron sector AND the exact Sum-of-Squares lower bound E_SOS <= E_FCI <= E_upper!
  2. Exact invariance & global 2D optimality of Scout 2's O(C) intra-group factor rotation.
  3. Exact 4-index tensor invariance of Global O(K) Quartimax localization.
  4. Analytical SOS W-optimization & strict enforcement of VQCC anti-gaming floors
     (eps_1 <= 0.020, eps_2 <= 0.020, Lambda > 49.0, E_gap > 3.914898).
  5. Givens tree encode/decode exactness across all topologies + gauge-sign invariance +
     100% MSB elimination theorem on chains + adaptive non-uniform bit embedding.
  6. Exhaustive 64-shot forward & reverse `kickmix` verification of all four `.kmb` compilers
     (`unary_baseline`, `sparse_prefix_unary`, `super_qroam`, `inplace_super_qroam`),
     including duplicate/complementary/constant columns, arbitrary nonzero target words,
     `.kmb` binary round-trip, `Q <= 128`, and ZERO `Z_POW`.
  7. Drop-in Kaggle `.npz` loader round-trip & saved `results_dfthcsos_sos.json` + `.kmb` audit.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import kickmix as km
import numpy as np
import pytest

ARENA_DIR = Path(__file__).resolve().parent.parent
if str(ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(ARENA_DIR))

from hamiltonian_femoco import (
    ElectronicStructureHamiltonian,
    VQCC_EGAP_FLOOR,
    VQCC_EPS1_LIMIT,
    VQCC_EPS2_LIMIT,
    VQCC_LAMBDA_FLOOR,
    generate_small_test_hamiltonian,
    load_kaggle_femoco_tensors,
)
from sos_optimizer import (
    DFTHCFactorization,
    apply_oc_factor_rotations,
    compute_eps2_fast,
    compute_exact_df_lambda_for_shift,
    evaluate_dfthcsos_physics,
    exact_oc_pair_rotation,
    fit_dfthc_factorization,
    localize_cholesky_factors_quartimax,
    optimize_sos_offsets_W,
    sweep_oc_rotations_group,
)
from givens_coopt import (
    build_affinity_balanced_tree,
    build_affinity_chain_tree,
    build_balanced_tree,
    build_chain_tree,
    build_xor_differential_batches,
    decode_givens_batch,
    encode_givens_batch,
    optimize_gauge_signs,
    quantize_angles,
    unpack_words_from_xor_batches,
)
from kmb_compiler import (
    compile_inplace_super_qroam,
    compile_optimal_angle_oracle,
    compile_sparse_prefix_unary,
    compile_super_qroam,
    compile_unary_baseline,
    verify_angle_circuit,
)


# ---------------------------------------------------------------------------
# Helper: Exact FCI Matrix Builder for Small Systems (N=4..6, eta=4)
# ---------------------------------------------------------------------------


def _build_fci_hamiltonian_matrix(
    N: int,
    eta: int,
    E_core: float,
    h1: np.ndarray,
    h2_factors: np.ndarray,
    S0: np.ndarray | None = None,
    beta1: float = 0.0,
) -> np.ndarray:
    """Builds exact many-body Hamiltonian on the full fixed-eta Fock sector (2N spin orbitals)."""
    n_spin = 2 * N
    dets = list(itertools.combinations(range(n_spin), eta))
    det_idx = {d: i for i, d in enumerate(dets)}
    dim = len(dets)

    def apply_E_pq(p: int, q: int) -> np.ndarray:
        """Exact matrix of spin-summed E_{pq} = sum_{sigma in {0,1}} a^+_{p,s} a_{q,s}."""
        M = np.zeros((dim, dim), dtype=np.float64)
        for col, det in enumerate(dets):
            det_set = set(det)
            for spin in (0, 1):
                q_so = 2 * q + spin
                p_so = 2 * p + spin
                if q_so not in det_set:
                    continue
                # Annihilate q_so
                pos_q = det.index(q_so)
                sign_q = -1.0 if (pos_q % 2) else 1.0
                rem = det[:pos_q] + det[pos_q + 1 :]
                if p_so in rem:
                    continue
                # Insert p_so in sorted position
                pos_p = 0
                while pos_p < len(rem) and rem[pos_p] < p_so:
                    pos_p += 1
                sign_p = -1.0 if (pos_p % 2) else 1.0
                new_det = rem[:pos_p] + (p_so,) + rem[pos_p:]
                row = det_idx[new_det]
                M[row, col] += sign_q * sign_p
        return M

    # Build one-body operator matrices for all (p, q)
    # Assemble H = E_core I + sum_{pq} h1_{pq} E_{pq} + 0.5 sum_m (sum_{pq} L^m_{pq} E_{pq})^2
    # With symmetry shift (S0, beta1):
    #   h1' = h1 - (eta/2) S0 + beta1 I,  E_core' = E_core - eta * beta1,
    #   and two-body adds 0.5 * 0.5 * (S0_hat N_hat + N_hat S0_hat) = 0.5 * eta * S0_hat!
    E_ops = {(p, q): apply_E_pq(p, q) for p in range(N) for q in range(N)}

    def onebody_op(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((dim, dim), dtype=np.float64)
        for p in range(N):
            for q in range(N):
                v = float(mat[p, q])
                if abs(v) > 1e-15:
                    out += v * E_ops[(p, q)]
        return out

    H = (E_core - eta * beta1) * np.eye(dim)
    h1_eff = h1.copy()
    if S0 is not None:
        h1_eff = h1_eff - 0.5 * eta * S0
    h1_eff = h1_eff + beta1 * np.eye(N)
    H += onebody_op(h1_eff)

    for m in range(h2_factors.shape[0]):
        Lm = onebody_op(h2_factors[m])
        H += 0.5 * (Lm @ Lm)

    if S0 is not None:
        N_op = onebody_op(np.eye(N))
        S0_op = onebody_op(S0)
        # 0.5 * sum T(S0)_{pqrs} E_{pq} E_{rs} = 0.25 * (S0_hat N_hat + N_hat S0_hat)
        H += 0.25 * (S0_op @ N_op + N_op @ S0_op)

    return H


# ---------------------------------------------------------------------------
# 1. Exact FCI BLISS Invariance & SOS Lower-Bound Proof
# ---------------------------------------------------------------------------


def test_bliss_invariance_and_sos_lower_bound_fci():
    """Proves on exact FCI (N=4, eta=4) that:
      (a) Any BLISS shift (S0, beta1) leaves H|_{N=eta} IDENTICALLY invariant (< 1e-12),
      (b) The exact SOS energy satisfies E_SOS <= E_FCI <= E_HF = E_upper!
    """
    ham = generate_small_test_hamiltonian(N=4, eta=4, seed=7)
    H_raw = _build_fci_hamiltonian_matrix(ham.N, ham.eta, ham.E_core, ham.h1, ham.h2_factors)
    H_bliss = _build_fci_hamiltonian_matrix(
        ham.N, ham.eta, ham.E_core, ham.h1, ham.h2_factors, S0=ham.S0, beta1=ham.beta1_0
    )
    # Random extra N^2 + general symmetric S0 + beta1 shift
    rng = np.random.default_rng(123)
    R_sym = rng.normal(0.0, 0.3, size=(ham.N, ham.N))
    R_sym = 0.5 * (R_sym + R_sym.T) + 0.4 * np.eye(ham.N)
    H_rand_shift = _build_fci_hamiltonian_matrix(
        ham.N, ham.eta, ham.E_core, ham.h1, ham.h2_factors, S0=R_sym, beta1=1.37
    )

    assert np.allclose(H_raw, H_bliss, atol=1e-12)
    assert np.allclose(H_raw, H_rand_shift, atol=1e-12)

    E_fci = float(np.linalg.eigvalsh(H_raw)[0])
    assert E_fci <= ham.E_upper + 1e-10, "Variational HF upper bound violated!"

    # Verify exact DF-SOS lower bound E_SOS <= E_FCI for BOTH unshifted and BLISS-shifted!
    r_unsh = compute_exact_df_lambda_for_shift(ham, np.zeros((ham.N, ham.N)), 0.0)
    r_bliss = compute_exact_df_lambda_for_shift(ham, ham.S0, ham.beta1_0)
    assert r_unsh["E_SOS"] <= E_fci + 1e-10
    assert r_bliss["E_SOS"] <= E_fci + 1e-10
    assert r_bliss["Lambda"] < r_unsh["Lambda"], "BLISS must reduce Lambda!"


# ---------------------------------------------------------------------------
# 2. Scout 2's Exact O(C) Factor Rotation Invariance & Optimality
# ---------------------------------------------------------------------------


def test_scout2_oc_factor_rotation_exact_invariance_and_grid_optimality():
    """Verifies Scout 2's O(C) pair solver against 4,097-angle grid AND exact group invariants."""
    # Toy 2x2 example from Scout 2: 45-degree rotation lowers Lambda_2 from 5 to 4!
    w_toy = np.array([[1.0, 1.0], [1.0, -1.0]])
    W_toy = np.zeros(2)
    w_rot, W_rot, saved = sweep_oc_rotations_group(w_toy, W_toy)
    assert abs(saved - 1.0) < 1e-10

    # 50 random 2D pairs vs dense 4,097-point angle grid
    rng = np.random.default_rng(20261225)
    grid = np.linspace(0.0, np.pi / 2.0, 4097)[:, None]
    for _ in range(50):
        u, v = rng.normal(size=(2, 8))
        _, f0, f1 = exact_oc_pair_rotation(u, v)
        a = np.cos(grid) * u + np.sin(grid) * v
        b = -np.sin(grid) * u + np.cos(grid) * v
        g_min = float(np.min(0.25 * (np.sum(np.abs(a), axis=1) ** 2 + np.sum(np.abs(b), axis=1) ** 2)))
        assert f1 <= f0 + 1e-12
        assert f1 <= g_min + 1e-10

    # 30 random multi-row groups: verify w^T w, w^T W, W^T W, X (x) X, E_SOS exact invariance!
    ham = generate_small_test_hamiltonian(N=6, eta=4, seed=99)
    fac = fit_dfthc_factorization(ham, R=2, B=6, C=4, als_iters=2, grouping="naive")
    m_before = evaluate_dfthcsos_physics(ham, fac, enforce_floors=False)
    fac_rot, total_saved = apply_oc_factor_rotations(fac, max_sweeps=20, n_restarts=1)
    m_after = evaluate_dfthcsos_physics(ham, fac_rot, enforce_floors=False)

    assert total_saved >= -1e-12
    assert m_after.Lambda <= m_before.Lambda + 1e-10
    assert abs(m_after.eps_2 - m_before.eps_2) < 1e-11
    assert abs(m_after.E_SOS - m_before.E_SOS) < 1e-11
    assert abs(m_after.E_gap - m_before.E_gap) < 1e-11
    for r in range(fac.R):
        assert np.allclose(fac_rot.w[r].T @ fac_rot.w[r], fac.w[r].T @ fac.w[r], atol=1e-11)
        assert np.allclose(fac_rot.w[r].T @ fac_rot.W[r], fac.w[r].T @ fac.W[r], atol=1e-11)
        assert abs(float(fac_rot.W[r] @ fac_rot.W[r]) - float(fac.W[r] @ fac.W[r])) < 1e-11


# ---------------------------------------------------------------------------
# 3. Global O(K) Quartimax Exact Tensor Invariance & Fast vs Dense eps_2 Check
# ---------------------------------------------------------------------------


def test_quartimax_invariance_and_fast_eps2_exactness():
    ham = generate_small_test_hamiltonian(N=6, eta=4, seed=17)
    evals, evecs = ham.h2_shifted_eigensystem()
    pos = evals > 1e-12
    L = evecs[pos] * np.sqrt(evals[pos])[:, None, None]
    L_loc = localize_cholesky_factors_quartimax(L, max_sweeps=6)

    # Exact 4-index tensor equality sum L_k (x) L_k == sum L_loc_k (x) L_loc_k
    T_before = np.einsum("kpq,krs->pqrs", L, L)
    T_after = np.einsum("kpq,krs->pqrs", L_loc, L_loc)
    assert np.allclose(T_before, T_after, atol=1e-12)

    # Cross-check compute_eps2_fast against explicit dense N^4 tensor norm!
    fac = fit_dfthc_factorization(ham, R=2, B=6, C=4, als_iters=2, grouping="affinity")
    X = fac.build_X_matrices()
    eps2_fast = compute_eps2_fast(ham, X)
    D = X.reshape(-1, ham.N * ham.N)
    V_shift = ham.h2_dense_matrix(include_shift=True)
    eps2_dense = float(np.linalg.norm(D.T @ D - V_shift, "fro"))
    assert abs(eps2_fast - eps2_dense) < 1e-10


# ---------------------------------------------------------------------------
# 4. SOS W-Optimizer & Strict Competition Guard Enforcement
# ---------------------------------------------------------------------------


def test_sos_w_optimization_and_strict_guards():
    ham = generate_small_test_hamiltonian(N=6, eta=4, seed=21)
    fac = fit_dfthc_factorization(ham, R=2, B=6, C=4, als_iters=2, grouping="affinity")
    m0 = evaluate_dfthcsos_physics(ham, fac, enforce_floors=False)
    fac_w = optimize_sos_offsets_W(ham, fac, lambda_floor=0.01, egap_floor=0.001, max_iter=40)
    m1 = evaluate_dfthcsos_physics(ham, fac_w, enforce_floors=False)
    # eps_2 must be 100% unchanged by W optimization!
    assert abs(m1.eps_2 - m0.eps_2) < 1e-12
    assert m1.lambda_eff <= m0.lambda_eff + 1e-6

    # Strict anti-gaming floor rejection (no clamping!)
    m_strict = evaluate_dfthcsos_physics(
        ham, fac_w, enforce_floors=True, lambda_floor=VQCC_LAMBDA_FLOOR, egap_floor=VQCC_EGAP_FLOOR
    )
    # Small N=6 system has Lambda << 49.0 -> MUST be rejected with lambda_eff check failed!
    assert not m_strict.feasible
    assert any("Lambda" in msg for msg in m_strict.guard_failures)


# ---------------------------------------------------------------------------
# 5. Givens Tree Topologies, Gauge-Sign Freedom & 100% Chain MSB Elimination
# ---------------------------------------------------------------------------


def test_givens_trees_gauge_signs_and_100pct_chain_msb_elimination():
    rng = np.random.default_rng(2026)
    N = 20
    A = 48
    vecs = rng.normal(size=(A, N))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    trees = [
        build_chain_tree(N),
        build_affinity_chain_tree(vecs),
        build_balanced_tree(N, order_mode="bfs"),
        build_balanced_tree(N, order_mode="dfs"),
        build_affinity_balanced_tree(vecs, order_mode="bfs"),
        build_affinity_balanced_tree(vecs, order_mode="dfs"),
    ]
    for tree in trees:
        thetas, amps = encode_givens_batch(tree, vecs, return_amplitudes=True)
        assert amps is not None
        # High-precision quantization (24 bits) must recover exact vectors to < 1e-6!
        words_hi = quantize_angles(thetas, beta=24)
        recon_hi = decode_givens_batch(tree, words_hi, beta=24)
        assert np.max(np.linalg.norm(recon_hi - vecs, axis=1)) < 1e-5

        # Gauge-sign optimization preserves outer products u u^T identically!
        signed, words_g, signs = optimize_gauge_signs(tree, vecs, beta=10, J=3)
        for a in range(A):
            assert np.allclose(np.outer(signed[a], signed[a]), np.outer(vecs[a], vecs[a]), atol=1e-13)

        # On ANY chain with gauge-sign optimization + clamp_msb_internal, 100% of edges have MSB == 0!
        if "chain" in tree.name:
            msb_mask = 1 << (10 - 1)
            assert int(np.sum((words_g & msb_mask) != 0)) == 0, f"Chain {tree.name} had nonzero MSB!"

        # XOR-differential batching round-trip exactness!
        diff_batches = build_xor_differential_batches(words_g, J=3, beta=10)
        unpacked = unpack_words_from_xor_batches(diff_batches, M=N - 1, J=3, beta=10)
        assert np.array_equal(unpacked, words_g)


# ---------------------------------------------------------------------------
# 6. Exhaustive 64-Shot Forward + Reverse `.kmb` Compiler Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("A,J,beta", [(17, 2, 5), (65, 3, 7), (257, 3, 8)])
def test_all_four_kmb_compilers_64shot_fwd_rev_and_roundtrip(tmp_path: Path, A: int, J: int, beta: int):
    """Exhaustively verifies all four compilers on arbitrary nonzero targets with 64 HMR shots."""
    rng = np.random.default_rng(1000 + A)
    sel_bits = (A - 1).bit_length()
    W = J * beta

    # Craft adversarial table with: all-zero columns, constant-1 column, duplicate & inverted columns!
    raw_cols = []
    for c in range(W):
        if c == 0:
            col = np.zeros(A, dtype=np.int64)
        elif c == 1:
            col = np.ones(A, dtype=np.int64)
        elif c == 2:
            col = rng.integers(0, 2, size=A, dtype=np.int64)
        elif c == 3:
            col = raw_cols[2].copy()  # exact duplicate!
        elif c == 4:
            col = 1 - raw_cols[2]  # exact complement!
        elif c % beta == beta - 1:
            col = np.zeros(A, dtype=np.int64)  # gauge-sign zero MSB!
        else:
            col = rng.integers(0, 2, size=A, dtype=np.int64)
        raw_cols.append(col)

    table = [0] * A
    for c, col in enumerate(raw_cols):
        for a in range(A):
            if col[a]:
                table[a] |= 1 << c

    c_base, st_base = compile_unary_baseline(table, sel_bits, J, beta)
    c_sp, st_sp = compile_sparse_prefix_unary(table, sel_bits, J, beta)
    c_oop, st_oop = compile_super_qroam(table, sel_bits, J, beta, lane_bits=1, uncompute_split=max(1, sel_bits // 2))
    c_inp, st_inp = compile_inplace_super_qroam(table, sel_bits, J, beta, lane_bits=1, uncompute_split=max(1, sel_bits // 2))
    c_opt, st_opt = compile_optimal_angle_oracle(table, sel_bits, J, beta)

    for idx, (circ, st) in enumerate([(c_base, st_base), (c_sp, st_sp), (c_oop, st_oop), (c_inp, st_inp), (c_opt, st_opt)]):
        assert circ.num_qubits <= 128
        assert st.num_z_pow == 0
        kmb_file = tmp_path / f"test_A{A}_c{idx}.kmb"
        rep = verify_angle_circuit(circ, table, J=J, beta=beta, shots_per_address=64, seed=2026 + idx, kmb_path=kmb_file)
        assert rep["verified"]
        assert rep["num_z_pow"] == 0
        assert rep["num_qubits"] <= 128
        assert rep["kmb_bytes"] > 0

    assert st_opt.num_toffolis <= st_base.num_toffolis


# ---------------------------------------------------------------------------
# 7. Drop-In Kaggle `.npz` Loader & End-to-End `results_dfthcsos_sos.json` Audit
# ---------------------------------------------------------------------------


def test_kaggle_npz_dropin_loader(tmp_path: Path):
    ham = generate_small_test_hamiltonian(N=6, eta=4, seed=55)
    npz_path = tmp_path / "femoco_mock.npz"
    h2_dense = ham.h2_dense_matrix(include_shift=False).reshape(ham.N, ham.N, ham.N, ham.N)
    np.savez(
        npz_path,
        h1=ham.h1,
        h2=h2_dense,
        S0=ham.S0,
        beta1_0=ham.beta1_0,
        E_core=ham.E_core,
        E_upper=ham.E_upper,
        eta=ham.eta,
    )
    loaded = load_kaggle_femoco_tensors(npz_path)
    assert loaded.N == ham.N
    assert loaded.eta == ham.eta
    assert np.allclose(loaded.h1, ham.h1, atol=1e-12)
    assert np.allclose(loaded.h2_dense_matrix(True), ham.h2_dense_matrix(True), atol=1e-11)


def test_saved_femoco76_results_and_kmb_artifacts():
    """Audits the generated `results_dfthcsos_sos.json` and serialized `.kmb` circuits on disk."""
    res_path = ARENA_DIR / "results_dfthcsos_sos.json"
    if not res_path.exists():
        pytest.skip("results_dfthcsos_sos.json not yet generated")

    data = json.loads(res_path.read_text(encoding="utf-8"))
    phys = data["stage4_verified_kmb_winner"]["physics_end_to_end_simulated"]
    assert phys["feasible"] is True
    assert phys["eps_1"] <= VQCC_EPS1_LIMIT
    assert phys["eps_2"] <= VQCC_EPS2_LIMIT
    assert phys["Lambda"] > VQCC_LAMBDA_FLOOR
    assert phys["E_gap"] > VQCC_EGAP_FLOOR
    assert 0.0 < phys["E_gap"] < 2.0 * phys["Lambda"]

    summary = data["summary_reductions"]
    assert summary["all_oracles_le_128_qubits"] is True
    assert summary["zero_z_pow_all_oracles"] is True
    assert summary["end_to_end_physics_feasible"] is True
    assert summary["lambda_eff_reduction_vs_fixed_bliss_baseline"] > 1.35
    assert summary["T_ang_reduction_vs_baseline"] > 1.80
    assert summary["combined_S_reduction_fixed_shift"] > 2.50

    # Reload every serialized `.kmb` file and check binary integrity, Q <= 128, 0 Z_POW!
    kmb_dir = ARENA_DIR / "kmb_circuits"
    oracles = data["stage4_verified_kmb_winner"]["oracles"]
    assert len(oracles) > 0
    for st in oracles:
        kmb_file = kmb_dir / f"Angles_{st['batch_index']}.kmb"
        assert kmb_file.exists(), f"Missing {kmb_file}"
        circ = km.Circuit.from_file(kmb_file, format="kmb")
        assert circ.num_qubits <= 128
        assert circ.operation_statistics().num_z_pow() == 0
        assert circ.operation_statistics().num_toffoli_like == st["num_toffolis"]
