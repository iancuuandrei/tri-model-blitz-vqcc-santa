"""Comprehensive pytest suite for Island 1 (`island_neon_ribm`) VQCC Benchmark II (`dqi`) compiler.

Verifies:
  1. GF(2^12) / GF(2^6) / GF(2^3) tower arithmetic & exact agreement with km.GF2Field(12).
  2. Kickmix primitives: 42-CCX mul, 15-CCX GF(64) mul, 66-CCX tower inv (compute/uncompute + clean),
     80-CCX Classic Forney position phase, and 92-CCX Dual-Forney position phase.
  3. Verifier & Clopper-Pearson UCB agreement with Google's official `verify_submission_dqi.py`.
  4. Classical RiBM, U-BM, ZRS-CF, and Top-Syndrome Toeplitz Forney agreement up to weight l=35.
  5. End-to-end Kickmix simulation of Gen-2 ZRS-EEA, Gen-4 ZRS-CF, and Gen-7 ZRS-CF+Toeplitz
     (t=3 & t=8, adversarial w=0, 1, t_max, gap=2, pivot=1 + Google's official `verify()`).
  6. Exported `.kmb`/`.kmx` artifacts and `results_dqi_ribm.json` integrity & SHA-256 consistency.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

import kickmix as km
import numpy as np
import pytest

ISLAND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_DQI_DIR = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi"
for p in (ISLAND_DIR, OFFICIAL_DQI_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import dqi_verifier as dv
import proto_toeplitz_forney as ptf
import ribm_compiler as rc
import tower_gf2_12 as tf
import verify_submission_dqi as official_dqi
import zrs_cf_compiler as zcf
import zrs_cf_toeplitz_compiler as zgen7


def test_gf2_12_matches_kickmix_field_and_tower_relations():
    f12 = km.GF2Field(12)
    assert f12.degree == 12
    assert f12.modulus == tf.MOD12 == 0x1053
    assert f12.primitive_element == 2
    for k in range(4095):
        assert tf.EXP12[k] == f12.pow(2, k)
    # Tower generator equations
    assert tf.mul12(tf.mul12(tf.H_ELEM, tf.H_ELEM), tf.H_ELEM) ^ tf.H_ELEM ^ 1 == 0
    assert tf.mul12(tf.V_ELEM, tf.V_ELEM) ^ tf.V_ELEM ^ 1 == 0
    assert tf.mul12(tf.W_ELEM, tf.W_ELEM) ^ tf.W_ELEM ^ tf.V_ELEM == 0


def test_kickmix_42tof_mul_and_15tof_gf64_mul():
    # 1) 42-CCX GF(2^12) multiply-accumulate (0 scratch, 36 qubits)
    b = km.CircuitBuilder()
    qa = b.create_quantum_register(12, name="a")
    qb = b.create_quantum_register(12, name="b")
    qc = b.create_quantum_register(12, name="c")
    tf.emit_gf12_mul_xor(b, qa, qb, qc)
    circ = b.finish_circuit()
    assert circ.num_qubits == 36
    assert circ.operation_statistics().num_toffoli_like == 42

    rng = np.random.default_rng(20261225)
    B = 2048
    av = rng.integers(0, 4096, size=B, dtype=np.int32)
    bv = rng.integers(0, 4096, size=B, dtype=np.int32)
    cv = rng.integers(0, 4096, size=B, dtype=np.int32)
    av[0], bv[0], av[1], bv[1] = 0, 123, 456, 0
    to_bits = lambda arr: ((arr[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    sim = km.Simulator(batch_size=B, seed=42)
    sim.use_same_registers_as(circ)
    sim.clear_for_shot()
    sim.write_across_shots(qa, to_bits(av))
    sim.write_across_shots(qb, to_bits(bv))
    sim.write_across_shots(qc, to_bits(cv))
    sim.do(circ)
    assert np.array_equal(sim.read_across_shots(qa), to_bits(av))
    assert np.array_equal(sim.read_across_shots(qb), to_bits(bv))
    exp_c = np.array([int(c) ^ tf.mul12(int(a), int(b)) for a, b, c in zip(av, bv, cv)], dtype=np.int32)
    assert np.array_equal(sim.read_across_shots(qc), to_bits(exp_c))
    assert not sim.read_phase_flipped_across_shots().any()

    # 2) Exhaustive 15-CCX GF(2^6) multiply-accumulate across all 4,096 pairs
    b6 = km.CircuitBuilder()
    pa = b6.create_quantum_register(6, name="a")
    pb = b6.create_quantum_register(6, name="b")
    pc = b6.create_quantum_register(6, name="c")
    tf.emit_gf6_mul_xor(b6, pa, pb, pc)
    c6 = b6.finish_circuit()
    assert c6.num_qubits == 18
    assert c6.operation_statistics().num_toffoli_like == 15
    grid = np.arange(4096, dtype=np.int32)
    a6, b6v = grid & 63, grid >> 6
    to6 = lambda arr: ((arr[None, :] >> np.arange(6)[:, None]) & 1).astype(bool)
    sim6 = km.Simulator(batch_size=4096, seed=15)
    sim6.use_same_registers_as(c6)
    sim6.clear_for_shot()
    sim6.write_across_shots(pa, to6(a6))
    sim6.write_across_shots(pb, to6(b6v))
    sim6.do(c6)
    exp6 = np.array([tf.mul64(int(x), int(y)) for x, y in zip(a6, b6v)], dtype=np.int32)
    assert np.array_equal(sim6.read_across_shots(pc), to6(exp6))
    assert not sim6.read_phase_flipped_across_shots().any()


def test_kickmix_66tof_inv_clean_exhaustive_4096():
    # Test clean_compute (66 CCX) + copy + clean_uncompute (36 CCX) across ALL 4,096 inputs!
    b = km.CircuitBuilder()
    qd = b.create_quantum_register(12, name="d")
    qo = b.create_quantum_register(12, name="out")
    qv = b.alloc_qubits(12)
    sc = b.alloc_qubits(18)
    mb = b.alloc_bits(1)[0]
    tf.emit_tower_inv12_clean_compute(b, qd, qv, sc, mb)
    b.cx(qv, qo)
    tf.emit_tower_inv12_clean_uncompute(b, qd, qv, sc, mb)
    b.free(mb)
    b.free(sc)
    b.free(qv)
    circ = b.finish_circuit()
    assert circ.operation_statistics().num_toffoli_like == 66 + 36
    assert circ.num_qubits == 54

    sim = km.Simulator(batch_size=4096, seed=66)
    sim.use_same_registers_as(circ)
    sim.clear_for_shot()
    vals = np.arange(4096, dtype=np.int32)
    to12 = lambda arr: ((arr[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    sim.write_across_shots(qd, to12(vals))
    sim.do(circ)
    exp = np.array([tf.inv12(int(v)) for v in vals], dtype=np.int32)
    assert np.array_equal(sim.read_across_shots(qd), to12(vals))
    assert np.array_equal(sim.read_across_shots(qo), to12(exp))
    assert not sim.read_across_shots(km.array(list(qv) + list(sc))).any()
    assert not sim.read_phase_flipped_across_shots().any()


def test_kickmix_80tof_classic_and_92tof_dual_forney_oracles():
    to12 = lambda arr: ((arr[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    rng = np.random.default_rng(8092)
    D_arr = np.arange(4096, dtype=np.int32)
    D_inv = np.array([tf.inv12(int(d)) for d in D_arr], dtype=np.int32)

    # 1) 80-CCX Classic Forney position phase oracle
    b80 = km.CircuitBuilder()
    qd = b80.create_quantum_register(12, name="D")
    qy = b80.create_quantum_register(12, name="Y")
    qx = b80.create_quantum_register(12, name="X")
    cm = b80.create_classical_register(12, name="c")
    anc = b80.alloc_qubits(44)
    mb = b80.alloc_bits(1)[0]
    tf.emit_position_phase_80(b80, qd, qy, qx, cm, anc, mb)
    b80.free(mb)
    b80.free(anc)
    c80 = b80.finish_circuit()
    assert c80.num_qubits == 80 and c80.operation_statistics().num_toffoli_like == 80

    sim80 = km.Simulator(batch_size=4096, seed=80)
    sim80.use_same_registers_as(c80)
    for is_root in (True, False):
        Y_arr = rng.integers(0, 4096, 4096, dtype=np.int32)
        X_arr = np.zeros(4096, dtype=np.int32) if is_root else rng.integers(0, 4096, 4096, dtype=np.int32)
        mask = rng.integers(0, 4096, 4096, dtype=np.int32)
        exp = np.array([
            (int(x) == 0) and ((tf.mul12(int(y), int(di)) & int(m)).bit_count() & 1) == 1
            for x, y, di, m in zip(X_arr, Y_arr, D_inv, mask)
        ], dtype=bool)
        sim80.clear_for_shot()
        sim80.write_across_shots(qd, to12(D_arr))
        sim80.write_across_shots(qy, to12(Y_arr))
        sim80.write_across_shots(qx, to12(X_arr))
        sim80.write_across_shots(cm, to12(mask))
        sim80.do(c80)
        assert np.array_equal(sim80.read_across_shots(qd), to12(D_arr))
        assert np.array_equal(sim80.read_across_shots(qy), to12(Y_arr))
        assert np.array_equal(sim80.read_across_shots(qx), to12(X_arr))
        assert not sim80.read_across_shots(anc).any()
        assert np.array_equal(sim80.read_phase_flipped_across_shots(), exp)

    # 2) 92-CCX Dual-Forney position phase oracle
    b92 = km.CircuitBuilder()
    qd1 = b92.create_quantum_register(12, name="D1")
    qd2 = b92.create_quantum_register(12, name="D2")
    qx2 = b92.create_quantum_register(12, name="X")
    cm2 = b92.create_classical_register(12, name="c")
    anc2 = b92.alloc_qubits(44)
    mb12 = b92.alloc_bits(12)
    tf.emit_dual_forney_phase_92(b92, qd1, qd2, qx2, cm2, anc2, mb12)
    b92.free(mb12)
    b92.free(anc2)
    c92 = b92.finish_circuit()
    assert c92.num_qubits == 80 and c92.operation_statistics().num_toffoli_like == 92

    sim92 = km.Simulator(batch_size=4096, seed=92)
    sim92.use_same_registers_as(c92)
    D2_arr = rng.integers(0, 4096, 4096, dtype=np.int32)
    X_arr = np.zeros(4096, dtype=np.int32)
    X_arr[1::2] = rng.integers(1, 4096, 2048, dtype=np.int32)
    mask = rng.integers(0, 4096, 4096, dtype=np.int32)
    exp2 = np.array([
        (int(x) == 0) and ((tf.inv12(tf.mul12(int(a), int(b))) & int(m)).bit_count() & 1) == 1
        for a, b, x, m in zip(D_arr, D2_arr, X_arr, mask)
    ], dtype=bool)
    sim92.clear_for_shot()
    sim92.write_across_shots(qd1, to12(D_arr))
    sim92.write_across_shots(qd2, to12(D2_arr))
    sim92.write_across_shots(qx2, to12(X_arr))
    sim92.write_across_shots(cm2, to12(mask))
    sim92.do(c92)
    assert np.array_equal(sim92.read_across_shots(qd1), to12(D_arr))
    assert np.array_equal(sim92.read_across_shots(qd2), to12(D2_arr))
    assert np.array_equal(sim92.read_across_shots(qx2), to12(X_arr))
    assert not sim92.read_across_shots(anc2).any()
    assert np.array_equal(sim92.read_phase_flipped_across_shots(), exp2)


def test_verifier_and_scorer_match_official_google_verifier():
    # Clopper-Pearson UCB & R(eps+) exact match with official verify_submission_dqi.py
    for k in (0, 1, 5, 50):
        ours = dv.clopper_pearson_ucb(k, 102_400)
        theirs = official_dqi.clopper_pearson_upper_bound(k, 102_400, log2_delta=-128.0)
        assert abs(ours - theirs) < 1e-12
    assert math.isinf(dv.repetition_overhead_R(1 / 16))

    # DQI weight distribution match
    w_ours = dv.dqi_weight_distribution(m=4095, r=2016, q=4096, l=35)
    w_theirs = official_dqi.optimal_dqi_weights(4095, 35, 12, 2016) ** 2
    assert np.allclose(w_ours, w_theirs, atol=1e-13)
    mean_w = float(np.arange(36) @ w_ours)
    assert 31.0 < mean_w < 31.1

    # Google baseline score reproduction
    sc = dv.compute_dqi_score(1893, 5_725_461, k_fail=0, n_shots=102_400)
    assert abs(sc.S_dqi - 2.444096884637213e13) / 2.444096884637213e13 < 1e-12
    assert abs(sc.speedup_vs_google - 1.0) < 1e-12


def test_classical_ribm_ubm_and_toeplitz_forney_full_weight_35():
    e0 = 0x123
    e1_piv1 = tf.mul12(e0, tf.mul12(tf.EXP12[6], tf.inv12(tf.EXP12[34])))
    cases = [
        {},
        {0: 1},
        {4094: 0xFFF},
        {0: 4046, 1: 2023},
        {3: e0, 17: e1_piv1},
        {i * 113: 0xABC for i in range(35)},
    ]

    for err in cases:
        synd = dv.compute_syndrome(err, n_synd=70)
        # RiBM & U-BM recover identical monic error locator polynomial sigma(x) with roots x = alpha^{-pos}
        sig_r = rc.classical_ribm(synd)
        sig_u = rc.classical_ubm(synd)
        assert sig_r == sig_u
        # Verify exact roots of sigma match err.keys()
        roots = set()
        for pos in range(4095):
            x_inv = tf.EXP12[(4095 - pos) % 4095]
            val = 0
            xp = 1
            for c in sig_r:
                val ^= tf.mul12(c, xp)
                xp = tf.mul12(xp, x_inv)
            if val == 0:
                roots.add(pos)
        assert roots == set(err.keys())
        # Top-Syndrome Toeplitz Classic Forney recovers exact positions + magnitudes AND reverses cleanly!
        ptf.verify_case(err, t=35, m_pos=4095)


def test_end_to_end_kickmix_gen2_gen4_and_gen7_small_instances():
    # 1) Gen-2 ZRS-EEA (t=3, m=64)
    c2 = rc.compile_dqi_zrs_eea(t_max=3, m_pos=64)
    assert c2.num_qubits == 231
    r2 = dv.verify_kickmix_dqi_circuit(c2, t_max=3, m_pos=64, n_shots=64, batch_size=64, seed=201)
    assert r2["k_fail"] == 0

    # 2) Gen-4 ZRS-CF Dual-Forney (t=3, m=64)
    c4 = zcf.compile_dqi_zrs_cf(t_max=3, m_pos=64)
    assert c4.num_qubits == 195
    r4 = dv.verify_kickmix_dqi_circuit(c4, t_max=3, m_pos=64, n_shots=64, batch_size=64, seed=401)
    assert r4["k_fail"] == 0

    # 3) Gen-7 ZRS-CF + 1-Scratch Tellegen + Top-Syndrome Toeplitz Forney (t=3 & t=8, m=64)
    #    Tested with BOTH adversarial shots AND Google's official verify_submission_dqi.verify()!
    e0 = 0x123
    e1_piv1 = tf.mul12(e0, tf.mul12(tf.EXP12[6], tf.inv12(tf.EXP12[34])))
    for t_test, exp_q in ((3, 171), (8, 351)):
        c7 = zgen7.compile_dqi_zrs_cf_toeplitz(t_max=t_test, m_pos=64, official_registers=True)
        assert c7.num_qubits == exp_q
        assert c7.operation_statistics().num_z_pow() == 0
        assert c7.operation_statistics().num_t_like == 0

        # Adversarial + random edge cases
        rng = random.Random(700 + t_test)
        forced = [
            {},
            {0: 1},
            {63: 0xFFF},
            {0: 4046, 1: 2023},
            {3: e0, 17: e1_piv1},
            {i: 0x555 for i in range(t_test)},
        ]
        while len(forced) < 64:
            w = rng.randrange(t_test + 1)
            pos = rng.sample(range(64), w)
            forced.append({p: rng.randrange(1, 4096) for p in pos})
        r7 = dv.verify_kickmix_dqi_circuit(
            c7, t_max=t_test, m_pos=64, n_shots=64, batch_size=64, seed=701, forced_errors=forced
        )
        assert r7["k_fail"] == 0

        # Google's 100% OFFICIAL verify_submission_dqi.verify() on this exact circuit!
        spec = official_dqi.ProblemSpecDQI(
            m=64, n=2 * t_test, degree=12, r=2016, num_shots=256
        )
        rep = official_dqi.verify(c7, spec, batch_size=64, max_workers=1, log2_delta=-20.0)
        assert rep["status"] == "PASS"
        assert rep["value_errors"] == 0
        assert rep["phase_errors"] == 0


def test_exported_artifacts_and_results_json_consistency():
    res_path = os.path.join(ISLAND_DIR, "results_dqi_ribm.json")
    assert os.path.exists(res_path), "results_dqi_ribm.json not found — run build_and_profile_full.py first!"
    with open(res_path, encoding="utf-8") as f:
        data = json.load(f)

    m = data["metrics_full_scale"]
    assert m["Q_peak"] == 1323
    assert m["T_toffoli"] == 568_977
    assert m["num_t_like"] == 0
    assert m["num_z_pow"] == 0
    assert m["Q2T"] < 1.0e12
    assert m["S_dqi_102400_k0"] < 1.19e12
    assert m["speedup_vs_google"] > 20.5

    # Official verifier report check
    off = data["official_verifier_result"]
    assert off["status"] == "PASS"
    assert off["value_errors"] == 0
    assert off["phase_errors"] == 0
    assert off["num_qubits"] == m["Q_peak"]
    assert int(round(off["toffoli_count"])) == m["T_toffoli"]

    # Exported full-scale .kmb SHA-256 check
    full_kmb = data["artifacts"]["full_kmb"]
    assert os.path.exists(full_kmb)
    assert dv.sha256_file(full_kmb) == data["artifacts"]["full_kmb_sha256"] == off["circuit_sha256"]

    # Round-trip reload & official verify of small-scale exported .kmb & .kmx
    s3_kmb = data["artifacts"]["small_t3_m64_kmb"]
    s3_kmx = data["artifacts"]["small_t3_m64_kmx"]
    assert os.path.exists(s3_kmb) and os.path.exists(s3_kmx)
    assert dv.sha256_file(s3_kmb) == data["artifacts"]["small_t3_m64_kmb_sha256"]
    assert dv.sha256_file(s3_kmx) == data["artifacts"]["small_t3_m64_kmx_sha256"]

    c_kmb = km.Circuit.from_file(s3_kmb, format="kmb")
    c_kmx = km.Circuit.from_file(s3_kmx, format="kmx")
    assert c_kmb.num_qubits == c_kmx.num_qubits == 171
    assert c_kmb.operation_statistics().num_toffoli_like == c_kmx.operation_statistics().num_toffoli_like
    spec3 = official_dqi.ProblemSpecDQI(m=64, n=6, degree=12, r=2016, num_shots=256)
    rep3 = official_dqi.verify(c_kmb, spec3, batch_size=64, max_workers=1, log2_delta=-20.0)
    assert rep3["status"] == "PASS" and rep3["value_errors"] == 0 and rep3["phase_errors"] == 0
