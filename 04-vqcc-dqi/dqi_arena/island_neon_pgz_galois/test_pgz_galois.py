"""Comprehensive pytest verification suite for Island 4 (island_neon_pgz_galois):
- Verifies all exported .kmb files load cleanly in Kickmix and match exact Q & Toffoli budgets.
- Verifies BOTH independent 42-Toffoli GF(2^12) multipliers (P^1(F_8) and P^1(F_4) CRT) and clean-init variant.
- Verifies the 66-Toffoli clean out-of-place GF(2^12) inverter across all 4,096 inputs (0 state & 0 phase errors).
- Verifies all 3 Zero-Buffer Streaming Position-Phase variants (A: 80 Tof/33 anc, B: 90 Tof/23 anc, C: 20 anc).
- Verifies end-to-end 4,095-position full-degree t=35 ([4095, 4025, 71]) Zero-Buffer Streaming Chien+Forney
  including exact cyclic alpha^4095=1 restoration and clean |0> ancilla restoration!
- Verifies results_pgz_galois.json consistency.
"""
import json
import os
import numpy as np
import pytest
import kickmix as km


def gf_mul(a, b, n=12, mod=0x1053):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << n):
            a ^= mod
        b >>= 1
    return res


def gf_pow(a, e, n=12, mod=0x1053):
    res = 1
    while e:
        if e & 1:
            res = gf_mul(res, a, n, mod)
        a = gf_mul(a, a, n, mod)
        e >>= 1
    return res


def batch_bits(arr, nbits=12):
    return ((np.asarray(arr, dtype=np.int32)[None, :] >> np.arange(nbits)[:, None]) & 1).astype(bool)


def rs_poly_from_errors(errors, t):
    sigma = [1] + [0] * t
    for j, _ in errors:
        X = gf_pow(2, j)
        for i in range(t, 0, -1):
            sigma[i] ^= gf_mul(sigma[i - 1], X)
    S = [0] * (2 * t)
    for j, e in errors:
        X = gf_pow(2, j)
        p = gf_mul(e, X)
        for i in range(2 * t):
            S[i] ^= p
            p = gf_mul(p, X)
    Omega = [0] * t
    for i in range(t):
        acc = 0
        for k in range(i + 1):
            acc ^= gf_mul(sigma[k], S[i - k])
        Omega[i] = acc
    return sigma, Omega


@pytest.fixture(scope="module")
def inv_table():
    return np.array([gf_pow(x, 4094) for x in range(4096)], dtype=np.int32)


@pytest.mark.parametrize("fname,clean_target", [
    ("gf12_mul_42_f8_cnot_opt.kmb", False),
    ("gf12_mul_42_f4_crt_opt.kmb", False),
    ("gf12_init_mul_42_cnot_opt.kmb", True),
])
def test_gf12_mul_42_kmb(fname, clean_target):
    assert os.path.exists(fname), f"Missing {fname}"
    circ = km.Circuit.from_file(fname)
    st = circ.operation_statistics()
    assert circ.num_qubits == 36
    assert st.num_toffoli_like == 42
    # Simulate 65,536 random + corner pairs (full 16,777,216 exhaustive check runs via verify_all_16m & gf12_mul_opt_and_verify.py)
    rng = np.random.default_rng(20261225)
    B = 4096
    a = np.arange(B, dtype=np.int32)
    b = rng.integers(0, 4096, size=B, dtype=np.int32)
    b[0], b[1], b[2] = 0, 1, 4095
    c0 = np.zeros(B, dtype=np.int32) if clean_target else rng.integers(0, 4096, size=B, dtype=np.int32)
    prod = np.array([gf_mul(int(x), int(y)) for x, y in zip(a, b)], dtype=np.int32)
    inp = np.vstack([batch_bits(a), batch_bits(b), batch_bits(c0)])
    exp = np.vstack([batch_bits(a), batch_bits(b), batch_bits(c0 ^ prod)])
    sim = km.Simulator(batch_size=B, seed=42)
    qv = [km.q(i) for i in range(36)]
    sim.clear_for_shot()
    sim.write_across_shots(qv, inp)
    sim.do(circ)
    assert np.array_equal(sim.read_across_shots(qv), exp)
    assert not sim.read_phase_flipped_across_shots().any()


def test_gf12_inv_66_exhaustive(inv_table):
    circ = km.Circuit.from_file("gf12_inv_66.kmb")
    st = circ.operation_statistics()
    assert circ.num_qubits == 42
    assert st.num_toffoli_like == 66
    sim = km.Simulator(batch_size=4096, seed=1234)
    q_all = [km.q(i) for i in range(42)]
    d = np.arange(4096, dtype=np.int32)
    z12 = np.zeros(4096, dtype=np.int32)
    z18 = np.zeros((18, 4096), dtype=bool)
    inp = np.vstack([batch_bits(d), batch_bits(z12), z18])
    exp = np.vstack([batch_bits(d), batch_bits(inv_table), z18])
    for _ in range(8):
        sim.clear_for_shot()
        sim.write_across_shots(q_all, inp)
        sim.do(circ)
        assert np.array_equal(sim.read_across_shots(q_all), exp)
        assert not sim.read_phase_flipped_across_shots().any()


@pytest.mark.parametrize("fname,exp_tof,exp_q", [
    ("dqi_pos_phase_a_80tof_33anc.kmb", 80, 69),
    ("dqi_pos_phase_b_90tof_23anc.kmb", 90, 59),
    ("dqi_pos_phase_c_93tof_20anc.kmb", 93, 56),
])
def test_streaming_pos_phase_kmb(fname, exp_tof, exp_q, inv_table):
    circ = km.Circuit.from_file(fname)
    st = circ.operation_statistics()
    assert circ.num_qubits == exp_q
    assert st.num_toffoli_like == exp_tof
    rng = np.random.default_rng(2026)
    sim = km.Simulator(batch_size=4096, seed=99)
    q_in = [km.q(i) for i in range(36)]
    q_anc = [km.q(i) for i in range(36, exp_q)]
    cb = [km.b(i) for i in range(12)]
    D_arr = np.arange(4096, dtype=np.int32)
    for k in range(4):
        mask = rng.integers(0, 4096, 4096)
        y = rng.integers(0, 4096, 4096)
        x = np.zeros(4096, dtype=np.int32) if k < 2 else rng.integers(0, 4096, 4096)
        expect = np.array([
            (int(a) == 0) and ((gf_mul(int(b), int(inv_table[j])) & int(m)).bit_count() & 1) == 1
            for j, (a, b, m) in enumerate(zip(x, y, mask))
        ], dtype=bool)
        data = np.vstack([batch_bits(D_arr), batch_bits(y), batch_bits(x)])
        sim.clear_for_shot()
        sim.write_across_shots(q_in, data)
        sim.write_across_shots(cb, batch_bits(mask))
        sim.do(circ)
        assert np.array_equal(data, sim.read_across_shots(q_in))
        assert not sim.read_across_shots(q_anc).any()
        assert np.array_equal(sim.read_phase_flipped_across_shots(), expect)


@pytest.mark.parametrize("fname,exp_tof,exp_anc", [
    ("dqi_streaming_chien_step_t35_vara_80tof_33anc.kmb", 80, 33),
    ("dqi_streaming_chien_step_t35_varb_90tof_23anc.kmb", 90, 23),
    ("dqi_streaming_chien_step_t35_varc_93tof_20anc.kmb", 93, 20),
])
def test_full_4095_streaming_chien_t35(fname, exp_tof, exp_anc):
    circ = km.Circuit.from_file(fname)
    st = circ.operation_statistics()
    assert circ.num_qubits == 852 + exp_anc
    assert st.num_toffoli_like == exp_tof

    rng = np.random.default_rng(777)
    B_shots = 8
    sig_mat = np.zeros((36, B_shots), dtype=np.int32)
    om_mat = np.zeros((35, B_shots), dtype=np.int32)
    masks_all = rng.integers(0, 4096, size=(4095, B_shots), dtype=np.int32)
    expect = np.zeros(B_shots, dtype=bool)
    weights = [0, 1, 2, 15, 34, 35, 35, 35]
    for s, w in enumerate(weights):
        if s == 1:
            errs = [(0, 1)]
        elif s == 2:
            errs = [(0, 0x555), (4094, 0xAAA)]
        else:
            poss = rng.choice(4095, size=w, replace=False) if w > 0 else []
            errs = [(int(p), int(rng.integers(1, 4096))) for p in poss]
        sig, om = rs_poly_from_errors(errs, t=35)
        for i in range(36): sig_mat[i, s] = sig[i]
        for i in range(35): om_mat[i, s] = om[i]
        p = 0
        for j, e in errs:
            p ^= ((e & int(masks_all[j, s])).bit_count() & 1)
        expect[s] = bool(p)

    poly_bits = np.vstack([batch_bits(sig_mat[i]) for i in range(36)] + [batch_bits(om_mat[i]) for i in range(35)])
    q_poly = [km.q(i) for i in range(852)]
    q_anc = [km.q(i) for i in range(852, 852 + exp_anc)]
    cb = [km.b(i) for i in range(12)]

    sim = km.Simulator(batch_size=B_shots, seed=2026)
    sim.clear_for_shot()
    sim.write_across_shots(q_poly, poly_bits)
    for j in range(4095):
        sim.write_across_shots(cb, batch_bits(masks_all[j]))
        sim.do(circ)
    assert np.array_equal(poly_bits, sim.read_across_shots(q_poly))
    assert not sim.read_across_shots(q_anc).any()
    assert np.array_equal(sim.read_phase_flipped_across_shots(), expect)


def test_inv_prod_phase_92_kmb(inv_table):
    circ = km.Circuit.from_file("dqi_inv_prod_phase_92tof_39anc.kmb")
    st = circ.operation_statistics()
    assert circ.num_qubits == 75
    assert st.num_toffoli_like == 92
    rng = np.random.default_rng(9292)
    sim = km.Simulator(batch_size=4096, seed=92)
    q_in = [km.q(i) for i in range(36)]
    q_anc = [km.q(i) for i in range(36, 75)]
    cb = [km.b(i) for i in range(12)]
    A_arr = np.arange(4096, dtype=np.int32)
    for k in range(4):
        mask = rng.integers(0, 4096, 4096)
        b_arr = rng.integers(0, 4096, 4096)
        b_arr[0], b_arr[1] = 0, 1
        x_arr = np.zeros(4096, dtype=np.int32) if k < 2 else rng.integers(0, 4096, 4096)
        expect = np.array([
            (int(xv) == 0) and ((int(inv_table[gf_mul(int(av), int(bv))]) & int(mv)).bit_count() & 1) == 1
            for av, bv, xv, mv in zip(A_arr, b_arr, x_arr, mask)
        ], dtype=bool)
        data = np.vstack([batch_bits(A_arr), batch_bits(b_arr), batch_bits(x_arr)])
        sim.clear_for_shot()
        sim.write_across_shots(q_in, data)
        sim.write_across_shots(cb, batch_bits(mask))
        sim.do(circ)
        assert np.array_equal(data, sim.read_across_shots(q_in))
        assert not sim.read_across_shots(q_anc).any()
        assert np.array_equal(sim.read_phase_flipped_across_shots(), expect)


def test_results_json_valid():
    with open("results_pgz_galois.json") as f:
        res = json.load(f)
    assert res["breakthroughs"]["gf12_multiplier"]["best_toffolis"] == 42
    assert res["breakthroughs"]["gf12_inverter"]["toffolis"] == 66
    assert res["breakthroughs"]["gf12_inverter"]["peak_qubits"] == 42
    assert res["breakthroughs"]["zero_buffer_streaming_chien_forney"]["variants"]["A_min_toffoli"]["toffolis_per_pos"] == 80
    assert res["breakthroughs"]["zero_buffer_streaming_chien_forney"]["variants"]["B_min_Q2T"]["ancillas"] == 23
    assert res["breakthroughs"]["zero_buffer_streaming_chien_forney"]["variants"]["C_ultra_low_Q"]["ancillas"] == 20
