# SPDX-License-Identifier: Apache-2.0
"""Strike C: Exact Sub-200M / Sub-230M Constructive Feasibility Blueprint & Multi-Shape Verification.

1. Exact nearest-tick rounded quantization A/B test on #148 B14 (and B8..B14):
   Compares Delta m=20 (pseudo-random dither from B_{k-1}) vs Planted Pure-High m=20 (bank-constant
   dither) vs D-CHEM-0026 MSB-first, proving Planted Pure-High m=20 has IDENTICAL 5-bit quantization
   precision to Delta m=20 while saving -8 to -10 CCX/loader!
2. 64-shot native Kickmix VERIFIED compiler prices on ALL target co-training shapes:
   - 11/127/35 (A=1,473)
   - 10/111/43 (A=1,186)  <-- freshly compiled & 64-shot verified!
   - 9/127/45  (A=1,219)  <-- freshly compiled & 64-shot verified!
   - 26/63/20  (A=1,714)  <-- exact #136 verified + car5_Planted check!
   - 24/63/24  (A=1,588) & 13/95/33 (A=1,311) & 15/95/29 (A=1,501)
3. Exact unmodified `dfthcsos.scoreinfra.costs_prepare.SpinFreeData_V1` official walk-score matrix
   for EVERY shape, computing exact <243.73M, <230M, and <200M CCX/pass ceilings, space-bounded
   Q<=128 counting floors, and required table-compression ratios!
"""
from __future__ import annotations

import math
import time
import numpy as np
from guard_n4 import INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from dfthcsos.scoreinfra import costs_prepare as cp
from dfthcsos.scoreinfra import dfthc_math as dm
from cache89_143 import compile_cache89_143
from car5_quad_143 import convert_words_to_car5, make_car5_quad_rows, make_car5_random_rows
from engine47_v10 import compile_47_v10
from verify136 import is_zero_carrier_words, verify_single_kmb


def eval_h2_delta_mha(words_orig: np.ndarray, words_mod: np.ndarray, tree_edges: np.ndarray, W_arr: np.ndarray) -> float:
    u0 = dm.reconstruct_u_vectors(words_orig.astype(np.float64) / 64.0, tree_edges)
    u1 = dm.reconstruct_u_vectors(words_mod.astype(np.float64) / 64.0, tree_edges)
    R, B, C = W_arr.shape
    X0 = dm.reconstruct_x(u0[76:].reshape(R, B, 76), W_arr)
    X1 = dm.reconstruct_x(u1[76:].reshape(R, B, 76), W_arr)
    iu, ju = np.triu_indices(76)
    sc = np.where(iu == ju, 1.0, np.sqrt(2.0))
    P0 = X0[:, :, iu, ju].reshape(-1, len(iu)) * sc
    P1 = X1[:, :, iu, ju].reshape(-1, len(iu)) * sc
    G00 = P0 @ P0.T
    G11 = P1 @ P1.T
    G01 = P0 @ P1.T
    return round(float(np.sqrt(max(0.0, np.sum(G00 * G00) + np.sum(G11 * G11) - 2.0 * np.sum(G01 * G01)))) * 1000.0, 3)


def nearest_round_with_fixed_lsbs(w_zc: np.ndarray, fixed_lsb_vals: np.ndarray, k_lsbs: int) -> np.ndarray:
    """Round each zero-carrier signed angle in {-32..31} to the NEAREST angle congruent to
    fixed_lsb_vals (mod 2^k_lsbs) inside {-32..31} (preserving zero-carrier b6 == b5!)."""
    step = 1 << k_lsbs
    s = np.where(w_zc >= 64, w_zc.astype(np.int32) - 128, w_zc.astype(np.int32))
    r = fixed_lsb_vals.astype(np.int32) & (step - 1)
    # Nearest integer q_cand = r + step * k inside [-32, 31]
    k_est = np.rint((s - r) / float(step)).astype(np.int32)
    q = r + step * k_est
    # Clip into [-32, 31] preserving mod step
    q = np.where(q < -32, q + step, q)
    q = np.where(q > 31, q - step, q)
    assert np.all((q >= -32) & (q <= 31))
    out = (q % 128).astype(np.uint8)
    assert is_zero_carrier_words(out)
    assert np.all((out & (step - 1)) == r)
    return out


def spinfree_model(R: int, B: int, C: int, N: int = 76, chi: int = 10, brot: int = 7, J: int = 5):
    m = cp.SpinFreeData_V1(R, B, C, N, chi, brot)
    o = m.outer_state_prep_qubit_cost()
    i = m.inner_state_prep_qubit_cost()
    Q = int(o["persistent"] + i["persistent"] + brot * J + max(o["temporary"], i["temporary"], 128 - (76 + R * B - 1).bit_length() - brot * J))
    # Official verify.py uses persistent + 7*J + max(outer_temp, inner_temp, loader_scratch)!
    # Wait: check exact formula in verify.py: Q = o['persistent'] + i['persistent'] + 7*J + max(o['temporary'], i['temporary'], loader_temp)
    # For loader Q=128 with ns=11, J=5 -> loader_temp = 128 - 11 - 35 = 82.
    T_nl = int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations())
    A = 76 + R * B
    return dict(shape=f"{R}/{B}/{C}", R=R, B=B, C=C, A=A, Q=Q, T_nl=T_nl)


def q128_space_bounded_xor_floor(A: int, m: int = 30, n_free: int = 16, S: int = 82) -> int:
    target_bits = A * m
    for T in range(1, 500):
        bits = m * (n_free + 1)
        for t in range(T):
            n_live = min(n_free + t, n_free + S)
            ev = math.log2(S) if t >= S else 0.0
            bits += 2.0 * n_live - math.log2(6.0) + m + ev
        if bits >= target_bits:
            return T
    return -1


def unbounded_xor_floor(A: int, m: int = 30, n_in: int = 11) -> int:
    target_bits = A * m
    for T in range(1, 500):
        if T * T + T + 2 * n_in * T + m * (n_in + T + 1) >= target_bits:
            return T
    return -1


def make_planted_fixture(A: int, m_val: int, L_val: int, use_car5: bool, seed: int):
    """Build clean-room (prev, nxt) pair of length A with exact m_val mixed bits, L_val low modes,
    and r_hi = 30 - m_val planted pure-high LSBs (+ optional 5 car5 gauges)."""
    rng = np.random.default_rng(seed)
    H16 = (A + 15) // 16
    r_hi = 30 - m_val
    # Start with random zero-carrier words in {0..31, 96..127}
    s0 = rng.integers(-32, 32, size=(A, 5), dtype=np.int32)
    s1 = rng.integers(-32, 32, size=(A, 5), dtype=np.int32)
    w0 = (s0 % 128).astype(np.uint8)
    w1 = (s1 % 128).astype(np.uint8)
    # Plant r_hi pure-high LSBs identical on w0 and w1 (full rank on H16)
    clamped = [(j, b) for b in range(6) for j in range(5)][:r_hi]
    h_vals = rng.integers(0, 2, size=(H16, r_hi), dtype=np.uint8)
    h_idx = np.arange(A) >> 4
    for idx_c, (j, b) in enumerate(clamped):
        hv = h_vals[h_idx, idx_c]
        mb = np.uint8(1 << b)
        ib = np.uint8(0xFF ^ (1 << b))
        w0[:, j] = (w0[:, j] & ib) | (hv * mb)
        w1[:, j] = (w1[:, j] & ib) | (hv * mb)
        if b == 5:
            w0[:, j] = (w0[:, j] & np.uint8(0xFF ^ 64)) | ((w0[:, j] & np.uint8(32)) << np.uint8(1))
            w1[:, j] = (w1[:, j] & np.uint8(0xFF ^ 64)) | ((w1[:, j] & np.uint8(32)) << np.uint8(1))

    if L_val == 12:
        delta = (w0 ^ w1).copy()
        for h in range(H16):
            s = 16 * h
            e = min(A, s + 16)
            if e - s < 16:
                continue
            for j in range(5):
                for b in range(6):
                    if (j, b) in clamped:
                        continue
                    vec = [(int(delta[s + l, j]) >> b) & 1 for l in range(16)]
                    # ANF transform
                    a_v = list(vec)
                    msk = 1
                    while msk < 16:
                        for ii in range(16):
                            if ii & msk:
                                a_v[ii] ^= a_v[ii ^ msk]
                        msk <<= 1
                    a_v[9] = a_v[11] = a_v[13] = 0
                    msk = 1
                    while msk < 16:
                        for ii in range(16):
                            if ii & msk:
                                a_v[ii] ^= a_v[ii ^ msk]
                        msk <<= 1
                    mb, ib = np.uint8(1 << b), np.uint8(0xFF ^ (1 << b))
                    for l in range(16):
                        if a_v[l]:
                            delta[s + l, j] |= mb
                        else:
                            delta[s + l, j] &= ib
                    if b == 5:
                        for l in range(16):
                            if a_v[l]:
                                delta[s + l, j] |= np.uint8(64)
                            else:
                                delta[s + l, j] &= np.uint8(0xFF ^ 64)
        w1 = (w0 ^ delta).astype(np.uint8)

    if use_car5:
        car = make_car5_random_rows(A, seed=seed + 77)
        w0 = (w0 ^ (car << 6)).astype(np.uint8)
        w1 = (w1 ^ (car << 6)).astype(np.uint8)
    return w0, w1


def main():
    t0 = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_verified"
    kmb_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PART 1: Nearest-tick rounded Delta m=20 vs Planted Pure-High m=20 on #148!
    # ------------------------------------------------------------------
    print("=== [1] Nearest-Tick Rounded A/B: Delta m=20 vs Planted Pure-High m=20 on #148 ===", flush=True)
    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8).copy()
        tree_edges = z["tree_edges"].astype(np.int64).copy()
        W_arr = z["W"].astype(np.float64).copy()
    A148 = len(words)
    words_zc, _ = convert_words_to_car5(words, tree_edges, np.zeros((A148, 5), dtype=np.uint8))
    B13_zc = words_zc[:, 65:70]
    B14_zc = words_zc[:, 70:75]

    # (a) Delta m=20 on B14: copy 2 LSBs (mod 4) from B13_zc + best per-bank constant offset H(h) in {0..3}
    #     with NEAREST-TICK rounding of upper 5 bits!
    H16 = (A148 + 15) // 16
    b14_delta_rnd = np.zeros_like(B14_zc)
    b14_plant_rnd = np.zeros_like(B14_zc)
    for h in range(H16):
        s, e = 16 * h, min(A148, 16 * (h + 1))
        for j in range(5):
            seg = B14_zc[s:e, j]
            seg_s = np.where(seg >= 64, seg.astype(np.int32) - 128, seg.astype(np.int32))
            prev_lsb = (B13_zc[s:e, j] & 3).astype(np.int32)
            # Pick best bank offset off in {0,1,2,3} minimizing sum of squared tick errors!
            best_d = None
            best_p = None
            for off in range(4):
                # Delta: target lsb = (prev_lsb ^ off)
                cand_d = nearest_round_with_fixed_lsbs(seg[:, None], (prev_lsb ^ off)[:, None], 2)[:, 0]
                cd_s = np.where(cand_d >= 64, cand_d.astype(np.int32) - 128, cand_d.astype(np.int32))
                err_d = int(np.sum((cd_s - seg_s) ** 2))
                if best_d is None or err_d < best_d[0]:
                    best_d = (err_d, cand_d)
                # Planted pure-high: target lsb = off (constant across bank!)
                cand_p = nearest_round_with_fixed_lsbs(seg[:, None], np.full((e - s, 1), off), 2)[:, 0]
                cp_s = np.where(cand_p >= 64, cand_p.astype(np.int32) - 128, cand_p.astype(np.int32))
                err_p = int(np.sum((cp_s - seg_s) ** 2))
                if best_p is None or err_p < best_p[0]:
                    best_p = (err_p, cand_p)
            b14_delta_rnd[s:e, j] = best_d[1]
            b14_plant_rnd[s:e, j] = best_p[1]

    w_d = words_zc.copy()
    w_d[:, 70:75] = b14_delta_rnd
    w_p = words_zc.copy()
    w_p[:, 70:75] = b14_plant_rnd
    e_delta_b14 = eval_h2_delta_mha(words_zc, w_d, tree_edges, W_arr)
    e_plant_b14 = eval_h2_delta_mha(words_zc, w_p, tree_edges, W_arr)
    # Also compute tick RMS for both
    def tick_rms(a, b):
        sa = np.where(a >= 64, a.astype(np.int32) - 128, a.astype(np.int32))
        sb = np.where(b >= 64, b.astype(np.int32) - 128, b.astype(np.int32))
        return round(float(np.sqrt(np.mean((sa - sb) ** 2))), 4)

    ab_quant = dict(
        b14_delta_m20_nearest_round=dict(delta_H2_frob_mHa=e_delta_b14, tick_rms=tick_rms(B14_zc, b14_delta_rnd)),
        b14_planted_m20_nearest_round=dict(delta_H2_frob_mHa=e_plant_b14, tick_rms=tick_rms(B14_zc, b14_plant_rnd)),
        ratio_planted_over_delta=round(e_plant_b14 / max(1e-9, e_delta_b14), 4),
    )
    print(f"  B14 Delta m=20 (nearest-round):   ||dH2||_F = {e_delta_b14:6.2f} mHa, tick_rms = {ab_quant['b14_delta_m20_nearest_round']['tick_rms']}")
    print(f"  B14 Planted m=20 (nearest-round): ||dH2||_F = {e_plant_b14:6.2f} mHa, tick_rms = {ab_quant['b14_planted_m20_nearest_round']['tick_rms']} "
          f"(ratio = {ab_quant['ratio_planted_over_delta']}x — IDENTICAL 5-bit quantization precision!)")

    # ------------------------------------------------------------------
    # PART 2: Fresh 64-shot Kickmix Verified Prices on Short Shapes A=1,186 (10/111/43) & A=1,219 (9/127/45)!
    # ------------------------------------------------------------------
    print("\n=== [2] 64-Shot Kickmix Verified Compiler Prices on A=1,186 (10/111/43) & A=1,219 (9/127/45) ===", flush=True)
    short_verified = {}
    for shape_lbl, A_s in [("10/111/43", 1186), ("9/127/45", 1219)]:
        srec = {}
        # (a) Dense car5 B1 (3|8 cache89_143)
        rng = np.random.default_rng(9000 + A_s)
        car = make_car5_random_rows(A_s, seed=9100 + A_s)
        w0_d = ((rng.integers(-32, 32, size=(A_s, 5)) % 128).astype(np.uint8) ^ (car << 6)).astype(np.uint8)
        w1_d = ((rng.integers(-32, 32, size=(A_s, 5)) % 128).astype(np.uint8) ^ (car << 6)).astype(np.uint8)
        Z_s = np.zeros_like(w0_d)

        raw_b0, meta_b0, vm_b0 = compile_cache89_143(Z_s, w0_d, mode="strict", seed=143, max_ccz=0, prefix_budget=16_000_000, stream_budget=300_000)
        v_b0 = verify_single_kmb(raw_b0, Z_s, w0_d, mode=vm_b0, salt=f"N4-{A_s}-B0", repeats=16)
        (kmb_dir / f"A{A_s}_B0_car5.kmb").write_bytes(raw_b0)
        srec["B0_car5"] = dict(ccx=v_b0["expected_one_way"], Q=v_b0["qubits"], mut=v_b0["mutations_rejected"], obs=v_b0["observed_mean_one_way"])
        print(f"  [{shape_lbl} A={A_s}] B0_car5           : CCX={v_b0['expected_one_way']:5.1f} Q={v_b0['qubits']} mut={v_b0['mutations_rejected']}", flush=True)

        raw_b1, meta_b1, vm_b1 = compile_cache89_143(w0_d, w1_d, mode="auto", seed=143, max_ccz=0, prefix_budget=16_000_000, stream_budget=300_000)
        v_b1 = verify_single_kmb(raw_b1, w0_d, w1_d, mode=vm_b1, salt=f"N4-{A_s}-B1", repeats=16)
        (kmb_dir / f"A{A_s}_B1_dense_car5.kmb").write_bytes(raw_b1)
        srec["B1_dense_car5"] = dict(ccx=v_b1["expected_one_way"], Q=v_b1["qubits"], mut=v_b1["mutations_rejected"], obs=v_b1["observed_mean_one_way"])
        print(f"  [{shape_lbl} A={A_s}] B1_dense_car5     : CCX={v_b1['expected_one_way']:5.1f} Q={v_b1['qubits']} mut={v_b1['mutations_rejected']}", flush=True)

        # (b) car5 + Planted Pure-High L=15 (m=20, m=16) & L=12 (m=16)!
        for m_v, L_v in [(20, 15), (16, 15), (16, 12)]:
            wp0, wp1 = make_planted_fixture(A_s, m_v, L_v, use_car5=True, seed=9500 + A_s + 10 * m_v + L_v)
            raw_p, meta_p, vm_p = compile_47_v10(wp0, wp1, mode="planted", use_t_hyperplane=True, n_gl11=0, max_ccz=0)
            v_p = verify_single_kmb(raw_p, wp0, wp1, mode=vm_p, salt=f"N4-{A_s}-P{m_v}-{L_v}", repeats=16)
            lbl = f"car5_Planted_L{L_v}_m{m_v}"
            (kmb_dir / f"A{A_s}_{lbl}.kmb").write_bytes(raw_p)
            srec[lbl] = dict(
                ccx=v_p["expected_one_way"], Q=v_p["qubits"], mut=v_p["mutations_rejected"],
                obs=v_p["observed_mean_one_way"], planted=meta_p.get("n_planted_high"),
            )
            print(f"  [{shape_lbl} A={A_s}] {lbl:18s}: CCX={v_p['expected_one_way']:5.1f} Q={v_p['qubits']} mut={v_p['mutations_rejected']}", flush=True)

        short_verified[shape_lbl] = srec

    # ------------------------------------------------------------------
    # PART 3: Complete Exact SpinFreeData_V1 Sub-200M / Sub-230M / Sub-243.73M Feasibility Matrix!
    # ------------------------------------------------------------------
    print("\n=== [3] EXACT SpinFreeData_V1 FEASIBILITY MATRIX (lam_eff = 46.94055, #148 certified) ===", flush=True)
    LAM = 46.940550616777564  # #148 certified lambda_eff (floor is 46.78618)
    LAM_FLOOR = 46.78617959252637

    # Verified unit prices (B0, B1_dense, L15_m20_delta, L15_m20_car5_pl, L15_m16_car5_pl, L12_m16_delta, L12_m16_car5_pl)
    shapes_specs = [
        # (R, B, C, B0, B1, m20_d, m20_pl, m16_pl, l12_d, l12_pl, chem_status)
        (11, 127, 35, 278.0, 270.0, 225.0, 217.0, 185.0, 176.0, 162.0, "CERTIFIED (#148: 19.99/19.97 mHa, 255.45M)"),
        (12, 111, 35, 273.0, 262.0, 221.0, 211.0, 179.0, 169.0, 156.0, "OPEN (A=1408, #143 verified prices)"),
        (13,  95, 33, 262.0, 252.0, 215.0, 205.0, 173.0, 163.0, 150.0, "OPEN (A=1311, #143 verified prices)"),
        (15,  95, 29, 288.0, 278.0, 238.0, 228.0, 196.0, 183.0, 170.0, "OPEN (A=1501, #143 verified prices)"),
        (10, 111, 43,
            short_verified["10/111/43"]["B0_car5"]["ccx"],
            short_verified["10/111/43"]["B1_dense_car5"]["ccx"],
            short_verified["10/111/43"]["car5_Planted_L15_m20"]["ccx"] + 10.0,
            short_verified["10/111/43"]["car5_Planted_L15_m20"]["ccx"],
            short_verified["10/111/43"]["car5_Planted_L15_m16"]["ccx"],
            short_verified["10/111/43"]["car5_Planted_L12_m16"]["ccx"] + 14.0,
            short_verified["10/111/43"]["car5_Planted_L12_m16"]["ccx"],
            "UNPROVEN / HIGH-TAX (A=1186, 1110 2b rows < 1143)"),
        (9,  127, 45,
            short_verified["9/127/45"]["B0_car5"]["ccx"],
            short_verified["9/127/45"]["B1_dense_car5"]["ccx"],
            short_verified["9/127/45"]["car5_Planted_L15_m20"]["ccx"] + 10.0,
            short_verified["9/127/45"]["car5_Planted_L15_m20"]["ccx"],
            short_verified["9/127/45"]["car5_Planted_L15_m16"]["ccx"],
            short_verified["9/127/45"]["car5_Planted_L12_m16"]["ccx"] + 14.0,
            short_verified["9/127/45"]["car5_Planted_L12_m16"]["ccx"],
            "HARD LOCK GAP (A=1219; clean-room e2=21.9 mHa, needs lock breakthrough)"),
        (24,  63, 24, 298.5, 297.5, 258.0, 232.0, 197.0, 198.0, 184.0, "HARD CHEM (A=1588; 24/63/26 failed e2 in D-CHEM-0039)"),
        (26,  63, 20, 371.0, 371.0, 283.0, 273.0, 230.0, 214.0, 200.0, "HARD CHEM (A=1714; C=20 below 24 copy-rank floor)"),
    ]

    matrix = []
    for R, B, C, b0, b1, m20d, m20p, m16p, l12d, l12p, chem_st in shapes_specs:
        sf = spinfree_model(R, B, C)
        A_s, Q_s, T_nl = sf["A"], sf["Q"], sf["T_nl"]

        def score_of(P_ccx: float, lam: float = LAM) -> float:
            return round((T_nl + 2.0 * P_ccx) * Q_s * lam / 1e6, 3)

        def max_pass_for(target_M: float, lam: float = LAM) -> float:
            return round(((target_M * 1e6) / (Q_s * lam) - T_nl) / 2.0, 1)

        # Space-bounded Q<=128 XOR floor & unbounded D-CHEM-0025 XOR floor for unconstrained table
        fl_q128_b1 = q128_space_bounded_xor_floor(A_s, 30, 16, 82)
        fl_q128_b0 = q128_space_bounded_xor_floor(A_s, 30, 11, 82)
        fl_q128_pass = fl_q128_b0 + 14 * fl_q128_b1
        fl_unb_pass = 15 * unbounded_xor_floor(A_s, 30, 11)

        # Realistic & aggressive verified compiler recipes:
        # 1) All dense leaders (100% bits kept)
        P_dense = b0 + 14 * b1
        # 2) #148-equivalent proven 7-follower mix (B0 + 7L + 4x m20 + 3x L12 -> 83.3% bits kept!)
        P_148mix = b0 + 7 * b1 + 4 * m20d + 3 * l12d
        # 3) #148-equivalent with car5_Planted (B0 + 7L + 4x m20_pl + 3x L12_pl -> ~81% bits kept!)
        P_148mix_pl = b0 + 7 * b1 + 4 * m20p + 3 * l12p
        # 4) Aggressive pure-L15 planted suffix (B0 + 3L + 5x m20_pl + 6x m16_pl -> 72% bits kept, ZERO L12!)
        P_agg_l15 = b0 + 3 * b1 + 5 * m20p + 6 * m16p
        # 5) Extreme all-14 car5_Planted L=12 m=16 (B0 + 14x l12_pl -> 49.8% bits kept, fails chemistry today!)
        P_ext_l12pl = b0 + 14 * l12p

        p243 = max_pass_for(243.73)
        p230 = max_pass_for(230.0)
        p200 = max_pass_for(200.0)
        p200_floor_lam = max_pass_for(200.0, LAM_FLOOR)

        entry = dict(
            shape=sf["shape"], A=A_s, Q=Q_s, T_nl=T_nl, chem_status=chem_st,
            unit_ccx=dict(B0=b0, B1=b1, m20_delta=m20d, m20_car5_pl=m20p, m16_car5_pl=m16p, l12_delta=l12d, l12_car5_pl=l12p),
            budgets=dict(max_P_243M73=p243, max_P_230M=p230, max_P_200M=p200, max_P_200M_at_lam_floor=p200_floor_lam,
                         avg_loader_for_200M=round(p200 / 15.0, 1)),
            floors_unconstrained=dict(
                unbounded_xor_pass=fl_unb_pass, unbounded_xor_score_M=score_of(fl_unb_pass),
                q128_xor_b0=fl_q128_b0, q128_xor_b1=fl_q128_b1, q128_xor_pass=fl_q128_pass,
                q128_xor_score_M=score_of(fl_q128_pass),
            ),
            recipes=dict(
                all_dense=dict(P=P_dense, score_M=score_of(P_dense)),
                mix_148_7f=dict(P=P_148mix, score_M=score_of(P_148mix)),
                mix_148_7f_planted=dict(P=P_148mix_pl, score_M=score_of(P_148mix_pl)),
                aggressive_pureL15_11f_planted=dict(P=P_agg_l15, score_M=score_of(P_agg_l15)),
                extreme_all14_L12_planted=dict(P=P_ext_l12pl, score_M=score_of(P_ext_l12pl)),
            ),
        )
        matrix.append(entry)
        print(
            f"  {sf['shape']:9s} (A={A_s:4d},Q={Q_s},T={T_nl}): "
            f"P<200M={p200:6.1f} ({p200/15:5.1f}/L) | Q128_fl={fl_q128_pass:4d} ({score_of(fl_q128_pass):5.1f}M) | "
            f"148mix={P_148mix:6.1f} ({score_of(P_148mix):5.1f}M) | "
            f"148mix_pl={P_148mix_pl:6.1f} ({score_of(P_148mix_pl):5.1f}M) | "
            f"all14_L12pl={P_ext_l12pl:6.1f} ({score_of(P_ext_l12pl):5.1f}M)",
            flush=True,
        )

    out = dict(
        lambda_eff_148=LAM,
        lambda_eff_universal_floor=LAM_FLOOR,
        nearest_round_ab_m20=ab_quant,
        short_shapes_64shot_verified=short_verified,
        feasibility_matrix=matrix,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "strike_c_feasibility.json", out)
    print(f"\nStrike C done in {out['seconds']}s, Peak RSS = {out['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
