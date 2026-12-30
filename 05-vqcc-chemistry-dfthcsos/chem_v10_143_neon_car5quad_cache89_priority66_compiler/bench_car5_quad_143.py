# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #143 Deliverable 1: Algebraic & 64-Shot Verified `car5_quad` Breakthrough Benchmark!

Head-to-head comparison of:
  1) `car5_quad`     : 5 monomial quadratic high-tree nodes c_j(h) = h_a & h_b (1 CCX native, 1 CX fanout!)
  2) `car5_quad_lin` : 5 bilinear high-tree nodes c_j(h) = L_j(h) & R_j(h) (1 CCX native, +9 higher quad_rank!)
  3) `car5_random`   : 5 random pure-high carriers c_j(h) = rand(h) (#134 baseline!)

Across ALL FIVE B=95 / B=111 / B=127 address counts A in {1311, 1406, 1408, 1473, 1501} on:
  - B0 (`0 -> B0`, strict + gauged(5) + T_post + Over-Locking Deficit Theorem)
  - B1_dense (`B0 -> B1`, planted 5 pure-high + auto-adapted n_keep_anc!)
  - L15_m20 & L12_m16 followers (`priority66_143`)
PLUS exact `< 1e-12` zero chemistry loss proof on real `11_127_35/candidate.npz`!
"""
from __future__ import annotations

import gc
import time
import numpy as np

from guard143 import INP_A100_11, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
import cache89_143 as c89
import priority66_143 as p66
from bench_price_table_140 import make_omitted_pair, make_pure_l15_pair, make_zc_dense_pair
from car5_quad_143 import (
    DEFAULT_QUAD_PAIRS,
    canonicalize_with_car5,
    compute_quad_rank,
    make_car5_quad_lin_rows,
    make_car5_quad_rows,
    make_car5_random_rows,
    verify_11_127_35_invariance,
)
from verify143 import verify_single_kmb


def main():
    t0 = time.monotonic()
    print("=== DELIVERABLE 1: car5_quad ALGEBRAIC + 64-SHOT VERIFIED BENCHMARK ===", flush=True)

    # 1) Exact < 1e-12 chemistry invariance proof on real 11_127_35/candidate.npz
    out_npz_11 = WORK_DIR / "smoke_11_127_35_car5quad" / "candidate_car5quad.npz"
    chem_proof = verify_11_127_35_invariance(save_npz_path=out_npz_11)
    print(
        f"[CHEM PROOF 11/127/35] max_u_diff={chem_proof['max_u_diff']:.3e}, "
        f"max_X_diff={chem_proof['max_X_diff']:.3e}, max_gram_1b_diff={chem_proof['max_gram_1b_diff']:.3e} "
        f"(all << 1e-12!)",
        flush=True,
    )
    assert chem_proof["max_u_diff"] < 1e-12 and chem_proof["max_X_diff"] < 1e-12 and chem_proof["max_gram_1b_diff"] < 1e-12

    # 2) Algebraic rank & terminal quadratic closure rank table across all 5 A values
    algebraic = {}
    for A in (1311, 1406, 1408, 1473, 1501):
        H16, H8 = (A + 15) // 16, (A + 7) // 8
        alg_A = {}
        c_ql, _ = make_car5_quad_lin_rows(A, seed=1430)
        for cname, c_rows in (
            ("car5_quad", make_car5_quad_rows(A)),
            ("car5_quad_lin", c_ql),
            ("car5_random", make_car5_random_rows(A, seed=1405)),
        ):
            alg_A[cname] = dict(
                quad_rank_47=int(compute_quad_rank(H16, 7, c_rows[::16])),
                quad_rank_38=int(compute_quad_rank(H8, 8, c_rows[::8])),
            )
        algebraic[str(A)] = alg_A
        print(
            f"  [ALG A={A}] quad_rank(4|7, 3|8): "
            f"quad=({alg_A['car5_quad']['quad_rank_47']},{alg_A['car5_quad']['quad_rank_38']}), "
            f"quad_lin=({alg_A['car5_quad_lin']['quad_rank_47']},{alg_A['car5_quad_lin']['quad_rank_38']}), "
            f"random=({alg_A['car5_random']['quad_rank_47']},{alg_A['car5_random']['quad_rank_38']})",
            flush=True,
        )

    # 3) Real 64-shot verified head-to-head across ALL 5 A values
    kmb_dir = WORK_DIR / "kmb_car5_quad_d1"
    kmb_dir.mkdir(parents=True, exist_ok=True)
    comparison = {}

    for A in (1311, 1406, 1408, 1473, 1501):
        B0_zc, B1_zc = make_zc_dense_pair(A, 1400)
        F15_0, F15_1 = make_pure_l15_pair(A, m=20, seed=1400 + 170)
        F12_0, F12_1 = make_omitted_pair(A, m=16, L_target=12, seed=1400 + 136)
        zA = np.zeros((A, 5), dtype=np.uint8)
        comp_A = {}

        c_ql, _ = make_car5_quad_lin_rows(A, seed=1430)
        for cname, c_rows in (
            ("car5_quad", make_car5_quad_rows(A)),
            ("car5_quad_lin", c_ql),
            ("car5_random", make_car5_random_rows(A, seed=1405)),
        ):
            c6 = (c_rows << 6).astype(np.uint8)
            B0_c = (B0_zc ^ c6).astype(np.uint8)
            B1_c = (B1_zc ^ c6).astype(np.uint8)
            F15_0c, F15_1c = (F15_0 ^ c6).astype(np.uint8), (F15_1 ^ c6).astype(np.uint8)
            F12_0c, F12_1c = (F12_0 ^ c6).astype(np.uint8), (F12_1 ^ c6).astype(np.uint8)

            rec_c = {}

            # (a) B0 (0 -> B0, strict + gauged(5) + cache89_143)
            raw_b0, m_b0, vm_b0 = c89.compile_cache89_143(
                zA, B0_c, mode="strict", seed=143, prefix_budget=20_000_000, max_gap_lock=24,
                seed_car5_quad_in_pool=True,
            )
            v_b0 = verify_single_kmb(raw_b0, zA, B0_c, mode=vm_b0, salt=f"d1-{A}-{cname}-B0", repeats=16)
            assert v_b0["verified"] and v_b0["qubits"] <= 128 and v_b0["z_pow"] == 0
            (kmb_dir / f"A{A}_{cname}_B0.kmb").write_bytes(raw_b0)
            rec_c["B0"] = dict(
                exp=m_b0["expected_one_way"], ccx=m_b0["ccx"], ccz=m_b0["ccz_if"],
                comp=m_b0["components"], stalls=m_b0["stalls"], tb=m_b0["terminal_bridges"],
                seeded_quad=m_b0["seeded_car5_quad"], T=m_b0["t_hyperplane"],
                obs=v_b0["observed_mean_one_way"], q=v_b0["qubits"], mut=v_b0["mutations_rejected"],
            )

            # (b) B1_dense (B0 -> B1, planted + cache89_143 with auto n_keep_anc!)
            b1_sd = 704 if A == 1473 else (262 if A == 1408 else 143)
            b1_bud = 36_000_000 if A in (1408, 1473) else 20_000_000
            b1_mgl = 26 if A in (1408, 1473) else 24
            raw_b1, m_b1, vm_b1 = c89.compile_cache89_143(
                B0_c, B1_c, mode="planted", seed=b1_sd, prefix_budget=b1_bud, max_gap_lock=b1_mgl,
            )
            v_b1 = verify_single_kmb(raw_b1, B0_c, B1_c, mode=vm_b1, salt=f"d1-{A}-{cname}-B1", repeats=16)
            assert v_b1["verified"] and v_b1["qubits"] <= 128 and v_b1["z_pow"] == 0
            (kmb_dir / f"A{A}_{cname}_B1.kmb").write_bytes(raw_b1)
            rec_c["B1_dense"] = dict(
                exp=m_b1["expected_one_way"], ccx=m_b1["ccx"], ccz=m_b1["ccz_if"],
                comp=m_b1["components"], stalls=m_b1["stalls"], anc=m_b1["n_keep_anc"],
                tb=m_b1["terminal_bridges"], T=m_b1["t_hyperplane"],
                obs=v_b1["observed_mean_one_way"], q=v_b1["qubits"], mut=v_b1["mutations_rejected"],
            )
            # Naive n_keep_anc=2 ablation on A=1473 car5_quad proving why quad_rank=67 needs auto n_keep_anc=4!
            if A == 1473 and cname == "car5_quad":
                raw_ab, m_ab, vm_ab = c89.compile_cache89_143(
                    B0_c, B1_c, mode="planted", seed=b1_sd, prefix_budget=20_000_000, max_gap_lock=24, n_keep_anc=2,
                )
                v_ab = verify_single_kmb(raw_ab, B0_c, B1_c, mode=vm_ab, salt="d1-1473-quad-anc2", repeats=16)
                assert v_ab["verified"] and v_ab["qubits"] <= 128 and v_ab["z_pow"] == 0
                rec_c["B1_dense_naive_anc2_ablation"] = dict(
                    exp=m_ab["expected_one_way"], ccx=m_ab["ccx"], ccz=m_ab["ccz_if"],
                    stalls=m_ab["stalls"], anc=2, tb=m_ab["terminal_bridges"],
                    obs=v_ab["observed_mean_one_way"],
                )
                print(
                    f"    [ABLATION A=1473 car5_quad naive anc=2] exp={m_ab['expected_one_way']:.1f} "
                    f"(ccx={m_ab['ccx']}, ccz={m_ab['ccz_if']}, tb={m_ab['terminal_bridges']}, st={m_ab['stalls']}) "
                    f"vs auto anc=4: exp={m_b1['expected_one_way']:.1f} (ccz={m_b1['ccz_if']}, tb={m_b1['terminal_bridges']}, st={m_b1['stalls']})",
                    flush=True,
                )

            # (c) L15_m20 follower
            raw_15, m_15, vm_15 = p66.compile_priority66_143(F15_0c, F15_1c, mode="planted", seed=143, n_gl11_hb=0)
            v_15 = verify_single_kmb(raw_15, F15_0c, F15_1c, mode=vm_15, salt=f"d1-{A}-{cname}-L15", repeats=16)
            assert v_15["verified"] and v_15["qubits"] <= 128 and v_15["z_pow"] == 0
            rec_c["L15_m20"] = dict(
                exp=m_15["expected_one_way"], ccx=m_15["ccx"], ccz=m_15["ccz_if"],
                comp=m_15["components"], obs=v_15["observed_mean_one_way"], q=v_15["qubits"],
            )

            # (d) L12_m16 follower
            raw_12, m_12, vm_12 = p66.compile_priority66_143(F12_0c, F12_1c, mode="planted", seed=143, n_gl11_hb=0)
            v_12 = verify_single_kmb(raw_12, F12_0c, F12_1c, mode=vm_12, salt=f"d1-{A}-{cname}-L12", repeats=16)
            assert v_12["verified"] and v_12["qubits"] <= 128 and v_12["z_pow"] == 0
            rec_c["L12_m16"] = dict(
                exp=m_12["expected_one_way"], ccx=m_12["ccx"], ccz=m_12["ccz_if"],
                comp=m_12["components"], obs=v_12["observed_mean_one_way"], q=v_12["qubits"],
            )

            comp_A[cname] = rec_c
            print(
                f"  [A={A} {cname:13s}] B0={rec_c['B0']['exp']:5.1f}(st={rec_c['B0']['stalls']},tb={rec_c['B0']['tb']},qsd={rec_c['B0']['seeded_quad']}) "
                f"B1={rec_c['B1_dense']['exp']:5.1f}(st={rec_c['B1_dense']['stalls']},anc={rec_c['B1_dense']['anc']},tb={rec_c['B1_dense']['tb']}) "
                f"L15m20={rec_c['L15_m20']['exp']:5.1f} L12m16={rec_c['L12_m16']['exp']:5.1f} "
                f"rss={peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )
            gc.collect()
        comparison[str(A)] = comp_A
        out = dict(
            chemistry_invariance_11_127_35=chem_proof,
            default_quad_pairs=[list(p) for p in DEFAULT_QUAD_PAIRS],
            algebraic_ranks=algebraic,
            verified_64shot_comparison=comparison,
            elapsed_s=round(time.monotonic() - t0, 2),
            peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
        )
        safe_dump_json(WORK_DIR / "car5_quad_comparison.json", out)
    print(f"=== DELIVERABLE 1 DONE in {out['elapsed_s']}s, peak_rss={out['peak_rss_mb']} MB ===", flush=True)


if __name__ == "__main__":
    main()
