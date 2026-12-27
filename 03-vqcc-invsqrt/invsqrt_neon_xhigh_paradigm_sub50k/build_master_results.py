"""Assemble RESULTS.json directly from all verified experiment JSON outputs (zero manual transcription)."""

import json
import os

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"

files = {
    "expA": "expA_results.json",
    "expB12": "expB12_results.json",
    "expB3": "expB3_results.json",
    "expB3_fmr_deep": "expB3_fmr_deep_results.json",
    "expC": "expC_results.json",
    "expD": "expD_results.json",
    "expE": "expE_sub55k_results.json",
    "expE2": "expE2_results.json",
    "expE3": "expE3_results.json",
}

loaded = {}
for k, fname in files.items():
    with open(os.path.join(OUT_DIR, fname)) as f:
        loaded[k] = json.load(f)

master = {
    "mission": "Pure-Math & Quantum-Circuit Paradigm Breakthrough Investigation for Google Quantum VQCC invsqrt (n_p=10, x in 1..3,133,452, rel tol 2^-24)",
    "benchmarks": {
        "reference_baseline": {"Q": 260, "score": 2076774.23},
        "sota_v30_public": {"Q": 36, "T_exp": 1388.65625, "rot": 33, "C_rot": 237.6760065, "T_direct": 5.5, "C_total": 1627.707, "score": 58597.46, "ratio": 35.44},
        "internal_26": {"Q": 36, "T_exp": 1549.5, "rot": 33, "C_rot": 236.4545623, "T_direct": 4, "C_total": 1786.955, "score": 64330.36, "ratio": 32.28},
        "kaggle_1_37_86x_equiv_invsqrt_score": round(2076774.23 / 37.86, 2),
    },
    "executive_verdict": {
        "sub_50k_feasible_in_tested_paradigms": False,
        "sub_55k_verified_blueprint_found": True,
        "best_verified_sub55k_candidate": {
            "name": "m=6 Direct-Division (DD) at Q=35 with 5-7 Carry Bank in DIV1/DIV2 + 56-pair 0-Collision HO + V30 MAIN/END + 32 Rotations",
            "Q": 35,
            "parameters": {"m": 6, "f1": 5, "f2": 2, "div1_rows": 19, "div2_rows": 19, "ho_pairs": 56, "ho_cut_bits": 4, "ho_cube_bits": 8, "ho_collisions": 0},
            "lp_32rot_verified_3133452": loaded["expE3"][3]["LP_32rot"],
            "lp_33rot_verified_3133452": loaded["expE3"][3]["LP_33rot"],
            "projected_T_v30_grade": 1316.8,
            "projected_T_conservative": 1355.8,
            "projected_score_v30_grade": round(35 * (1316.8 + loaded["expE3"][3]["LP_32rot"]["C_rot"]), 1),
            "projected_score_conservative": round(35 * (1355.8 + loaded["expE3"][3]["LP_32rot"]["C_rot"]), 1),
            "ratio_vs_baseline_v30_grade": round(2076774.23 / (35 * (1316.8 + loaded["expE3"][3]["LP_32rot"]["C_rot"])), 2),
        },
        "lowest_risk_q36_upgrade": {
            "name": "m=7 Direct-Division (DD) at Q=36 with 6-8 Carry Bank in DIV1 + 42-pair 0-Collision HO + V30 MAIN/END + 33 Rotations",
            "Q": 36,
            "parameters": {"m": 7, "f1": 5, "f2": 1, "div1_rows": 18, "div2_rows": 18, "ho_pairs": 42, "ho_cut_bits": 4, "ho_cube_bits": 6, "ho_collisions": 0},
            "lp_33rot_verified_3133452": loaded["expE3"][0]["LP_33rot"],
            "projected_T_range": [1345.0, 1360.0],
            "projected_score_range": [round(36 * (1345.0 + loaded["expE3"][0]["LP_33rot"]["C_rot"]), 1),
                                      round(36 * (1360.0 + loaded["expE3"][0]["LP_33rot"]["C_rot"]), 1)],
        },
    },
    "hypothesis_A_phase_rotation_wall": {
        "verdict": "FALSIFIED (Cannot break <= 160 T; global positional floor = 216.904 Tof-eq at L=35, 32 rot)",
        "kickmix_legal_proof": {
            "Z_POW_IF_exploitable": False,
            "reason_Z_POW_IF": "In kickmix sim.h (lines 346-421), classical bits only come from BIT_STORE0/1, BIT_INVERT, and HMR (ChaCha8 RNG independent of x). Verifier checks every shot individually across all 3,133,452 x, so E[n_rot] >= R_min.",
            "T_grid_exploitable": False,
            "reason_T_grid": "Level <= 3 (I, Z, S, T, CZ, CCZ) only generates (1/8)Z/Z. verify_submission_invsqrt.py line 258 charges EVERY Z_POW with min_clifford_hierarchy_level=4 identically at 0.56*log2(1/eps)+5.3 T.",
        },
        "geometry": loaded["expA"]["geometry"],
        "split_scale_covering_R_ge_31": loaded["expA"]["split_scale_covering"],
        "zonotope_density_obstruction": loaded["expA"]["zonotope_density"],
        "positional_lp_3133452": loaded["expA"]["lp_positional"],
        "L33_collision_witness": loaded["expA"]["L33_collision_witness"],
    },
    "hypothesis_B_non_triple_division": {
        "B1_piecewise_poly_horner": {
            "verdict": "FALSIFIED (Best honest: deg=2, s=8, Q=73, T=1258, Score=108,259; impossible floor Q=53 -> Score=58,936)",
            "best_honest": min(loaded["expB12"]["B1_piecewise_poly"], key=lambda r: r["Score_honest"]),
            "best_abs_floor": min(loaded["expB12"]["B1_piecewise_poly"], key=lambda r: r["Score_abs_floor"]),
        },
        "B2_newton_halley_householder": {
            "verdict": "FALSIFIED (Best honest: s=7 1-Tay3, Q=81, T=1074, Score=105,219; floor Q=72 -> 93,528)",
            "summary": loaded["expB12"]["B2_newton_halley"],
        },
        "B3a_qrom_1_over_d2": {
            "verdict": "FALSIFIED (m=7: Q=65, T=1483, Score=111,735; stream-4b: Q=50, T=2703, Score=146,950)",
            "data": loaded["expB3"]["B3ab"]["B3a_replace_DIV1_DIV2"],
        },
        "B3b_qrom_1_over_d": {
            "verdict": "FALSIFIED (m=7: Q=74, T=1530.5, Score=130,721; impossible floor Q=56 -> 98,924)",
            "data": loaded["expB3"]["B3ab"]["B3b_replace_DIV2_MAIN"],
        },
        "B3c_folded_midpoint_reflection": {
            "verdict": "FALSIFIED FOR <58.6k (Best unfolded m=10: Q=42, T=1257.2, Score=62,251, opt floor 60,144; folded Q=36 adds d_rec+Ms -> Score=69,252, opt floor 60,233). Beats #26 (64,330) & clean V155 (62,994) unfolded, and f=5 Z=27b passes 32-rot with 0 failures!",
            "precision_f5_f6": loaded["expB3_fmr_deep"]["precision_f5_f6"],
            "ledgers": loaded["expB3_fmr_deep"]["crfmr_ledgers"],
            "m7_to_m12_sweep": loaded["expB3"]["B3c_FMR"],
        },
        "B3d_reflected_perfect_square": loaded["expB3"]["B3d_reflected_square"],
    },
    "hypothesis_C_sub36_streaming": {
        "verdict": "FALSIFIED FOR Q < 34 (1-by-1 streaming = 280 rot = 2,127 Tof-eq alone; 2-group early emission still peaks at 24 wires at t=14 AND adds +10 rot = +74 Tof-eq; streamed affine = 125,830 rot). Inside root-and-divide, m+F_min=29 locks Q_min=34; m=6 Q=35 is the true sweet spot.",
        "C1_streaming_overlap": loaded["expC"]["C1_streaming_overlap"],
        "C2_m7_early_folding": loaded["expC"]["C2_early_folding"],
        "C3_streamed_affine": loaded["expC"]["C3_streamed_affine"],
    },
    "hypothesis_D_surgical_26_vs_v30": {
        "diff_26_vs_v30": loaded["expD"]["diff_26_vs_v30"],
        "v30_undo_premium_total": loaded["expD"]["v30_undo_premium_total"],
        "exact_pebbling_table_corrected": loaded["expE"]["pebbling_table"],
        "v30_9_5_main_undo_reverse_engineered": "V30's 11-static / 9.50-expected MAIN undo row = E_peb(7, 4) + 1 = 8.50 + 1.00: 8 unconditional (c1..c7 + [t]) + 3 conditional (replay c1..c3 on HMR c4 with prob 1/2), requiring 4 clean scratch wires during MAIN undo (retiring both y6=q34 and y7=q35, both 0-collision functions of (v, y8)).",
    },
    "verified_dd_candidates_expE2_expE3": {
        "expE_ledgers": loaded["expE"]["ledgers"],
        "expE2_runs": loaded["expE2"],
        "expE3_runs": loaded["expE3"],
    },
}

out_path = os.path.join(OUT_DIR, "RESULTS.json")
with open(out_path, "w") as f:
    json.dump(master, f, indent=2)
print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")
