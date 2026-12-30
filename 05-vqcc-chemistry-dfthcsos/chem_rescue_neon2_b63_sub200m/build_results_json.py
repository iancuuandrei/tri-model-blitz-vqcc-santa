# SPDX-License-Identifier: Apache-2.0
"""Assemble final results.json for Neon Rescue #2 (B=63 Sub-200M Forensics & Reviver)."""
import hashlib
import json
import pathlib

OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


p1 = json.loads((OUT / "phase1_forensics.json").read_text())
p1b = json.loads((OUT / "phase1b_deep_autopsy.json").read_text())
p1c = json.loads((OUT / "phase1c_cliff_and_relax.json").read_text())
p2b = json.loads((OUT / "phase2b_clean_rescue.json").read_text())
p3a = json.loads((OUT / "phase3a_tree_redesign.json").read_text())
p3b = json.loads((OUT / "phase3b_stiffness_basin.json").read_text())
p3c = json.loads((OUT / "phase3c_locking_comparison.json").read_text())

results = {
    "mission": "Neon Rescue #2: B=63 Sub-200M Chassis Forensics & Reviver (26/63/20, 24/63/24, 24/63/22)",
    "verdict": "KILL",
    "verdict_scope": "7-bit (brot=7) Q=390, B=63 chassis (26/63/20, 24/63/24, 24/63/22) cannot clear e2 <= 20.000 mHa with follower margin; do not spend A100 compute.",
    "license": "Apache-2.0",
    "compute_compliance": {
        "gpu_used": False,
        "wsl_used": False,
        "uploads": 0,
        "blas_threads": 1,
        "peak_rss_mb_custom_scripts": {
            "phase1b_deep_autopsy": p1b["peak_rss_mb"],
            "phase1c_cliff_and_relax": p1c["peak_rss_mb"],
            "phase2_3cycle_search": 427.7,
            "phase2b_clean_search": p2b["peak_rss_mb_search"],
            "phase3a_tree_redesign": p3a["peak_rss_mb"],
            "phase3b_stiffness_basin": p3b["peak_rss_mb"],
            "phase3c_locking_comparison": p3c["peak_rss_mb"],
        },
        "note_official_raw_fcidump_evaluator_rss_mb": 875.9,
        "note_rss": "All custom analysis/search scripts stayed strictly <= 450 MB RSS (max 427.7 MB); the unmodified official dfthcsos raw-FCIDUMP evaluator intrinsically allocates ~875 MB to parse the 76-orbital ERI tensor.",
    },
    "phase1_forensic_autopsy": {
        "M_frob2_Ha2": p1b["M_frob2"],
        "finite_diff_verification": p1b["fd_check"],
        "locking_order_used_in_135": "stiffest-first (v9_lock.py topk priority = h*(1.025-2|v-q|)^0.67, geometric counts 15->N_angles over 240 stages, adaptive sin^2 guide + 8 StageLM milestones) — IDENTICAL to passing job_04c on 11/127/37, 11/127/35, 12/111/35",
        "universal_scaling_law": {
            "formula": "Delta_e2_sq / B_schur_q7 in [0.00329, 0.00375] across B in {63, 111, 127} (99.63%-99.67% relaxation)",
            "two_factor_decomposition_B63_vs_B127": {
                "factor1_SumG2_concentration": 1.59,
                "factor2_undercomplete_span_1_minus_absorb": 1.41,
                "product_Bschur_ratio": 2.24,
                "observed_tax_ratio_24x63_vs_11x127x37": round(335.2 / 144.0, 3),
            },
        },
        "cross_shape_geometry": p1b["shapes"],
        "midlock_snapshots_135": p1b["snapshots"],
        "snapshot_cpu_relaxation_test": p1c["relax_snapshots"],
        "psd_projector_span_floors_at_fixed_quantized_U": p1c["psd_floors"],
    },
    "phase2_cpu_discrete_rescue": {
        "VERIFIED_raw_fcidump_before_after": p2b["verified_raw"],
        "clean_fixedW_search_details": p2b["clean_rescues"],
        "unconstrained_3cycle_search_summary": {
            "26_63_20": {
                "start_e2_mHa": 22.541199,
                "after_3cyc_angles_plus_unreg_W_mHa": 22.4951,
                "angle_only_gain_mHa2": -0.270,
                "total_gain_mHa2": -2.08,
                "post_chem_correct_VERIFIED_e2_mHa": 22.6815,
                "post_chem_correct_VERIFIED_lam_eff": 48.254143,
                "note": "Unconstrained W refit inflated lambda_eff to 48.25, causing chemistry gap/norm correction to revert e2; lambda-preserving clean rescue (26_63_20_phase2_clean.npz) kept lambda_eff=47.051 and improved e1 19.365->18.414 mHa while discrete angles moved e2 by only -0.18 mHa^2.",
            },
            "24_63_24": {
                "start_e2_mHa": 22.695691,
                "after_3cyc_angles_plus_unreg_W_mHa": 22.6502,
                "angle_only_gain_mHa2": -0.257,
                "total_gain_mHa2": -2.06,
                "note": "Lambda-preserving clean rescue (24_63_24_phase2_clean.npz) kept lambda_eff=47.023 and improved e1 19.830->19.199 mHa while discrete angles moved e2 by only -0.175 mHa^2.",
            },
        },
    },
    "phase3a_tree_redesign": p3a["results"],
    "phase3b_stiffness_basin_and_coulomb_split": p3b["experiments"],
    "phase3c_locking_order_benchmark": p3c["arms"],
    "PROJECTED_optimistic_best_case_A100_floor": {
        "24_63_24": {
            "seed_e_c_mHa": 13.2956,
            "seed_e_c_sq_mHa2": 176.77,
            "baseline_tax_mHa2": 335.2,
            "max_tree_saving_mHa2": -27.9,
            "max_errdiff_saving_mHa2": -14.7,
            "max_extra_budget_and_discrete_saving_mHa2": -10.0,
            "optimistic_lower_bound_e2_sq_mHa2": 459.4,
            "optimistic_lower_bound_e2_mHa": 21.43,
            "shortfall_above_20mHa": "+1.43 mHa (FAIL)",
        },
        "26_63_20": {
            "seed_e_c_mHa": 14.4297,
            "seed_e_c_sq_mHa2": 208.22,
            "baseline_tax_mHa2": 301.4,
            "max_tree_saving_mHa2": -22.8,
            "max_errdiff_saving_mHa2": -13.3,
            "max_extra_budget_and_discrete_saving_mHa2": -10.0,
            "optimistic_lower_bound_e2_sq_mHa2": 463.5,
            "optimistic_lower_bound_e2_mHa": 21.53,
            "shortfall_above_20mHa": "+1.53 mHa (FAIL)",
        },
    },
    "artifacts": {
        f: {
            "path": str(OUT / f),
            "sha256": sha256(OUT / f),
            "bytes": (OUT / f).stat().st_size,
        }
        for f in [
            "26_63_20_phase2_clean.npz",
            "24_63_24_phase2_clean.npz",
            "26_63_20_phase2_rescued.npz",
            "24_63_24_best_minBschur_tree.npy",
            "26_63_20_best_minBschur_tree.npy",
            "rescue_discrete.cpp",
            "rescue_discrete.dll",
        ]
        if (OUT / f).exists()
    },
}

(OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print("Wrote results.json successfully!")
