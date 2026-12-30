# SPDX-License-Identifier: Apache-2.0
"""Assemble machine-readable results.json with exact 3.13M obstruction receipts and SHA-256 hashes."""
from __future__ import annotations

import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    cliff_and_bm = json.loads((HERE / "u19_obstruction_proof.json").read_text())
    rec_audit = json.loads((HERE / "recover_collision_audit.json").read_text())

    results = {
        "architecture": "q35_q36_u19",
        "target": "Q = 36 / Q = 35, m = 7, 18-bit P_18 -> 19-bit U_19 (U19_B: U = 2*U_19 + c0, ZERO U[0] wire)",
        "verdict": "PROVED_STRUCTURAL_OBSTRUCTION",
        "summary": (
            "Exact 3,133,452-input minimax LP (gap <= 4 ticks, verified to 0 ticks against council58/skip +38,669,880) "
            "plus exact unitarity & Pigeonhole proofs establish three independent structural obstructions against "
            "U19_B (18-bit P_18 -> 19-bit U_19) and 19->19 P_19 -> U_19 on m = 7. The coordinator's +141M 70k signal "
            "is a 70k-vs-3.13M extreme-value tail cliff (~150M-245M drop on all 3.13M inputs)."
        ),
        "lp_solver_control": {
            "council58_skip_exact_3m": 38669880,
            "council58_skip_expected": 38669880,
            "council58_skip_nofold_notaps_70k": 157857696,
            "council58_skip_nofold_notaps_3m": 10140848,
            "tail_cliff_skip_notaps": -147716848,
        },
        "info_theoretic_3m_ceilings_x_ge_4": {
            "U_perf_20b": {"eU_span": 1.00, "M33": 375211674, "M32": 269729716},
            "ideal_19b_U19_c0": {"eU_span": 2.00, "M33": 338047359, "M32": 233964922},
            "ideal_19b_U19_c1": {"eU_span": 2.00, "M33": 334722289, "M32": 231905902},
            "P18_round_exactH_c0": {"eU_span": 6.02, "M33": 199942184, "M32": 101392882},
            "P18_round_L6_noPar_c0": {"eU_span": 7.48, "M33": 186696089, "M32": 88979631},
            "P18_round_L6_PAR_c0": {"eU_span": 11.38, "M33": -73702029},
            "P18_round_L7_noPar_c0": {"eU_span": 9.18, "M33": 146664433, "M32": 51729401, "bijective": False, "collisions_2p18": 252},
            "P18_round_L7_PAR_c0": {"eU_span": 12.98, "M33": -119290012},
            "D18_round_true_D2_18_L6_sh0_c1": {"eU_span": 12.03, "M33": 80082051, "M32": -5285306, "relU0": 130937351},
        },
        "obstruction_1_D17_precision_wall_3m": {
            "D17_round_EXACT_D2_EXACT_H19_sh-1": {"eU_span": 13.63, "c0": -19872224, "c1": -59120809, "relU0": 56642975},
            "D17_round_EXACT_D2_EXACT_H19_sh0": {"eU_span": 13.63, "c0": -240639351, "c1": -87496501, "relU0": 52955612},
            "D17_round_EXACT_D2_L6_sh-1": {"eU_span": 15.08, "c0": -77422155, "c1": -82912426, "relU0": 38404090},
            "D17_round_D2_17_F2_2_EXACT_H19_sh-1": {"eU_span": 15.17, "c0": -868658228, "c1": -330992084, "relU0": -293567518},
            "D17_round_D2_17_F2_2_EXACT_H19_sh0": {"eU_span": 15.17, "c0": -1003103175, "c1": -298809005, "relU0": -187730119},
            "D17_F5_a15_EXACT_D2_L6_sh1": {"eU_span": 17.50, "c0": -615921300, "c1": -1067332178},
            "D17_F5_a15_D2_17_F2_1_L6_sh0": {"eU_span": 20.62, "c0": -1449942592, "c1": -1255240402},
        },
        "obstruction_2_D18_to_P18_precision_and_unitarity_3m": {
            "D18_a15_D2_18_s_L6_noPar": {
                "sh0_c0": -100162205,
                "sh0_c1": -8896619,
                "sh1_c0": -44700402,
                "sh0_relU0": 46306659,
                "sh1_relU0": 57356487,
                "sh0_c1_all_fmask_0_to_7": {
                    "0": -54582417, "1": -46548647, "2": -47094251, "3": -8896619,
                    "4": -54582417, "5": -46548647, "6": -47094251, "7": -8896619,
                },
            },
            "D18_a15_D2_18_s_L6_PAR": {"sh0_c0": -602464748, "sh0_c1": -962841307},
            "D18_a15_D2_18_s_L7_noPar": {"sh0_c0": -110433590, "sh1_c0": -103724839},
            "D18_a15_D2_18_s_L5_noPar": {"sh0_c1": -60801322, "sh1_c0": -27240913},
            "D18_a15_D2_18_s_EXACT_H19": {"sh0_c1": -30302060, "sh1_c0": -26267879, "sh0_relU0": 50379503},
            "D18_a16_D2_18_s_L6_noPar": {"sh0_c0": -52004379, "sh0_c1": -26393457, "sh1_c0": -49360332},
            "D18_a15_D2_18_1ms_L6_noPar": {"sh2_c1": -54080016},
            "HYB_K5_F5_1ms_D18_L6_noPar": {"sh0_c0": -761785088, "sh0_c1": -317415708},
            "HYB_K6_F5_1ms_D18_L6_noPar": {"sh0_c0": -636362909, "sh0_c1": -432961426},
            "unitarity_proof": {
                "V1_min_3m": -130785,
                "V1_max_3m": 130815,
                "V1_bits_required": 18,
                "total_wires_required_in_DIV2": 19,
                "q255_2p18_to_unique_P18": 131329,
                "q255_compression_ratio": 1.9960861652795652,
                **rec_audit["D18_to_P18_u0_recover"],
            },
        },
        "obstruction_3_P19_to_U19_pigeonhole_and_recover_3m": {
            "P19_s_exactH19_L7_sh-1_x_ge_4": {
                "U19_max": 262142, "C_range": [-1, 8],
                "M33_c0": 78752050, "M33_c1": 91913739, "M33_relU0": 137469465,
                **rec_audit["P19_to_U19_L7_sh-1"],
            },
            "P19_s_exactH19_L7_sh0_x_ge_4": {
                "U19_max": 262143, "C_range": [0, 8],
                "M33_c0": 73235131, "M33_c1": 73990102, "M33_relU0": 129168134,
                **rec_audit["P19_to_U19_L7_sh0"],
            },
            "P19_s_exactH19_L8_sh-1_x_ge_4": {
                "U19_max": 262143, "C_range": [-1, 4],
                "M33_c0": 38295920, "M33_c1": -33965152, "M33_relU0": 72497029,
                **rec_audit["P19_to_U19_L8_sh-1"],
            },
        },
        "cliff_70k_vs_3m": cliff_and_bm["cliff_70k_vs_3m"],
        "bm_sensitivity_3m": cliff_and_bm["bm_sensitivity"],
        "artifact_hashes": {},
    }

    for fname in (
        "REPORT.md",
        "exact_lp_3m.py",
        "fast_models.py",
        "phase1_u19_screen.py",
        "screen_real_frontends_3m.py",
        "check_u19_3m_ceilings.py",
        "rescreen_u19_exact_lp.py",
        "prove_u19_obstructions_3m.py",
        "check_p19_to_u19_3m.py",
        "verify_70k_vs_3m_cliff.py",
        "audit_p19_u19_recover.py",
        "u19_obstruction_proof.json",
        "recover_collision_audit.json",
    ):
        p = HERE / fname
        if p.exists():
            results["artifact_hashes"][fname] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
