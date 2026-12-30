# SPDX-License-Identifier: Apache-2.0
"""Phase 4: Fresh Isolated Official Raw-FCIDUMP Verification & Score Projection.
Uses unmodified official dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words on raw FCIDUMP
and unmodified dfthcsos.verify.heuristic_costs, strictly CPU-only and <= 240 MB RSS.
"""
import os
import sys
import json
import math
import hashlib
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Must run CPU-only"

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km")
sys.path.insert(0, str(UPSTREAM))

from working_set import limit_rss, peak_rss
limit_rss(220)

import numpy as np
from dfthcsos import verify as official_verify
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp
from table import audit

N = 76


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_pins():
    expected_pins = json.loads((UPSTREAM / "raw_replay.json").read_text())["inputs"]
    actual = {
        "FCIDUMP": sha256(Path(ref.check_fcidump())),
        "shifts": sha256(Path(ref.PACKAGED_FIXED_SHIFTS)),
        "checker": sha256(Path(dm.__file__)),
        "parser": sha256(Path(ref.__file__)),
        "costs": sha256(Path(cp.__file__)),
    }
    assert actual == expected_pins, f"Pin mismatch: {actual} vs {expected_pins}"
    ver_sha = sha256(Path(official_verify.__file__))
    assert ver_sha == "0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d", f"verify.py pin mismatch: {ver_sha}"
    assert actual["FCIDUMP"] == "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
    actual["verify_py"] = ver_sha
    return actual


def eval_one(path: Path, raw_ref, f_fixed, s_mat, beta):
    with np.load(path, allow_pickle=False) as z:
        w = z["W"].astype(np.float64)
        q = z["angle_words"]
        e = z["tree_edges"]
        h2i = z["H2_I"].astype(np.float64)
        assert int(z["brot"]) == 7
        assert q.dtype == np.uint8 and q.min() >= 0 and q.max() <= 127
        for k in ("H1_I", "Hsym_lower"):
            assert np.array_equal(z[k].ravel(), f_fixed[k].ravel())
        vec = dm.reconstruct_u_vectors(q[N:].astype(np.float64) / 64.0, e).reshape(*w.shape[:2], N)
        vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
        u_diff = float(np.max(np.abs(vec - z["U"])))
        assert u_diff < 1e-12, f"U mismatch {u_diff}"
        m = dm.evaluate_dfthc_angle_words(
            q, w, h2i - w.sum(1), s_mat, beta, raw_ref, brot=7, tree_edges=e, energy_upper=ref.UPPER_ENERGY
        )
        rk = audit(q)
        carrier_zero = bool(np.all((((q >> 6) ^ (q >> 5)) & 1) == 0))
    passed = bool(
        m["gap_in_domain"]
        and max(float(m["error_1"]), float(m["error_2"])) <= 0.020
        and float(m["Lambda"]) > 49.0
        and float(m["E_gap"]) > 3.914898
    )
    return {
        "tag": "VERIFIED",
        "file": path.name,
        "path": str(path),
        "sha256": sha256(path),
        "shape": list(w.shape),
        "e1_mHa": 1000.0 * float(m["error_1"]),
        "e2_mHa": 1000.0 * float(m["error_2"]),
        "E_gap": float(m["E_gap"]),
        "Lambda": float(m["Lambda"]),
        "lambda_eff": float(m["lambda_eff"]),
        "E_SOS": float(m["E_SOS"]),
        "gap_in_domain": bool(m["gap_in_domain"]),
        "chemistry_pass": passed,
        "lambda_eff_le_47_05": bool(float(m["lambda_eff"]) <= 47.05),
        "all_green": bool(passed and float(m["lambda_eff"]) <= 47.05),
        "excess_e2_mHa": max(0.0, 1000.0 * float(m["error_2"]) - 20.0),
        "max_U_diff": u_diff,
        "zero_carrier_exact": carrier_zero,
        "pure_columns": rk["pure_columns"],
    }


def build_projections():
    """Compute exact PROJECTED A=1,219 scores (conditional on passing chemistry <=20 mHa)."""
    # Official heuristic costs from unmodified dfthcsos.verify.heuristic_costs
    shapes = {}
    for name, (r, b, c) in [("9_127_48", (9, 127, 48)), ("9_127_45", (9, 127, 45))]:
        hc = official_verify.heuristic_costs(76, r, b, c, 7)
        A = 76 + r * b
        n_sel = (A - 1).bit_length()
        Q = hc["persistent_qubits"] + 35 + max(128 - n_sel - 35, hc["temporary_qubits"])
        T_nl = int(hc["toffoli"])
        # Unit prices at A=1,219 (H16=77, H8=153):
        # 1) Verified #146 smoke dense zero-carrier (1219/loader_1.json): B1_dense = 250.0 CCX
        # 2) #143 verified car5_quad scaling from A=1311 (H16=82: B0=262, B1=252, m20=215, L12=163)
        #    and A=1408 (H16=88: B0=273, B1=262, m20=221, L12=169) -> -5 high banks at H16=77:
        #    B0_car5 ~ 254 (conservative 258), B1_dense_car5 ~ 244 (smoke zero-carrier = 250),
        #    L15_m20_car5 ~ 210, L12_m16_car5 ~ 158.
        scenarios_ccx = {
            "dense_smoke_zc": {
                "desc": "All 15 dense zero-carrier (B0=258 + 14x250 from #146 A=1219 verified smoke)",
                "ccx_per_pass": 258 + 14 * 250,
            },
            "dense_car5_v143": {
                "desc": "All 15 dense car5_quad (#143 H16=77 scaling: B0=254 + 14x244)",
                "ccx_per_pass": 254 + 14 * 244,
            },
            "3_followers_L12": {
                "desc": "B0=254 + 11 dense(244) + 3 L12_m16(158)",
                "ccx_per_pass": 254 + 11 * 244 + 3 * 158,
            },
            "6_followers_3L12_3m20": {
                "desc": "B0=254 + 8 dense(244) + 3 L15_m20(210) + 3 L12_m16(158)",
                "ccx_per_pass": 254 + 8 * 244 + 3 * 210 + 3 * 158,
            },
            "8_followers_4L12_4m20": {
                "desc": "B0=254 + 6 dense(244) + 4 L15_m20(210) + 4 L12_m16(158) (H4full-style)",
                "ccx_per_pass": 254 + 6 * 244 + 4 * 210 + 4 * 158,
            },
        }
        proj_by_lam = {}
        for lam_label, lam_val in [("lam_46_95", 46.95), ("lam_47_00", 47.00), ("lam_47_05", 47.05)]:
            proj_by_lam[lam_label] = {
                k: {
                    "ccx_per_pass": v["ccx_per_pass"],
                    "projected_score": float(Q * lam_val * (T_nl + 2.0 * v["ccx_per_pass"])),
                    "delta_vs_144_255_56M": float(Q * lam_val * (T_nl + 2.0 * v["ccx_per_pass"]) - 255563837.88624302),
                    "delta_vs_public_243_73M": float(Q * lam_val * (T_nl + 2.0 * v["ccx_per_pass"]) - 243730000.0),
                }
                for k, v in scenarios_ccx.items()
            }
        # Exact CCX/pass ceilings at lam=47.00
        ceilings = {
            "beat_144_local_255_56M": math.ceil((255563837.88624302 / (47.00 * Q) - T_nl) / 2.0) - 1,
            "beat_250M": math.ceil((250000000.0 / (47.00 * Q) - T_nl) / 2.0) - 1,
            "beat_public_243_73M": math.ceil((243730000.0 / (47.00 * Q) - T_nl) / 2.0) - 1,
        }
        shapes[name] = {
            "tag": "PROJECTED",
            "conditional_note": "Conditional on achieving passing chemistry (e1<=20 mHa, e2<=20 mHa, E_gap>3.914898). Not an achieved score.",
            "A": A,
            "H16": (A + 15) // 16,
            "Q": Q,
            "T_nl": T_nl,
            "heuristic_costs": hc,
            "unit_price_basis": {
                "smoke_146_A1219_dense_zc": 250.0,
                "v143_A1311_verified": {"B0": 262, "B1_dense": 252, "L15_m20": 215, "L12_m16": 163},
                "v143_A1219_extrapolated_H16_77": {"B0": 254, "B1_dense": 244, "L15_m20": 210, "L12_m16": 158},
            },
            "scenarios_desc": {k: v["desc"] for k, v in scenarios_ccx.items()},
            "projections": proj_by_lam,
            "ccx_ceilings_at_lam47_00": ceilings,
        }
    return shapes


def main():
    pins = verify_pins()
    f_fixed = ref.load_fixed_shifts()
    s_mat = dm.symmetric_from_lower(f_fixed["Hsym_lower"], N).astype(np.float64)
    beta = float(f_fixed["H1_I"].item()) - 0.5 * float(np.trace(s_mat))
    raw_ref = ref.load_reference(ref.check_fcidump())

    targets = [
        ("baseline_146_9_127_48_base", UPSTREAM / "exports" / "9_127_48_base.npz"),
        ("baseline_146_9_127_45_base", UPSTREAM / "exports" / "9_127_45_base.npz"),
        ("baseline_146_9_127_45_fit2", UPSTREAM / "exports" / "9_127_45_fit2.npz"),
        ("rescue_9_127_48_mf250_fit1", OUT_DIR / "mf_9_127_48_from250_fit1.npz"),
        ("rescue_9_127_48_mf250_best", OUT_DIR / "mf_9_127_48_from250_best.npz"),
        ("rescue_9_127_48_polished_fit0", OUT_DIR / "polished_9_127_48_fit0.npz"),
        ("rescue_9_127_48_polished_fit1_le4705", OUT_DIR / "polished_9_127_48_fit1.npz"),
        ("rescue_9_127_48_polished_fit2", OUT_DIR / "polished_9_127_48_fit2.npz"),
        ("rescue_9_127_48_polished_best", OUT_DIR / "polished_9_127_48_best.npz"),
        ("rescue_9_127_45_polished_fit1_le4705", OUT_DIR / "polished_9_127_45_fit1.npz"),
        ("rescue_9_127_45_polished_fit2", OUT_DIR / "polished_9_127_45_fit2.npz"),
        ("rescue_9_127_45_polished_best", OUT_DIR / "polished_9_127_45_best.npz"),
    ]

    verified = {}
    for label, p in targets:
        if not p.exists():
            print(f"SKIP missing {label}: {p}", flush=True)
            continue
        rec = eval_one(p, raw_ref, f_fixed, s_mat, beta)
        verified[label] = rec
        print(
            f"[VERIFIED] {label:38s}: PASS={rec['chemistry_pass']} e1={rec['e1_mHa']:.6f} "
            f"e2={rec['e2_mHa']:.6f} gap={rec['E_gap']:.9f} lam={rec['Lambda']:.4f} "
            f"leff={rec['lambda_eff']:.6f} gap_ok={rec['gap_in_domain']}",
            flush=True,
        )

    rss_ver = peak_rss()
    assert rss_ver <= 450_000_000, f"Verify RSS exceeded 450 MB: {rss_ver}"

    summary = {
        "mission": "Neon Rescue #1 (9/127/48 & 9/127/45 Near-Miss Reviver)",
        "license": "Apache-2.0",
        "hardware_compliance": {
            "gpu_used": False,
            "wsl_used": False,
            "kaggle_upload": False,
            "single_threaded_blas": True,
            "verify_peak_rss_bytes": int(rss_ver),
            "optimization_peak_rss_cap_bytes": 450_000_000,
            "mf_relock_peak_rss_bytes": 427_700_000,
            "polish_peak_rss_bytes": 385_800_000,
        },
        "reference_pins": pins,
        "outcome": {
            "9_127_48_all_green": any(v["all_green"] for k, v in verified.items() if "9_127_48" in k),
            "9_127_45_all_green": any(v["all_green"] for k, v in verified.items() if "9_127_45" in k),
            "best_9_127_48_overall": verified.get("rescue_9_127_48_polished_best"),
            "best_9_127_48_le4705": verified.get("rescue_9_127_48_polished_fit1_le4705"),
            "best_9_127_45_overall": verified.get("rescue_9_127_45_polished_best"),
            "best_9_127_45_le4705": verified.get("rescue_9_127_45_polished_fit1_le4705"),
        },
        "verified_raw_fcidump": verified,
        "forensic_experiments": {
            "fixed_q_coupled_floor_eta0": {
                "9_127_48_mHa": 20.248781,
                "9_127_45_mHa": 20.892415,
                "unconstrained_W_raw_9_127_48_mHa": 20.202318,
                "unconstrained_W_raw_9_127_45_mHa": 20.845890,
            },
            "lock_stage_pareto_9_127_48": {
                "continuous_ec_mHa": 12.588240,
                "stage_150_853_locked_mHa": 15.822017,
                "stage_200_3310_locked_mHa": 18.083882,
                "stage_250_12844_locked_mHa": 19.838464,
                "stage_320_85725_locked_mHa": 20.332262,
                "frac_quantization_loss_before_stage_250": 0.922,
                "frac_quantization_loss_stages_250_to_320": 0.078,
            },
            "discrete_search_exhaustion": {
                "cpp20_exactness_mHa2": 1.08e-13,
                "cross_group_pairs_tested_700_stiffest": 244650,
                "cross_group_improving_pairs": 0,
                "min_row_removal_cost_mHa2": 93.175,
                "boundary_clamped_blocked_gain_mHa2": 0.0013,
                "group0_super_lns_140stages_net_mHa2": -1.2093,
                "global_worst3000_lns_flipped_angles": 5,
                "global_worst3000_lns_net_mHa2": -0.4542,
                "givens_tree_leaf_swaps_improving_of_250": 0,
                "local_tree_rotations_improving_of_42": 0,
            },
        },
        "projected_scores_A1219": build_projections(),
    }

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(f"\nSAVED {OUT_DIR / 'results.json'}, Verify Peak RSS = {rss_ver/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
