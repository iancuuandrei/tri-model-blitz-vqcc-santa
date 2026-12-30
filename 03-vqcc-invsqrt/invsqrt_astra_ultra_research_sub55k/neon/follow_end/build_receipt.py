import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
from pathlib import Path

FE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end")
OUT = FE / "work" / "output"
SRC_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\source.zip")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    build_j = load("build.json")
    stages_j = load("stages.json")
    domain_j = load("domain.json")
    cost_j = load("cost_proof.json")
    meas_j = load("measurement_proof.json")
    aff_j = load("affine_proof.json")
    rt_j = load("kickmix_roundtrip.json")
    vqk_cost = load("vqk_cost_local.json")
    vqk_s1 = load("vqk_verify_local.json")
    vqk_s2 = load("vqk_verify_local_s2.json")
    vqk_s3 = load("vqk_verify_local_s3.json")

    vqk_runs = [vqk_s1, vqk_s2, vqk_s3]
    vqk_mean_score = sum(r["score"] for r in vqk_runs) / len(vqk_runs)
    vqk_mean_toff = sum(r["toffoli_count"] for r in vqk_runs) / len(vqk_runs)

    receipt = {
        "schema": "vqcc_invsqrt_follow_end_receipt_v1",
        "workspace": str(FE),
        "baseline": {
            "release": "cube3",
            "source_zip_sha256": sha256(SRC_ZIP),
            "official_3_salt_mean": 60741.756564,
            "expected_toffolis": 1451.5,
            "analytical_score": 60741.77116774499,
            "min_margin_units": 61689477,
            "end_ledger": {
                "digits": 8.0,
                "class": 10.0,
                "rotations": 104.5,
                "unclass": 1.0,
                "undigits": 15.0,
                "total": 138.5,
            },
        },
        "optimized": {
            "modified_files": ["endpoint.py", "router.py", "scale.py", "shear.py"],
            "patch_file": str(FE / "end_opt.patch"),
            "patch_sha256": sha256(FE / "end_opt.patch"),
            "modified_file_sha256": {
                fn: sha256(FE / "work" / fn)
                for fn in ["endpoint.py", "router.py", "scale.py", "shear.py"]
            },
            "kmx_sha256": cost_j["kmx_sha256"],
            "kmb_sha256": cost_j["kmb_sha256"],
            "kmb_bytes": rt_j["bytes"],
            "qubits": domain_j["qubits"],
            "operations": build_j["operations"],
            "measurements": cost_j["measurements"],
            "end_ledger": {
                **build_j["endpoint"],
                "total": sum(build_j["endpoint"].values()),
            },
            "expected_toffolis": cost_j["expected"],
            "delta_toffolis_vs_cube3": cost_j["expected"] - 1451.5,
            "delta_end_toffolis": sum(build_j["endpoint"].values()) - 138.5,
            "products_by_kind": cost_j["products_by_kind"],
            "products_by_probability": cost_j["products_by_probability"],
            "static_products": cost_j["static"],
            "phases": cost_j["phases"],
            "arbitrary_wires": cost_j["arbitrary_wires"],
            "rotation_equivalents": cost_j["rotation_equivalents"],
            "analytical_score": cost_j["analytical_score"],
            "analytical_score_delta": cost_j["analytical_score"] - 60741.77116774499,
            "affine_rewrites": len(build_j["affine_rewrites"]),
            "quadratic_rewrites": build_j["quadratic"],
        },
        "wins_breakdown": [
            {
                "id": "WIN1_r0_streaming_Mg_and_fused_unclass",
                "files": ["router.py", "endpoint.py", "scale.py"],
                "delta_toffolis": -3.0,
                "components": {
                    "rotations_r0_and_zero_ccz_m_end": -2.0,
                    "unclass_fused_k9": -1.0,
                },
                "summary": "Replaced 5-wire CSWAP chain in r=0 with single cswap(l,d5,d4) + streaming M_g backwards-even (j=24,16,8) and odd (j=4,12,20) chains; repaid all k9=l_pre&h_pre debts and m_end [k==8]&~q=(h_post^k9)&~q as pure Cliffords (0 CCZ in r=0) via pre-undo k9=and_compute(h,a) reused by unclass (0.0 T).",
            },
            {
                "id": "WIN2_q18_restore18_hmr_candc",
                "files": ["shear.py"],
                "delta_toffolis": -0.5,
                "components": {"undigits_q18": -0.5},
                "summary": "Replaced 7.0-T reversible shear restore18 with 6.5-T 2-temp HMR+CANDC schedule: a=m0, b=m0^m1(x,m0), a=m0^m2'(x,b) (m2'=(0^1^3^4^5^b)&(2^3^4)), exact rank-3 output on all 95 care states, 0-T HMR(a) + 0.5-T CANDC(m0) HMR(b).",
            },
            {
                "id": "WIN3_unscale_q2_stump_ccz",
                "files": ["scale.py"],
                "delta_toffolis": -0.5,
                "components": {"class_unscale_q2": -0.5},
                "summary": "Replaced 4.0-T rank-3 POST_Q2 on POST_Q1's 128 survivors with exact 3.5-T Stump-CCZ q2 = L0_base ^ (w2 & (L0 ^ (La & Lb))) using 2 free wires, 0-T HMR(t1), and 0.5-T conditioned CCZ(w2,La,Lb,m_t0) over linearly independent (w2,La,Lb).",
                "masks": {
                    "POST_Q1": [906192070, 2115152606, 270732088],
                    "POST_Q2_STUMP": [1832556271, 1933901273, 920518416, 1197534199, 496780098],
                },
            },
        ],
        "verification": {
            "domain_bitsim": {
                "rows": domain_j["rows"],
                "observables": domain_j["observables"],
                "mask_mismatches": domain_j["mask_mismatches"],
                "phase_mismatches": domain_j["phase_mismatches"],
                "margin": domain_j["margin"],
                "worst_margin_x": domain_j["worst_margin_x"],
                "max_ratio": domain_j["max_ratio"],
                "input_restored": domain_j["input_restored"],
                "scratch_clean": domain_j["scratch_clean"],
                "seconds": domain_j["seconds"],
            },
            "branches_all_outcome_proof": {
                "domain": meas_j["domain"],
                "measurements": meas_j["measurements"],
                "forced_scenarios": len(meas_j["scenarios"]),
                "residual_signs": meas_j["residual_signs"],
                "input_restored": meas_j["input_restored"],
                "scratch_clean": meas_j["scratch_clean"],
                "seconds": meas_j["seconds"],
            },
            "affine_certify": aff_j,
            "kickmix_roundtrip": rt_j,
            "local_vqk_note": "Independent local verifier (vqk, --threads 1 --shots-per-x 1, WSL ulimit -v 983040, non-official local salts). NOT official Google verification.",
            "local_vqk_cost": {
                "num_qubits": vqk_cost["num_qubits"],
                "num_bits": vqk_cost["num_bits"],
                "num_ops": vqk_cost["num_ops"],
                "max_toffoli_count": vqk_cost["max_toffoli_count"],
                "t_like": vqk_cost["t_like"],
                "rotations": vqk_cost["rotations"],
            },
            "local_vqk_verify_runs": [
                {
                    "salt": r["run"]["salt"],
                    "status": r["status"],
                    "score": r["score"],
                    "toffoli_count": r["toffoli_count"],
                    "verified_shots": r["verified_shots"],
                    "failed_shots": r["failed_shots"],
                    "min_margin_units": r["min_margin_units"],
                    "worst_x": r["worst_x"],
                    "reaction_depth": r["reaction_depth"],
                    "seconds": r["run"]["seconds"],
                }
                for r in vqk_runs
            ],
            "local_vqk_3_salt_mean_score": vqk_mean_score,
            "local_vqk_3_salt_mean_toffolis": vqk_mean_toff,
        },
        "negative_evidence_and_bounds": {
            "router_first_switch_undo_tight_42T": "All 6 pairwise GF(2) ranks rank(T(a,b)^T(a',b')) == 2 for (u_hi, v_hi), proving >=3 T per 4-tuple for first(True) and undo (18+18 T) and >=1 T for switch (6 T) under 2+2 pairing.",
            "router_r123_lanes_terms_tight_30T": "Exact bilinear lower bound a+c>=7, b+c>=6, a+b>=6 => a+b+c>=10 T per residue for r=1,2,3.",
            "router_r3_keep_t_live_breakeven": "Keeping t=a&b live across r=3 leaves 1 free wire, forcing g=6,7 >= 4 T (7.5 T exact tie).",
            "digits_w23_q19_45T_exhaustive_0_hits": "Exhaustively scanned all 126 affine hyperplanes L_t (3 each have deg<=2 on {L_t==0}) and all 63*1953=123,039 triples (S,L0,R0) covering both 1-factor and 2-factor b=(L^a)&(R^a): 0 hits for 4.5 T CANDC.",
            "digits_w23_q19_shear_0_hits": "0/621 rank-1 nonlinear shears on measured wire drop degree to <=3; 0/3000 rank-2 shears drop to deg-2.",
            "digits_q18_case1a_2gate_0_hits": "Exhaustively checked all 254 hyperplanes R1, all 8,001 rank-1 a, and all 256 L1(x,a) for 2-gate (a,b)->quad(x,a,b): 0 hits.",
            "digits_q18_given_m0m1_all_m2p_best_rk3": "Exhaustively checked all 32,385 m2'(x,b) pairs given (m0,m1): 16 quadratic hits, minimum symplectic rank = 3 (6.5 T, achieved by our restore18_hmr).",
            "digits_reorder_and_joint_intermediates_0_gain": "No variable can be dropped from q18/q19/w23; q20(q19,w22..25) has MC=2; no shared intermediates make adjacent digits quadratic.",
            "unscale_no_linear_q1": "GF(2) rank of affine columns on P(63) is 31/31 (full rank), proving no non-trivial affine form is constant on P(63).",
            "unscale_p2_tight_2T": "Min Hamming distance of p2=[k==9] on P(63) to any affine form is 15/63, proving deg(g & p2)>=3 => >=2.0 T.",
            "unscale_q1_rank1_floor": "9,703 valid non-trivial rank-1 q1 hits (27,677 trials with mutation around POST_Q1) did not beat |S|=128.",
        },
    }

    out_path = FE / "RECEIPT.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
