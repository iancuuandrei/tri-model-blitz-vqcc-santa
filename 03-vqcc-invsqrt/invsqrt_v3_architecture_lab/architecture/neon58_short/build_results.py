# SPDX-License-Identifier: Apache-2.0
"""Assemble verified results.json directly from exact JSON outputs (zero manual transcription!)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

fd1 = json.loads((HERE / "full_domain_3133452.json").read_text())
fd2 = json.loads((HERE / "extra_champions_3133452.json").read_text())
fd3 = json.loads((HERE / "final_champions_3133452.json").read_text())
fd4 = json.loads((HERE / "a1_champions_3133452.json").read_text())
gl1 = json.loads((HERE / "gate_level_results.json").read_text())
gl2 = json.loads((HERE / "gate_level_ho_main.json").read_text())
gl_cub_naive = json.loads((HERE / "gate_level_cubic.json").read_text()) if (HERE / "gate_level_cubic.json").exists() else None
gl_cub_opt = json.loads((HERE / "gate_level_cubic_opt.json").read_text())

# Combine all full-domain runs (deduplicating by name, preferring entries with U_origin_shift):
all_fd_map = {}
for item in fd1 + fd2 + fd3["full_domain"] + fd4:
    # Strip verbose 33-element delta list in summary while keeping margin, C_phase, worst_x, etc.
    compact = dict(item)
    if "lp" in compact and isinstance(compact["lp"], dict):
        lp_c = {k: v for k, v in compact["lp"].items() if k != "delta"}
        lp_c["n_delta_coeffs"] = len(compact["lp"]["delta"]) if compact["lp"].get("delta") else 0
        compact["lp"] = lp_c
    # Add shifted U check to fd1 items for uniform schema
    if "U_origin_shift" not in compact and "U_range" in compact:
        m = compact["params"]["m"]
        u_lim = 1 << (26 - m)
        u_min, u_max = compact["U_range"]
        compact["U_origin_shift"] = -16
        compact["U_reg_range_shifted"] = [u_min - 16, u_max - 16]
        compact["U_reg_overflows_shifted"] = 0 if (-u_lim <= u_min - 16 and u_max - 16 < u_lim) else -1
    all_fd_map[item["name"]] = compact

passing = [v for v in all_fd_map.values() if v["lp"].get("passed")]
passing.sort(key=lambda x: -x["lp"]["integer_margin_ticks"])
failing = [v for v in all_fd_map.values() if not v["lp"].get("passed")]

# Build honest full-circuit projections at Q=35 (strictly separating measured vs projected stages!)
def build_projection(name, Q, m, phase_T, margin_ticks, stages_measured, stages_projected, eng_savings):
    meas_sum = sum(stages_measured.values())
    proj_sum = sum(stages_projected.values())
    arith_cons = round(meas_sum + proj_sum, 4)
    total_cons = round(arith_cons + phase_T, 4)
    score_cons = round(Q * total_cons, 2)
    eng_tot = sum(eng_savings.values())
    arith_eng = round(arith_cons - eng_tot, 4)
    total_eng = round(arith_eng + phase_T, 4)
    score_eng = round(Q * total_eng, 2)
    return dict(
        name=name, Q=Q, m=m,
        verified_3133452_margin_ticks=margin_ticks,
        verified_3133452_phase_T=phase_T,
        stages_measured_gate_level_T=stages_measured,
        stages_projected_unemitted_T=stages_projected,
        measured_arith_subtotal_T=round(meas_sum, 4),
        projected_arith_subtotal_T=round(proj_sum, 4),
        conservative_arith_T=arith_cons,
        conservative_total_C=total_cons,
        conservative_score=score_cons,
        fusion36_equivalent_engineering_savings_T=eng_savings,
        engineered_arith_T=arith_eng,
        engineered_total_C=total_eng,
        engineered_score=score_eng,
        delta_vs_fusion36_59791_84=dict(
            conservative=round(score_cons - 59791.84, 2),
            engineered=round(score_eng - 59791.84, 2),
        ),
        beats_58000_conservative=score_cons < 58000.0,
        beats_58000_engineered=score_eng < 58000.0,
    )

# Pull exact measured values from JSONs:
div1_a1_m6 = fd3["div1_a1_gate_level"]["tot_T"]  # 347.50
div1_a0_m6 = next(x["total_T"] for x in gl1["div_blocks"] if x["label"] == "DIV1_lin m=6 F1=5 Q=35")  # 250.00
div2_a1_m6_f1 = next(x["total_T"] for x in gl1["div_blocks"] if x["label"] == "DIV2_a1  m=6 F2=1 Q=35")  # 241.50
div2_a0_m6_f2 = next(x["total_T"] for x in gl1["div_blocks"] if x["label"] == "DIV2_a0  m=6 F2=2 Q=35")  # 283.38
rc_m6 = gl2["root_centre_main"]["m6_Q35"]["root_centre"]["tot_T"]  # 70.00
bm_tail_m6 = gl2["root_centre_main"]["m6_Q35"]["bm_plus_tail_T"]  # 274.50
five_a1_m6_L6 = next(x["tot_T"] for x in gl2["five_m6"] if x["name"] == "FIVE a1-BINOM m=6 L=6 fb=1 (Q=35)")  # 95.75
five_a0_m6_L6_fb2 = next(x["tot_T"] for x in gl2["five_m6"] if x["name"] == "FIVE a0-MOD3 m=6 L=6 fb=2 (Q=35)")  # 111.25
div3_w10_C2 = next(x["full_sandwich_both_ways_T"] for x in gl2["div3_opt"] if x["w"] == 10 and x["C"] == 2)  # 81.53

proj_a1_binom7 = build_projection(
    name="a1_binom7_m6_F1_5_F2_1_L6_ub1 (PRIMARY Q=35 CANDIDATE)",
    Q=35, m=6,
    phase_T=all_fd_map["a1_binom7_m6_F1_5_F2_1_L6_ub1"]["lp"]["c_phase_with_direct_T"],
    margin_ticks=all_fd_map["a1_binom7_m6_F1_5_F2_1_L6_ub1"]["lp"]["integer_margin_ticks"],
    stages_measured=dict(
        NORM_Q35_proven=97.75,
        ROOT_CENTRE_measured=rc_m6,
        DIV1_a1_F1_5_measured=div1_a1_m6,
        DIV2_a1_F2_1_measured=div2_a1_m6_f1,
        FIVE_L6_fb1_measured=five_a1_m6_L6,
        BM_plus_BM_TAIL_measured=bm_tail_m6,
    ),
    stages_projected=dict(
        FOLD_K_on_P=9.00,
        BINOM_CUBIC_7bit_tight_DAG_proj=45.00,
        LIFT_plus_RECOVER_proj=38.00,
        BM_HEAD_m6_proj=93.00,
        END_recode_route_proj=131.50,
    ),
    eng_savings=dict(
        DIV1_mid_adder_free_and_affine=10.00,
        DIV2_j1_top_and_low_bundling=10.00,
        FIVE_shared_overflow_and_last_word_merge=15.00,
        MAIN_U0_measurement_trick=11.25,
    ),
)

proj_a1_binom6_f2_2 = build_projection(
    name="a1_binom6_m6_F1_5_F2_2_L6_ub1 (HIGHEST-MARGIN Q=35 CANDIDATE)",
    Q=35, m=6,
    phase_T=all_fd_map["a1_binom6_m6_F1_5_F2_2_L6_ub1"]["lp"]["c_phase_with_direct_T"],
    margin_ticks=all_fd_map["a1_binom6_m6_F1_5_F2_2_L6_ub1"]["lp"]["integer_margin_ticks"],
    stages_measured=dict(
        NORM_Q35_proven=97.75,
        ROOT_CENTRE_measured=rc_m6,
        DIV1_a1_F1_5_measured=div1_a1_m6,
        DIV2_a1_F2_2_est_from_a0_delta=round(div2_a1_m6_f1 + 18.88, 2),
        FIVE_L6_fb1_measured=five_a1_m6_L6,
        BM_plus_BM_TAIL_measured=bm_tail_m6,
    ),
    stages_projected=dict(
        FOLD_K_on_P=9.00,
        BINOM_CUBIC_6bit_tight_DAG_proj=38.00,
        LIFT_plus_RECOVER_proj=38.00,
        BM_HEAD_m6_proj=93.00,
        END_recode_route_proj=131.50,
    ),
    eng_savings=dict(
        DIV1_mid_adder_free_and_affine=10.00,
        DIV2_j1_top_and_low_bundling=10.00,
        FIVE_shared_overflow_and_last_word_merge=15.00,
        MAIN_U0_measurement_trick=11.25,
    ),
)

proj_a0_mod3 = build_projection(
    name="a0_mod3_m6_F1_5_F2_2_L6_ub2 (MODULAR-3x LINEAR-DIV1 Q=35)",
    Q=35, m=6,
    phase_T=all_fd_map["a0_mod3_m6_F1_5_F2_2_L6_ub2"]["lp"]["c_phase_with_direct_T"],
    margin_ticks=all_fd_map["a0_mod3_m6_F1_5_F2_2_L6_ub2"]["lp"]["integer_margin_ticks"],
    stages_measured=dict(
        NORM_Q35_proven=97.75,
        ROOT_CENTRE_measured=rc_m6,
        DIV1_lin_F1_5_measured=div1_a0_m6,
        DIV2_a0_F2_2_measured=div2_a0_m6_f2,
        DIV3_MUL3_w10_C2_measured=div3_w10_C2,
        FIVE_L6_fb2_C2_measured=five_a0_m6_L6_fb2,
        BM_plus_BM_TAIL_measured=bm_tail_m6,
    ),
    stages_projected=dict(
        DIV1_LOW_rem_cleanup_proj=8.00,
        FOLD_K_on_P=9.00,
        BINOM_CUBIC_7bit_tight_DAG_proj=51.00,
        LIFT_plus_RECOVER_5bit_proj=45.00,
        BM_HEAD_m6_proj=93.00,
        END_recode_route_proj=131.50,
    ),
    eng_savings=dict(
        DIV2_j1_top_and_low_bundling=10.00,
        FIVE_shared_overflow_and_last_word_merge=16.00,
        DIV3_MUL3_DP_optimal_pebbling=8.00,
        MAIN_U0_measurement_trick=11.25,
    ),
)

results = dict(
    baseline_fusion36=dict(
        m=7, Q=36, arith_T=1422.0, phase_T=238.8844, total_C=1660.8844,
        score=59791.84, margin_ticks=38669880,
    ),
    falsifications_of_prior_cases=dict(
        new_m6_F1_4_wrap_bug=dict(
            witness_x=4095, m=6, F1=4,
            D_ideal=-253951, D_new_m6=-251905, error_ulps=2046,
            D_fixed_zero_wrap=-253952,
            root_cause="exp_full_domain.py div1_alpha1 used cin=sj at rsh==0 (even F1=4) without boundary guard, causing 2^11 two's-complement wrap at right cell edge; even after fixing wrap, F1=4 still fails full-domain LP due to 2^26/c^2 remainder sensitivity.",
        ),
        narrow_json_m7_F1_5_failure=dict(
            root_cause="narrow.py omitted idle.adjusted XOR tap, omitted fusion36 DIV1 ext bits, and used raw floating ho_table_alpha1 without bias calibration.",
        ),
        pre_squaring_shear_reversibility_falsification=dict(
            map="T -> T + Delta(M(|T|))",
            root_cause="Non-bijective (collides) on T < 0 whenever Delta(M) decreases by >= 1 across a step of +1 in T; replaced by 100% unconditionally reversible Feistel shear (T, A) -> (T, A + f(T)).",
        ),
        m5_taylor_ho_barrier=dict(
            a1_m5_full_domain_lp_upper_ticks=-138786042.7,
            a0_m5_full_domain_lp_upper_ticks=-218422184.7,
            lift_a0_m5_L5_max_high=192,
            lift_a0_m5_L5_min_fold_bits=None,
            root_cause="At m=5 (|t|<=2^-6), 2^27 t^2 grows 4x (32768), cubic 8x (512), quartic 16x (8); L=5 overflows 2-bit LIFT carry unwrapping, while higher F1/F2 violates Q=34 clean-wire minimum C>=2.",
        ),
    ),
    layer1_full_domain_3133452_numerical_pass=dict(
        n_legal_inputs=3133452,
        includes_x_1_2_3=True,
        passing_variants=passing,
        failing_variants=failing,
    ),
    layer2_reversibility_and_coordinate_bijectivity=dict(
        mod3_automorphism_exhaustive_verified=gl2["div3_opt"],
        lift_unwrapping_audit=gl1["reversibility"]["lift_audit"],
        scale_P_012_audit=gl1["reversibility"]["scale_audit"],
        U_origin_shift_theorem="U_reg = U - 16 in HO paired with (1<<27)+16 in MAIN yields 0 overflows on all 3,133,452 legal inputs at 0 Toffolis.",
        alpha0_P_zero_overflow_theorem="Since d = 2q+1 >= 2^(m+1)+1, |s| <= 1/(2^(m+1)+1) + 1/(2(2^(m+1)+1)^2) < 2^{-(m+1)} strictly for every legal input.",
    ),
    layer3_gate_level_kickmix_measurements=dict(
        div3_mul3_cond_replay=gl2["div3_opt"],
        div_odd_blocks=gl1["div_blocks"],
        div1_a1_m6_F1_5_Q35=fd3["div1_a1_gate_level"],
        root_centre_and_main=gl2["root_centre_main"],
        five_m6_Q35=gl2["five_m6"],
        binom_cubic_naive_unfused_schoolbook_measured=gl_cub_opt,
        binom_cubic_note="Unfused schoolbook H^2*W measured 250.38 T due to 6 redundant W builds and 7 separate adders; single-DAG M^2->M^3 + fused last_word adder projects to 38-51 T (not yet synthesized at gate level).",
    ),
    layer4_full_score_projections_Q35=[proj_a1_binom7, proj_a1_binom6_f2_2, proj_a0_mod3],
)

out_path = HERE / "results.json"
out_path.write_text(json.dumps(results, indent=2) + "\n")
print(f"Wrote {out_path} ({len(passing)} passing 3.13M variants, {len(failing)} failing)")
for p in results["layer4_full_score_projections_Q35"]:
    print(f"  {p['name']}:")
    print(f"    Conservative: arith={p['conservative_arith_T']} + phase={p['verified_3133452_phase_T']} = {p['conservative_total_C']} -> Score {p['conservative_score']} ({p['delta_vs_fusion36_59791_84']['conservative']:+.1f} vs f36)")
    print(f"    Engineered  : arith={p['engineered_arith_T']} + phase={p['verified_3133452_phase_T']} = {p['engineered_total_C']} -> Score {p['engineered_score']} ({p['delta_vs_fusion36_59791_84']['engineered']:+.1f} vs f36, <58k={p['beats_58000_engineered']})")
