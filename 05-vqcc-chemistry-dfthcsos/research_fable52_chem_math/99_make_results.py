"""Assemble RESULTS.json from the per-script result files (no computation)."""
import json
from pathlib import Path
import fx_common as fx

R = fx.HERE / "results"
def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None

mp = load("01_mpack.json")
law = load("13_law_fit.json")
pol = load("04_polish_s15_63_28d1.json")
qg = load("05_quant_theory_guarded.json")
qw = load("05_quant_theory_w12.json")
rd = load("14_rate_distortion.json")
tie = load("09_tie_guarded_relaxed_mult2.json")
lab = load("12_reduced_n24_s0.json")
ter = load("11_terracini.json")
fro = load("10_frontier.json")
xor = load("08_xor_designs.json")

def slim_round(q):
    d = q[0]
    return {"basin": d["basin"], "shape": d["shape"], "words": d["words"], "e_cont_mHa": d["e_cont_mHa"],
            "chart_metric_max_deviation": d["chart_metric_max_deviation_from_diag_a2"],
            "tree_action_identity_max_err": d["tree_action_identity_max_err"], "kraft_sum": d["kraft_sum"],
            "tree_action_mean": d["tree_action_mean"], "stiffness_weighted_action": d["s2_weighted_action"],
            "entropy_bound_bits": d["entropy_bound_bits"], "trace_T": d["trace_T"],
            "words_for_50_90_99_999_pct_of_trace": d["words_for_50_90_99_999_pct_of_trace"],
            "rounding": [{k: r[k] for k in ("brot", "e2_naive_mHa", "e2_naive_predicted_mHa", "e2_refit_mHa", "rms_du", "rms_du_predicted")} for r in d["rounding"]]}

out = {
    "task": "dfthcsos FeMoCo76o113e capacity / quantisation research (Fable 5.2 sub-agent)",
    "date": "2026-12-26",
    "constraints": {"cpu_only": True, "blas_threads": 2, "peak_ram_per_script_MB": "< 500", "kaggle_uploads": 0},
    "M_pack": mp,
    "capacity_law": {
        "statement": "e2[mHa] ~ kappa / (R B^2), valid for R*C >= 400, unshared frames, R=9..15, B=63..127",
        "fit_RB2": law["fit_e2_all_RC_ge_400"], "fit_psd_core_RB2": law.get("fit_epsd_RC_ge_400"),
        "alternative_regressors": {k: law[k] for k in law if k.startswith("fit_e2_vs")},
        "kappa_screen_mHa": 2.17e6, "kappa_best_effort_mHa": 1.90e6,
        "rows": [{k: v for k, v in r.items() if k != "rank_sweep_mHa"} for r in law["rows"]],
        "rank_sweeps_mHa": {f'{r["R"]},{r["B"]},{r["C"]}': r["rank_sweep_mHa"] for r in law["rows"] if "rank_sweep_mHa" in r},
        "local_optimality_check": pol,
        "status": "measured; exponent not derived"},
    "secant_counts": ter,
    "ten_bit_cliff_unshared": {
        "law": "R*B <= 948  =>  e2 ~ 2290 / B mHa",
        "candidates": [
            {"shape": [15, 63, 28], "law_screen_best_mHa": [36.1, 31.9], "T_heur": 4719, "Q": 386, "ccx_budget_195M": 3026},
            {"shape": [9, 105, 45], "law_screen_best_mHa": [21.7, 19.1], "T_heur": 5973, "Q": 405, "ccx_budget_195M": 2147},
            {"shape": [7, 135, 58], "law_screen_best_mHa": [16.9, 14.9], "T_heur": 6877, "Q": 422, "ccx_budget_195M": 1488},
            {"shape": [6, 158, 70], "law_screen_best_mHa": [14.4, 12.7], "T_heur": 7479, "Q": 423, "ccx_budget_195M": 1175},
            {"shape": [5, 189, 84], "law_screen_best_mHa": [12.0, 10.6], "T_heur": 8381, "Q": 423, "ccx_budget_195M": 724},
            {"shape": [4, 237, 105], "law_screen_best_mHa": [9.6, 8.5], "T_heur": 9709, "Q": 422, "ccx_budget_195M": 72}],
        "verdict": "closed: cheap shapes lack capacity, capable shapes lack budget"},
    "quantisation": {"public_relaxed": slim_round(qg) if qg else None, "cold_13x127x33": slim_round(qw) if qw else None,
                     "brot6_verdict": "blocked at every cost-competitive shape (criterion e_c^2 + 4 e_q7^2 <= 400); no impossibility proof",
                     "best_known_7bit_quant_parts_mHa": {"public_9x127x45": 13.5, "wave12_13x127x33_beam": 15.3}},
    "entropy_ledger": rd.get("capped_allocation") if rd else None,
    "shared_frames": {
        "legal": True, "free_linear_quotient": True,
        "single_mask_exhaustive": [
            {"nominal": [10, 127, 41], "mask": 1600, "rows_total": 1024, "distinct_terms": 143912, "T_heur": 6465, "Q": 405},
            {"nominal": [11, 127, 37], "mask": 1856, "rows_total": 1024, "distinct_terms": 152696, "T_heur": 6439, "Q": 405},
            {"nominal": [12, 127, 34], "mask": 1856, "rows_total": 1024, "distinct_terms": 161840, "T_heur": 6447, "Q": 405},
            {"nominal": [13, 127, 32], "mask": 1856, "rows_total": 1024, "distinct_terms": 170876, "T_heur": 6517, "Q": 405}],
        "random_kernel_search": xor,
        "reduced_model_24_orbitals": lab,
        "real_scale_posthoc_tie": tie,
        "posthoc_tie_long_polish": "m=250: 52.97 mHa after 200 tied iterations, 34.5 mHa after a further 528 evaluations (not converged; process killed by system out-of-memory)",
        "verdict": "combinatorics proved; 'capacity depends only on distinct pair terms' refuted in the reduced model (30-39 % gap recovery); real-scale tied training not done"},
    "frontier": {k: v[:5] if isinstance(v, list) else v for k, v in fro.items() if k != "shared_frame_scenarios"},
    "staged_path": [
        {"stage": "0", "what": "public (9,127,45)", "score_M": 244},
        {"stage": "A", "what": "nominal (13,127,32) + mask 1856, 1024 rows, 10-bit loader", "gate": "cold tied continuous e2 <= 15.0 mHa", "score_M": [222, 228]},
        {"stage": "B", "what": "per-word don't-cares at 10 % extra first-order distortion", "gate": "e2 <= 20 mHa at 5 % after exact weights", "score_M": [204, 210]},
        {"stage": "C", "what": "compiler at the counting bound, J = 6..7", "gate": "measured CCX within 1.1x of the bound", "score_M": 195}],
    "what_175M_needs": "loader <= 1,396 CCX/pass = 93 ANDs per loader <= 209k table bits (33 % of 640k); no verified law supports it",
    "refuted": ["(15,63,28) at 179M", "(9,105,45)/(9,95,45) at 201-215M", "column water-filling as a major lever (3-5 % of bits at equal distortion)",
                "capacity depends only on distinct pair terms under sharing", "tree search as a lever (bounded by 5-8 %)"],
    "not_done": ["real-scale tied (shared-frame) training", "coordinated 6-bit search", "cold low-R runs on the real tensor"],
    "deliverables": ["DOSSIER_FABLE52_CHEM.md", "ROUND1_FABLE.md", "RESULTS.json", "results/*.json", "01..14_*.py, fx_*.py"],
}
fx.dump_json(fx.HERE / "RESULTS.json", out)
print("RESULTS.json written,", (fx.HERE / "RESULTS.json").stat().st_size, "bytes")
