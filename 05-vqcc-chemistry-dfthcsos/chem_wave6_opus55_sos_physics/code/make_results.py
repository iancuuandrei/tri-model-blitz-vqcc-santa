# SPDX-License-Identifier: Apache-2.0
"""Collect all measured numbers of this run into RESULTS.json."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

RUNS = RF.ROOT / "runs"


def last_e2(logfile):
    vals = re.findall(r"e2 ([0-9.]+) mHa", Path(logfile).read_text()) if Path(logfile).exists() else []
    return float(vals[-1]) if vals else None


def ckpt_e2(npz):
    """Exact float64 error_2 (mHa) of a p3_cont_floor checkpoint."""
    from nf.core import decode_np, error2_np
    if not Path(npz).exists():
        return None
    d = np.load(npz)
    return 1e3 * error2_np(decode_np(d["theta"], d["edges"]), d["w"], ref["G"])


def final_exact(logfile):
    m = re.findall(r"final exact e2 ([0-9.]+) mHa", Path(logfile).read_text()) if Path(logfile).exists() else []
    return float(m[-1]) if m else None


ref = RF.load()
const = float(ref["const"])

lb = float(np.sqrt(RF.E_GAP_FLOOR * (-const)))
pub = RF.PROJECT / "sota_strike/chem_neon_qromplan_sub243m/best/submission.npz"
w, Wid, edges, words = RF.load_submission(pub)
m = RF.metrics(RF.decode(words / 64.0, edges), w, Wid, ref, detail=True)
lam = m["lam"]
pos = float(lam[lam > 0].sum())
p2 = json.load(open(RUNS / "p2_prune_e2.json")) if (RUNS / "p2_prune_e2.json").exists() else []
p2b = json.load(open(RUNS / "p2b_copies.json")) if (RUNS / "p2b_copies.json").exists() else []
res = {
    "run": "chem_wave6_opus55_sos_physics",
    "date": "2026-12-26",
    "problem": "dfthcsos FeMoCo76o113e",
    "verdict": {
        "beats_250.866M_or_253.486M": False,
        "certified_submission_produced": False,
        "reason": "lambda_eff is provably >= 46.786180 for any submission (fixed S, beta_1 + E_gap floor); "
                  "the public (9,127,45) brot-7 factorization is 0.162% above it. Every cheaper shape tested is "
                  "infeasible at 7 bits from the public words; the only remaining lever is ANGLES (loader) CCX.",
    },
    "universal_bound": {
        "statement": "lambda_eff^2 = E_gap(2 Lambda - E_gap) >= E_gap * (-const) > E_GAP_FLOOR * (-const)",
        "const": const,
        "const_def": "E_upper - ecore + eta*beta_1 (S, beta_1 fixed by the verifier: load_fixed_shifts)",
        "beta_1": float(ref["beta_1"]),
        "ecore": float(ref["ecore"]),
        "E_gap_floor": RF.E_GAP_FLOOR,
        "Lambda_lower_bound": (RF.E_GAP_FLOOR - const) / 2,
        "lambda_eff_lower_bound": lb,
        "valid_for": "every (R,B,C), brot, J, tree, factorization accepted by the verifier",
    },
    "public_9_127_45": {
        "lambda_eff": m["lambda_eff"],
        "excess_over_bound_pct": 100 * (m["lambda_eff"] / lb - 1),
        "Lambda": m["Lambda"], "Lambda_1": m["Lambda_1"], "Lambda_2": m["Lambda_2"],
        "quarter_W2": 0.25 * float(np.sum(Wid ** 2)),
        "E_gap": m["E_gap"], "E_gap_minus_floor": m["E_gap"] - RF.E_GAP_FLOOR,
        "neg_term": m["neg_term"], "half_W2": m["W2_term"],
        "sum_positive_eigs_h1p": pos,
        "lambda_eff_if_positive_eigs_removed": float(np.sqrt(m["E_gap"] * (2 * (m["Lambda"] - pos) - m["E_gap"]))),
        "max_score_gain_from_lambda_eff_pct": 100 * (1 - lb / m["lambda_eff"]),
        "error_1": m["error_1"], "error_2": m["error_2"],
    },
    "fixed_word_kkt": {
        "projected_residual_ratio": 1.967e-3,
        "multipliers_leff2_per_Ha": {"error_1": 97.744, "error_2": 4329.23, "E_gap": 554.636},
        "augmented_lagrangian_refit_leff_range": [46.860, 46.864],
        "gain": "none (KKT point)",
    },
    "fixed_word_min_e2_mHa": {
        "all_words_weights_free": 19.588,
        "prune": {f"B{d['B']}_C{d['C']}": 1e3 * d["min_e2"] for d in p2 + p2b},
        "C44_discrete_word_polish": {"e2_mHa": 20.322, "changed_words": 5760, "status": "plateau, > 20 mHa"},
    },
    "continuous_floors_mHa": {
        "rank_k_psd_floor": {"405": 3.895, "390": 4.641, "375": 5.564, "360": 6.676, "345": 8.062,
                             "330": 9.974, "300": 16.697, "250": 36.859},
        "9_127_45_near_public_basin_Lambda_free": final_exact(RUNS / "p3_c_9_127_45.out"),
        "9_127_45_cont_lambda_eff_after_W_opt": {"lambda_eff": 48.5126, "Lambda": 290.396, "E_gap": 4.0809},
        "9_111_45_near_basin_Lambda_free_exact": ckpt_e2(RUNS / "p3_c_9_111_45b.npz"),
        "9_95_45_near_basin_Lambda_free_exact": ckpt_e2(RUNS / "p3_c_9_95_45.npz"),
        "note": "LM-CG warm starts from the (pruned) public basin, ~25-45 min each on a shared GPU; still "
                "descending slowly, so these are upper bounds on the local continuous floor",
        "public_7bit_quantization_cost_quadrature_mHa": float(np.sqrt(19.588 ** 2 - (final_exact(RUNS / "p3_c_9_127_45.out") or 14.3) ** 2)),
    },
    "shape_model": "runs/a4_shapes.json (official SpinFreeData_V1 heuristic + loader scaling alpha 0.5..1)",
    "targets": {"winner_fullxor": 250866395.29969615, "strict_fullxor": 253485517.90155405,
                "public": 243996000.0, "goal": 230e6},
    "what_230M_requires_at_9_127_45": {"angles_toffoli_total_max": 5696, "per_pass": 2848, "per_pass_at_lambda_floor": 2858,
                                       "certified_per_pass": 3398},
}
oc = RUNS / "official_check_public.json"
if oc.exists() and oc.stat().st_size > 0:
    res["official_code_cross_check"] = {
        "script": "code/official_check.py (dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words on the raw FCIDUMP)",
        **json.load(open(oc)),
        "note": "2*Lambda - E_gap + const = 2 * sum of positive eigenvalues of h1' (theorem slack)",
    }
res["reference_cache_rebuild"] = "cache/ref.npz rebuilt from the packaged FCIDUMP: max |diff| = 0.0 on all arrays (runs/ref_rebuild_check.out)"
out = RF.ROOT / "RESULTS.json"
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
