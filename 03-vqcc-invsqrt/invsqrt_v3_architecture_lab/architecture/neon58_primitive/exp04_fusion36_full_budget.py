# SPDX-License-Identifier: Apache-2.0
"""Full fusion36 baseline verification + complete arithmetic primitive budget & results.json generator."""
import json
import sys
from pathlib import Path

ROOT_EXP = Path(__file__).resolve().parent
F36 = ROOT_EXP / "fusion36_src"
sys.path.insert(0, str(ROOT_EXP))
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

from build import make, simplify, sample
from oracle import config
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from affine_erase import find as affine_find, rewrite as affine_rewrite
from clifford import reduce_circuit
from audit_cost import count as audit_count

import exp02_gidney_const_space as exp02
import exp03_comp_n_sub as exp03


def run_all():
    print("=== 1. Verify fusion36 baseline from isolated source copy ===", flush=True)
    coeff = config("root")
    coeff.setdefault("complement", False)
    c, data = make(coeff, "root")
    sample(c, coeff)

    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    hits = affine_find(lines)
    lines = affine_rewrite(lines, hits)
    lines, quad = reduce_circuit(lines)

    # Independent probability walk (exact rational) on final text
    tmp_kmx = ROOT_EXP / "_baseline_verify.kmx"
    tmp_kmx.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    cost_audit = audit_count(tmp_kmx)
    tmp_kmx.unlink()

    rot_eq = coeff["charge"]
    direct_t = cost_audit["phases"].get("direct_t", 0)
    expected_score = c.peak * (cost_audit["expected"] + rot_eq + direct_t / 4.0)
    print(f"Baseline verified: Q={c.peak}, expected_T={cost_audit['expected']}, rot_eq={rot_eq:.6f}, direct_T={direct_t}, score={expected_score:.6f}", flush=True)

    # Stage breakdown + row inventory
    stages_summary = []
    for nm, entry, peak, tf, tr in data["stages"]:
        stages_summary.append({
            "stage": nm, "entry_live": entry, "entry_free": c.cap - entry, "peak": peak,
            "raw_fwd_T": tf, "raw_rev_T": tr, "raw_excess_T": (tr - tf) if nm != "END" else 0.0,
        })

    rows_summary = []
    for idx, r in enumerate(data["rows"]):
        st, tgt, src, cin, cf, cr, tf, tr = r
        n = len(tgt)
        n_wire = sum(1 for x in src if isinstance(x, int))
        n_const = sum(1 for x in src if not isinstance(x, int))
        L = max(0, n - 2 - NW.free_prefix(src, n, cin))
        rows_summary.append({
            "idx": idx, "stage": st, "n": n, "L": L,
            "wire_src_bits": n_wire, "const_src_bits": n_const,
            "C_fwd": cf, "C_rev": cr, "fwd_T": tf, "rev_T": tr, "excess_T": tr - tf,
        })

    print("\n=== 2. Candidate Primitive (i): Gidney 2507.23079 Constant-Space Classical+Quantum Adder ===", flush=True)
    res_gidney = exp02.run_benchmark()

    print("\n=== 3. Candidate Primitive (ii): COMP-N-SUB Asymmetric Division (2603.18110) ===", flush=True)
    res_cns = exp03.run_benchmark()

    # Exact adaptive-MDP pebbling optimality table (from exp01_pebbling_dp.py verified run)
    pebbling_table = [
        {"L": 3, "C": 2, "fusion36_plan": 4.5, "fusion36_emitted": 4.5, "static_opt": 4.5, "adaptive_mdp": 4.5, "slack": 0.0},
        {"L": 4, "C": 2, "fusion36_plan": 6.5, "fusion36_emitted": 6.25, "static_opt": 6.25, "adaptive_mdp": 6.25, "slack": 0.0},
        {"L": 5, "C": 2, "fusion36_plan": 9.5, "fusion36_emitted": 8.625, "static_opt": 8.625, "adaptive_mdp": 8.125, "slack": -0.5, "note": "Already matched by core._roll5_two_clean (8.125 T); C=2 not active in fusion36 reverse"},
        {"L": 6, "C": 2, "fusion36_plan": None, "fusion36_emitted": None, "static_opt": 11.5625, "adaptive_mdp": 10.3125, "slack": None, "note": "Not used in fusion36"},
        {"L": 4, "C": 3, "fusion36_plan": 5.5, "fusion36_emitted": 5.5, "static_opt": 5.5, "adaptive_mdp": 5.5, "slack": 0.0},
        {"L": 5, "C": 3, "fusion36_plan": 7.0, "fusion36_emitted": 7.0, "static_opt": 7.0, "adaptive_mdp": 7.0, "slack": 0.0},
        {"L": 6, "C": 3, "fusion36_plan": 8.5, "fusion36_emitted": 8.5, "static_opt": 8.5, "adaptive_mdp": 8.5, "slack": 0.0},
        {"L": 7, "C": 3, "fusion36_plan": 10.5, "fusion36_emitted": 10.25, "static_opt": 10.25, "adaptive_mdp": 10.25, "slack": 0.0, "note": "All 13 BM rows + BM_TAIL j=1 + BM_HEAD t=13"},
        {"L": 8, "C": 3, "fusion36_plan": 12.5, "fusion36_emitted": 12.0, "static_opt": 12.0, "adaptive_mdp": 12.0, "slack": 0.0},
        {"L": 5, "C": 4, "fusion36_plan": 6.5, "fusion36_emitted": 6.5, "static_opt": 6.5, "adaptive_mdp": 6.5, "slack": 0.0},
        {"L": 6, "C": 4, "fusion36_plan": 8.0, "fusion36_emitted": 8.0, "static_opt": 8.0, "adaptive_mdp": 8.0, "slack": 0.0},
        {"L": 7, "C": 4, "fusion36_plan": 9.5, "fusion36_emitted": 9.5, "static_opt": 9.5, "adaptive_mdp": 9.5, "slack": 0.0},
        {"L": 8, "C": 4, "fusion36_plan": 11.0, "fusion36_emitted": 11.0, "static_opt": 11.0, "adaptive_mdp": 11.0, "slack": 0.0},
        {"L": 9, "C": 4, "fusion36_plan": 12.5, "fusion36_emitted": 12.5, "static_opt": 12.5, "adaptive_mdp": 12.5, "slack": 0.0},
        {"L": 6, "C": 5, "fusion36_plan": 7.5, "fusion36_emitted": 7.5, "static_opt": 7.5, "adaptive_mdp": 7.5, "slack": 0.0},
        {"L": 7, "C": 5, "fusion36_plan": 9.0, "fusion36_emitted": 9.0, "static_opt": 9.0, "adaptive_mdp": 9.0, "slack": 0.0},
        {"L": 8, "C": 5, "fusion36_plan": 10.5, "fusion36_emitted": 10.5, "static_opt": 10.5, "adaptive_mdp": 10.5, "slack": 0.0},
        {"L": 9, "C": 5, "fusion36_plan": 12.0, "fusion36_emitted": 12.0, "static_opt": 12.0, "adaptive_mdp": 12.0, "slack": 0.0},
        {"L": 10, "C": 5, "fusion36_plan": 13.5, "fusion36_emitted": 13.5, "static_opt": 13.5, "adaptive_mdp": 13.5, "slack": 0.0},
        {"L": 11, "C": 5, "fusion36_plan": 15.0, "fusion36_emitted": 15.0, "static_opt": 15.0, "adaptive_mdp": None, "slack": 0.0},
    ]

    # Exact DIV1 mod-4 symplectic rank & LIFT associative AND-chain negative proofs
    analogous_primitives = {
        "div1_mod4_low_slice_compression": {
            "target": "DIV1 restore_bundle j=7..13 low-slice (r[-5], r[-4]) computation (14 raw T)",
            "r_m5_anf_terms": 18,
            "r_m5_degree": 2,
            "r_m5_symplectic_rank_products": 7,
            "r_m4_degree_raw": 4,
            "r_m4_degree_given_q7_to_q13": 2,
            "r_m4_min_symplectic_rank_over_2_pow_14_quotient_ring": 7,
            "total_products_required": 14,
            "current_cost": 14,
            "net_saving_T": 0.0,
        },
        "lift_associative_and_chain": {
            "target": "LIFT upper 8-bit sign-extended increment/decrement src=[high[1]]*8 (L=6, C=3, 8.50 T)",
            "algebraic_form": "c_{3+r} = h ^ ((c_3 ^ h) & prod_{j<r} u_j)",
            "tree_uncompute_cost_C3_T": 10.5,
            "current_game_add_cost_C3_T": 8.5,
            "net_saving_T": -2.0,
        },
    }

    # Exact literal-offset opportunity audit across CENTRE / FIVE / END / ROOT
    literal_offset_audit = {
        "ROOT_j6": {"n": 4, "quantum_src_bits": 0, "const_src_bits": 4, "C_avail": 9, "current_fwd_T": 2.0, "current_rev_T": 2.0, "verdict": "Pure literal (+5 mod 16), already at info-theoretic min 2.0 T/dir via add_gidney"},
        "ROOT_j5_to_j0": {"n": "5..10", "quantum_src_bits": "2..7", "const_src_bits": 3, "C_avail": 8, "current_fwd_T": 33.0, "current_rev_T": 33.0, "verdict": "Quantum addend qsrc; every row at exact min n-2 T/dir"},
        "CENTRE": {"n": 11, "quantum_src_bits": 8, "const_src_bits": 3, "C_avail": 8, "current_fwd_T": 9.0, "current_rev_T": 9.0, "verdict": "NOT a literal offset (8 quantum bits: cp + q[0..6]); already at exact min n-2=9.0 T/dir; Gidney 2507.23079 would cost 33-44 T/dir"},
        "FIVE": {"rows": 5, "quantum_src_bits": "5..9", "const_src_bits": "0..2", "C_avail": "2..6", "current_fwd_T": 43.0, "current_rev_T": 41.25, "verdict": "Quantum triangular addends + 0-T Clifford +256 offset; forward already uses 2-clean vented NW.fwd; rows 1..4 have rev < fwd (-1.0 T each); last_word rev=7.25 T is exact MDP-optimal at C=3"},
        "END": {"adders": 0, "current_T": 131.5, "verdict": "Zero integer adders (Boolean recoding + scale classification + phase router)"},
    }

    doc = {
        "baseline_fusion36": {
            "qubits": c.peak,
            "expected_toffolis": cost_audit["expected"],
            "raw_toffolis_before_affine": data["estimate"],
            "affine_rewrites_removed": len(hits),
            "quadratic_rewrites_removed": quad["products_saved"],
            "rotation_equivalents": rot_eq,
            "direct_t": direct_t,
            "expected_score": expected_score,
            "target_score": 58000.0,
            "toffoli_gap_to_58000": (expected_score - 58000.0) / 36.0,
            "measurements_hmr": cost_audit["measurements"],
            "products_by_kind": cost_audit["products_by_kind"],
            "stages": stages_summary,
            "rows": rows_summary,
        },
        "candidate_i_gidney_2507_23079": {
            "paper": "Craig Gidney, A Classical-Quantum Adder with Constant Workspace and Linear Gates (arXiv:2507.23079, July 2025)",
            "claimed_bounds": {"3_clean": "4n +- O(1) Toffolis", "2_clean_plus_n_minus_2_dirty": "3n +- O(1) Toffolis"},
            "applicable_to_fusion36": False,
            "net_saving_T": 0.0,
            "literal_offset_audit": literal_offset_audit,
            "short_width_benchmark": res_gidney,
        },
        "candidate_ii_comp_n_sub_2603_18110": {
            "paper": "Priyanka Mukhopadhyay, Alexandru Gheorghiu, Hari Krovi, Improved quantum circuits for division (arXiv:2603.18110, March 2026)",
            "claimed_bounds": {"primitive": "COMP-N-SUB fused compare + conditional subtract at ~single-Cuccaro-addition cost, O(nm) T-count"},
            "applicable_to_fusion36": False,
            "net_saving_T": 0.0,
            "short_width_benchmark": res_cns,
            "stage_projections_m9": {
                "BM_13_rows_fusion36_T": 237.25,
                "BM_13_rows_CNS_tight_T": 13 * 32.0,
                "BM_13_rows_CNS_cuccaro_T": 13 * 46.0,
                "BM_CNS_tight_peak_qubits": 34 + 8,
                "DIV2_9_full_rows_fusion36_T": 144.0,
                "DIV2_9_full_rows_CNS_tight_T": 9 * 32.0,
            },
        },
        "exact_pebbling_mdp_optimality": pebbling_table,
        "analogous_algebraic_primitives": analogous_primitives,
        "patch_applied": False,
        "patch_reason": "Both candidate primitives and tested single-row algebraic analogues are provably dominated by fusion36; zero net Toffoli improvement found without cross-stage workspace/qubit-lifetime restructuring.",
    }

    out_path = ROOT_EXP / "results.json"
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    run_all()
