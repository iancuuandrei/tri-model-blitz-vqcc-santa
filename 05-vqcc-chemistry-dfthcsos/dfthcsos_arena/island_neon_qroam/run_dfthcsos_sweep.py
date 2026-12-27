"""
DFTHCSOS Island 1 (Antigravity / Gemini Neon) — Full Benchmark III Sweep,
`.kmb` Circuit Export, and Zero-Trust `kickmix` Verification Runner.

Runs:
  1. Primary FeMoCo-scale benchmark (N=76, eta=113, R=15, B=57, C=19, A=931, n_sel=10):
     - Experiment A: Fixed-interface comparison (J=4, beta=13) across v0/v1/v2/v3.
     - Experiment B: Full (J, beta, tree, lambda) co-optimization sweep minimizing
       official score S = lambda_eff * T_tot * Q_tot under hard cap Q <= 128 and 0 Z_POW.
     - Exports champion `.kmb` circuits for all 4 variants to `circuits/<variant>/` and
       verifies every exported `.kmb` file from disk via exhaustive 64-shot-per-address
       forward + reverse `kickmix` simulation (59,584 trajectories per variant!).
  2. High-rank FeMoCo stress test (N=76, R=35, B=57, C=19, A=2071, n_sel=12):
     - Compiles, exports, and verifies champion v0 vs v1 vs v2 vs v3 `.kmb` circuits.
  3. Saves complete verified telemetry & reduction tables to `results_dfthcsos_qroam.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dfthcsos_verifier import (
    HARD_QUBIT_CAP,
    compute_black_box_heuristics,
    verify_angles_kmb_family,
)
from femoco_model import (
    build_balanced_tree,
    build_path_tree,
    decode_angles,
    evaluate_dfthc_physics,
    extract_givens_angles,
    generate_synthetic_femoco,
    get_all_ideal_vectors,
    get_internal_edge_mask,
    quantize_angles,
    refine_quantized_angles_for_vectors,
    tree_majorana_coefficients,
)
from qroam_compiler import (
    VariantName,
    compile_angles_family,
)


def _fast_sweep_score(
    instance,
    *,
    J: int,
    beta: int,
    variant: VariantName,
    use_balanced_tree: bool = True,
    eps_budget: float = 0.0190,
    cached_phys=None,
) -> dict[str, Any] | None:
    """Compile family and evaluate exact physics + static resource score without 64-shot overhead."""
    n_sel = instance.selection_bits
    if n_sel + J * beta > HARD_QUBIT_CAP:
        return None
    try:
        fam = compile_angles_family(
            instance,
            J=J,
            beta=beta,
            variant=variant,
            max_qubits=HARD_QUBIT_CAP,
            eps_budget=eps_budget,
            use_balanced_tree=use_balanced_tree,
        )
    except (ValueError, RuntimeError):
        return None

    # Reuse cached physics when variant doesn't modify angles across J (v0/v1/v2!)
    if cached_phys is not None and fam.pruned_plan is None:
        phys = cached_phys
    else:
        n_edges = instance.N - 1
        if fam.pruned_plan is not None:
            angle_words = fam.pruned_plan.angle_words
        else:
            angle_words = np.concatenate(fam.expected_batch_words, axis=1)[:, :n_edges]
        dec_u = tree_majorana_coefficients(instance.N, fam.edges, decode_angles(angle_words, beta))
        phys = evaluate_dfthc_physics(instance, dec_u)
    if not phys.passes_physics:
        return None

    T_ang_2x = 2 * sum(m.num_toffoli for m in fam.batch_metas)
    CNOT_2x = 2 * sum(m.num_cx for m in fam.batch_metas)
    Q_ang_max = max(m.num_qubits for m in fam.batch_metas)
    W_ang_max = max(m.num_qubits - (n_sel + J * beta) for m in fam.batch_metas)
    heur = compute_black_box_heuristics(
        instance, J=J, beta=beta, edge_bitwidths=fam.edge_bitwidths
    )
    T_tot = (
        T_ang_2x
        + heur.nu_out * heur.C_out_single
        + heur.nu_in * heur.C_in_single
        + heur.C_givens_uniform
        + heur.C_select_misc
    )
    T_tot_adapt = (
        T_ang_2x
        + heur.nu_out * heur.C_out_single
        + heur.nu_in * heur.C_in_single
        + heur.C_givens_adaptive
        + heur.C_select_misc
    )
    Q_tot = heur.Q_persistent + max(heur.W_out, heur.W_in, W_ang_max)
    S_score = phys.lambda_eff * T_tot * float(Q_tot)
    S_adapt = phys.lambda_eff * T_tot_adapt * float(Q_tot)

    return {
        "variant": variant,
        "J": J,
        "beta": beta,
        "K": fam.K,
        "tree": "balanced" if fam.edges == build_balanced_tree(instance.N) else "path",
        "modes": sorted({m.mode for m in fam.batch_metas}),
        "lams": sorted({m.lam for m in fam.batch_metas}),
        "Q_ang_max": Q_ang_max,
        "W_ang_max": W_ang_max,
        "T_ang_2x": T_ang_2x,
        "CNOT_2x": CNOT_2x,
        "T_ang_x_Q_ang": T_ang_2x * Q_ang_max,
        "T_tot": T_tot,
        "T_tot_adaptive_givens": T_tot_adapt,
        "Q_tot": Q_tot,
        "T_tot_x_Q_tot": T_tot * Q_tot,
        "eps_1": phys.eps_1,
        "eps_2": phys.eps_2,
        "Lambda": phys.Lambda,
        "E_gap": phys.E_gap,
        "lambda_eff": phys.lambda_eff,
        "S_dfthcsos": S_score,
        "S_dfthcsos_adaptive_givens": S_adapt,
        "avg_edge_bitwidth": float(np.mean(fam.edge_bitwidths)),
        "lsb_bits_dropped_total": fam.pruned_plan.lsb_bits_dropped_total if fam.pruned_plan else 0,
        "zero_snapped_count": fam.pruned_plan.zero_snapped_count if fam.pruned_plan else 0,
    }


def _find_min_passing_beta(instance, *, balanced: bool, refine_1b: bool) -> int:
    N = instance.N
    edges = build_balanced_tree(N) if balanced else build_path_tree(N)
    vecs = get_all_ideal_vectors(instance)
    angles = extract_givens_angles(N, edges, vecs)
    half_mask = get_internal_edge_mask(N, edges) if balanced else [False] * (N - 1)
    for beta in range(8, 16):
        q = quantize_angles(angles, beta, clamp_half_turn=half_mask if balanced else False)
        if refine_1b:
            q[:N] = refine_quantized_angles_for_vectors(
                N, edges, vecs[:N], q[:N], beta,
                clamp_half_turn_mask=half_mask if balanced else None, n_passes=2,
            )
        dec = tree_majorana_coefficients(N, edges, decode_angles(q, beta))
        phys = evaluate_dfthc_physics(instance, dec)
        if phys.passes_physics and phys.eps_1 <= 0.0195 and phys.eps_2 <= 0.0195:
            return beta
    return 14


def _summary_row(res, label: str, baseline_res=None) -> dict[str, Any]:
    row = {
        "label": label,
        "variant": res.variant,
        "valid": res.valid,
        "J": res.J,
        "beta": res.beta,
        "K": res.K,
        "Q_ang_max": res.Q_ang_max,
        "W_ang_max": res.W_ang_max,
        "Z_POW_total": res.Z_POW_total,
        "T_ang_fwd_sim": res.T_ang_fwd_sim,
        "T_ang_rev_sim": res.T_ang_rev_sim,
        "T_ang_total_sim": res.T_ang_total_sim,
        "CNOT_ang_total_2x": res.CNOT_ang_total_2x,
        "ops_ang_total_2x": res.ops_ang_total_2x,
        "T_ang_x_Q_ang": res.T_ang_x_Q_ang,
        "T_tot": res.T_tot,
        "T_tot_adaptive_givens": res.T_tot_adaptive_givens,
        "Q_tot": res.Q_tot,
        "T_tot_x_Q_tot": res.T_tot * res.Q_tot,
        "eps_1": res.physics["eps_1"],
        "eps_2": res.physics["eps_2"],
        "Lambda": res.physics["Lambda"],
        "E_gap": res.physics["E_gap"],
        "lambda_eff": res.physics["lambda_eff"],
        "S_dfthcsos": res.S_dfthcsos,
        "S_dfthcsos_adaptive_givens": res.S_dfthcsos_adaptive_givens,
        "kmb_total_bytes": res.kmb_total_bytes,
        "shots_per_address": res.shots_per_address,
        "total_trajectories": res.total_trajectories,
        "seed_sha256": res.seed_sha256,
        "violations": res.violations,
    }
    if baseline_res is not None:
        row["vs_baseline"] = {
            "T_ang_reduction_pct": 100.0 * (1.0 - res.T_ang_total_sim / baseline_res.T_ang_total_sim),
            "T_ang_speedup_x": baseline_res.T_ang_total_sim / max(res.T_ang_total_sim, 1.0),
            "CNOT_reduction_pct": 100.0 * (1.0 - res.CNOT_ang_total_2x / max(baseline_res.CNOT_ang_total_2x, 1)),
            "T_tot_reduction_pct": 100.0 * (1.0 - res.T_tot / baseline_res.T_tot),
            "TQ_tot_reduction_pct": 100.0 * (1.0 - (res.T_tot * res.Q_tot) / (baseline_res.T_tot * baseline_res.Q_tot)),
            "S_reduction_pct": 100.0 * (1.0 - res.S_dfthcsos / baseline_res.S_dfthcsos),
            "S_speedup_x": baseline_res.S_dfthcsos / res.S_dfthcsos,
            "S_adaptive_reduction_pct": 100.0 * (1.0 - res.S_dfthcsos_adaptive_givens / baseline_res.S_dfthcsos),
            "S_adaptive_speedup_x": baseline_res.S_dfthcsos / res.S_dfthcsos_adaptive_givens,
        }
    return row


def main() -> None:
    t0 = time.perf_counter()
    circuits_dir = ROOT / "circuits"
    circuits_dir.mkdir(parents=True, exist_ok=True)

    print("=== DFTHCSOS Island 1 (Gemini Neon) — Benchmark III QROAM Sweep ===")
    # -----------------------------------------------------------------------
    # 1. Primary FeMoCo-scale Benchmark: N=76, eta=113, R=15, B=57, C=19 (A=931, a=10)
    # -----------------------------------------------------------------------
    inst = generate_synthetic_femoco(N=76, eta=113, R=15, B=57, C=19, seed=20261225)
    beta_path_min = _find_min_passing_beta(inst, balanced=False, refine_1b=False)
    beta_bal_min = _find_min_passing_beta(inst, balanced=True, refine_1b=True)
    print(
        f"Instance: {inst.name} | N={inst.N}, eta={inst.eta}, R={inst.R}, B={inst.B}, C={inst.C} | "
        f"A={inst.num_addresses}, n_sel={inst.selection_bits}"
    )
    print(f"Minimum passing precision: path_tree beta={beta_path_min}, balanced+refined beta={beta_bal_min}")

    # Experiment A: Fixed-Interface Comparison at J=4, beta=beta_path_min (apples-to-apples!)
    J_fixed = 4
    beta_fixed = beta_path_min
    print(f"\n--- Experiment A: Fixed Interface (J={J_fixed}, beta={beta_fixed}) Verified 64-shot .kmb ---")
    exp_a_verified: dict[str, Any] = {}
    exp_a_res_objs: dict[str, Any] = {}
    for var in ("v0_unary_qrom", "v1_selectswap_128cap", "v2_gray_bitplane_cse", "v3_sign_magnitude_pruned"):
        out_sub = circuits_dir / f"fixed_J{J_fixed}_b{beta_fixed}" / var
        fam = compile_angles_family(
            inst, J=J_fixed, beta=beta_fixed, variant=var, out_dir=out_sub,
            use_balanced_tree=(var == "v3_sign_magnitude_pruned"),
        )
        vres = verify_angles_kmb_family(
            inst, fam.edges, fam.kmb_paths, variant=var,
            shots_per_address=64, edge_bitwidths=fam.edge_bitwidths,
        )
        assert vres.valid, f"Exp A {var} failed: {vres.violations}"
        exp_a_res_objs[var] = vres
        row = _summary_row(vres, f"fixed_{var}", exp_a_res_objs.get("v0_unary_qrom"))
        row["modes"] = sorted({m.mode for m in fam.batch_metas})
        row["lams"] = sorted({m.lam for m in fam.batch_metas})
        row["avg_W_rank"] = float(np.mean([m.W_rank for m in fam.batch_metas]))
        exp_a_verified[var] = row
        print(
            f"  {var:26s} | Q_ang={vres.Q_ang_max:3d} | T_ang={vres.T_ang_total_sim:8.0f} | "
            f"CNOT={vres.CNOT_ang_total_2x:8d} | T_tot={vres.T_tot:8.0f} | Q_tot={vres.Q_tot:3d} | "
            f"S={vres.S_dfthcsos/1e6:7.3f}M | eps1={vres.physics['eps_1']:.4f} eps2={vres.physics['eps_2']:.4f}"
        )

    # Experiment B: Full Joint (J, beta, lambda) Sweep under Q <= 128
    print("\n--- Experiment B: Joint (J, beta, lambda) Sweep under Q <= 128 ---")
    sweep_records: list[dict[str, Any]] = []
    best_by_variant: dict[str, dict[str, Any]] = {}

    # Precompute path-tree physics ONCE at beta_path_min (identical across all J for v0/v1/v2!)
    path_edges = build_path_tree(inst.N)
    ideal_vecs = get_all_ideal_vectors(inst)
    path_q = quantize_angles(extract_givens_angles(inst.N, path_edges, ideal_vecs), beta_path_min)
    cached_path_phys = evaluate_dfthc_physics(
        inst, tree_majorana_coefficients(inst.N, path_edges, decode_angles(path_q, beta_path_min))
    )

    for var in ("v0_unary_qrom", "v1_selectswap_128cap", "v2_gray_bitplane_cse"):
        for J in range(2, 10):
            rec = _fast_sweep_score(
                inst, J=J, beta=beta_path_min, variant=var, cached_phys=cached_path_phys
            )
            if rec is None:
                continue
            sweep_records.append(rec)
            if var not in best_by_variant or rec["S_dfthcsos"] < best_by_variant[var]["S_dfthcsos"]:
                best_by_variant[var] = rec

    # For v3_sign_magnitude_pruned: sweep J in 2..10 at minimum passing balanced beta!
    for J in range(2, 11):
        rec = _fast_sweep_score(
            inst, J=J, beta=beta_bal_min, variant="v3_sign_magnitude_pruned",
            use_balanced_tree=True, eps_budget=0.0190,
        )
        if rec is None:
            continue
        sweep_records.append(rec)
        if (
            "v3_sign_magnitude_pruned" not in best_by_variant
            or rec["S_dfthcsos"] < best_by_variant["v3_sign_magnitude_pruned"]["S_dfthcsos"]
        ):
            best_by_variant["v3_sign_magnitude_pruned"] = rec

    # Export & exhaustively verify (64 shots/addr fwd+rev!) the champion of EVERY variant!
    print("\n--- Champion Export & Zero-Trust 64-Shot Disk .kmb Verification (FeMoCo N=76, A=931) ---")
    champions_verified: dict[str, Any] = {}
    champ_objs: dict[str, Any] = {}

    # Always also keep v0_ref_J4 as canonical fixed-batch baseline AND v0_best_J as optimal-J baseline
    champ_objs["v0_ref_J4"] = exp_a_res_objs["v0_unary_qrom"]

    for var in ("v0_unary_qrom", "v1_selectswap_128cap", "v2_gray_bitplane_cse", "v3_sign_magnitude_pruned"):
        best_cfg = best_by_variant[var]
        out_sub = circuits_dir / f"champion_{var}"
        fam = compile_angles_family(
            inst,
            J=best_cfg["J"],
            beta=best_cfg["beta"],
            variant=var,
            out_dir=out_sub,
            use_balanced_tree=(var == "v3_sign_magnitude_pruned"),
            eps_budget=0.0190,
        )
        vres = verify_angles_kmb_family(
            inst,
            fam.edges,
            fam.kmb_paths,
            variant=var,
            shots_per_address=64,
            edge_bitwidths=fam.edge_bitwidths,
        )
        assert vres.valid, f"Champion {var} failed verification: {vres.violations}"
        champ_objs[var] = vres
        row = _summary_row(vres, f"champion_{var}", champ_objs["v0_ref_J4"])
        row["vs_v0_optimal_J"] = {
            "T_ang_reduction_pct": 100.0 * (1.0 - vres.T_ang_total_sim / champ_objs["v0_unary_qrom"].T_ang_total_sim),
            "CNOT_reduction_pct": 100.0 * (1.0 - vres.CNOT_ang_total_2x / champ_objs["v0_unary_qrom"].CNOT_ang_total_2x),
            "TQ_tot_reduction_pct": 100.0 * (1.0 - (vres.T_tot * vres.Q_tot) / (champ_objs["v0_unary_qrom"].T_tot * champ_objs["v0_unary_qrom"].Q_tot)),
            "S_reduction_pct": 100.0 * (1.0 - vres.S_dfthcsos / champ_objs["v0_unary_qrom"].S_dfthcsos),
            "S_speedup_x": champ_objs["v0_unary_qrom"].S_dfthcsos / vres.S_dfthcsos,
            "S_adaptive_reduction_pct": 100.0 * (1.0 - vres.S_dfthcsos_adaptive_givens / champ_objs["v0_unary_qrom"].S_dfthcsos),
            "S_adaptive_speedup_x": champ_objs["v0_unary_qrom"].S_dfthcsos / vres.S_dfthcsos_adaptive_givens,
        }
        row["modes"] = sorted({m.mode for m in fam.batch_metas})
        row["lams"] = sorted({m.lam for m in fam.batch_metas})
        row["avg_W_rank"] = float(np.mean([m.W_rank for m in fam.batch_metas]))
        row["avg_edge_bitwidth"] = float(np.mean(fam.edge_bitwidths))
        row["tree"] = "balanced" if fam.edges == build_balanced_tree(inst.N) else "path"
        row["kmb_dir"] = str(out_sub)
        row["per_batch_summary"] = [
            {
                "k": m.k,
                "mode": m.mode,
                "lam": m.lam,
                "h": m.uncompute_h,
                "W_rank": m.W_rank,
                "Q": m.num_qubits,
                "Tof": m.num_toffoli,
                "CX": m.num_cx,
                "Z_POW": m.num_z_pow,
            }
            for m in fam.batch_metas
        ]
        champions_verified[var] = row
        print(
            f"  CHAMP {var:26s} (J={vres.J}, b={vres.beta}, K={vres.K:2d}) | "
            f"Q_ang={vres.Q_ang_max:3d} | T_ang={vres.T_ang_total_sim:7.0f} | "
            f"CNOT={vres.CNOT_ang_total_2x:7d} | T_tot={vres.T_tot:7.0f} | Q_tot={vres.Q_tot:3d} | "
            f"S={vres.S_dfthcsos/1e6:7.3f}M (adapt={vres.S_dfthcsos_adaptive_givens/1e6:7.3f}M) | "
            f"vs v0_J4: -{row['vs_baseline']['S_reduction_pct']:.1f}% | "
            f"vs v0_optJ: -{row['vs_v0_optimal_J']['S_reduction_pct']:.1f}%"
        )

    # -----------------------------------------------------------------------
    # 2. High-Rank Stress Test: N=76, R=35, B=57, C=19 (A=2071, n_sel=12)
    # -----------------------------------------------------------------------
    print("\n--- Stress Test: High-Rank FeMoCo (N=76, R=35, B=57, C=19, A=2071, n_sel=12) ---")
    inst_hr = generate_synthetic_femoco(N=76, eta=113, R=35, B=57, C=19, seed=20269999)
    beta_hr_path = _find_min_passing_beta(inst_hr, balanced=False, refine_1b=False)
    beta_hr_bal = _find_min_passing_beta(inst_hr, balanced=True, refine_1b=True)
    print(f"High-rank A={inst_hr.num_addresses}, n_sel={inst_hr.selection_bits} | beta_path={beta_hr_path}, beta_bal={beta_hr_bal}")

    hr_verified: dict[str, Any] = {}
    hr_objs: dict[str, Any] = {}
    hr_configs: list[tuple[str, VariantName, int, int, bool]] = [
        ("v0_ref_J4", "v0_unary_qrom", 4, beta_hr_path, False),
        ("v1_J4", "v1_selectswap_128cap", 4, beta_hr_path, False),
        ("v2_J4", "v2_gray_bitplane_cse", 4, beta_hr_path, False),
        ("v3_opt", "v3_sign_magnitude_pruned", 5, beta_hr_bal, True),
    ]
    # Pick best J in {3,4,5,6,7} for v3_opt on high-rank too
    best_hr_v3 = None
    for J_try in (3, 4, 5, 6, 7, 8):
        rec = _fast_sweep_score(
            inst_hr, J=J_try, beta=beta_hr_bal, variant="v3_sign_magnitude_pruned",
            use_balanced_tree=True, eps_budget=0.0190,
        )
        if rec is not None and (best_hr_v3 is None or rec["S_dfthcsos"] < best_hr_v3["S_dfthcsos"]):
            best_hr_v3 = rec
    if best_hr_v3 is not None:
        hr_configs[-1] = ("v3_opt", "v3_sign_magnitude_pruned", best_hr_v3["J"], best_hr_v3["beta"], True)

    for label, var, J_cfg, b_cfg, bal in hr_configs:
        out_sub = circuits_dir / f"highrank_A2071_{label}"
        fam = compile_angles_family(
            inst_hr, J=J_cfg, beta=b_cfg, variant=var, out_dir=out_sub,
            use_balanced_tree=bal, eps_budget=0.0190,
        )
        vres = verify_angles_kmb_family(
            inst_hr, fam.edges, fam.kmb_paths, variant=var,
            shots_per_address=64, edge_bitwidths=fam.edge_bitwidths,
        )
        assert vres.valid, f"High-rank {label} failed: {vres.violations}"
        hr_objs[label] = vres
        row = _summary_row(vres, label, hr_objs.get("v0_ref_J4"))
        row["modes"] = sorted({m.mode for m in fam.batch_metas})
        row["lams"] = sorted({m.lam for m in fam.batch_metas})
        hr_verified[label] = row
        print(
            f"  HR {label:12s} (J={vres.J}, b={vres.beta}, K={vres.K:2d}) | "
            f"Q_ang={vres.Q_ang_max:3d} | T_ang={vres.T_ang_total_sim:8.0f} | "
            f"CNOT={vres.CNOT_ang_total_2x:8d} | T_tot={vres.T_tot:8.0f} | Q_tot={vres.Q_tot:3d} | "
            f"S={vres.S_dfthcsos/1e6:7.3f}M"
        )

    elapsed = time.perf_counter() - t0
    report = {
        "benchmark": "VQCC Benchmark III (dfthcsos — FeMoCo DF-THC-SOS Angle Loaders)",
        "island": "DFTHCSOS Island 1 (Antigravity / Gemini Neon — Clifford+T QROAM Compiler)",
        "elapsed_seconds": round(elapsed, 2),
        "primary_femoco_instance": {
            "name": inst.name,
            "N": inst.N,
            "eta": inst.eta,
            "R": inst.R,
            "B": inst.B,
            "C": inst.C,
            "A": inst.num_addresses,
            "n_sel": inst.selection_bits,
            "E_upper": inst.E_upper,
            "hard_qubit_cap": HARD_QUBIT_CAP,
            "beta_path_min": beta_path_min,
            "beta_balanced_refined_min": beta_bal_min,
        },
        "experiment_a_fixed_interface": exp_a_verified,
        "experiment_b_champions_verified": champions_verified,
        "experiment_b_sweep_table": sweep_records,
        "high_rank_stress_test_A2071": hr_verified,
    }

    out_json = ROOT / "results_dfthcsos_qroam.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote verified results to {out_json} in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
