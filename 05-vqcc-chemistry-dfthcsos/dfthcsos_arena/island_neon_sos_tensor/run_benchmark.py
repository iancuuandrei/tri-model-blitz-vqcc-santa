"""End-to-End Benchmark III (`dfthcsos`) Optimization, `.kmb` Compilation & Verification Runner.

Runs a complete, reproducible, apples-to-apples ablation & optimization study on our
FeMoCo-calibrated N=76, eta=113, E_upper=-22140.27335 Ha electronic-structure Hamiltonian
(and accepts `--kaggle-npz <path>` for drop-in official Kaggle FeMoCo integrals!):

  Stage 0 — Block-Invariant Symmetry Shifts (BLISS) Ablation:
    Raw Unshifted  ->  N-shift (beta1)  ->  N + N^2 shift (alpha*I)  ->  Full BLISS S0
    Proves exact L1-norm compression from symmetry shifts before freezing (S0, beta1_0).

  Stage 1 — Baseline (Fixed BLISS Shift, Unlocalized DF-THC, Chain Tree, Uniform beta=12, Unary QROM):
    Fair, 100% feasible baseline (eps_1, eps_2 <= 0.020 Ha, Lambda > 49.0 Ha, E_gap > 3.914898 Ha).

  Stage 2 — + Global O(K) Quartimax Localization + Rank Compression (R, B, C)
            + Scout 2's Exact O(C) Intra-Group Factor Rotation + Analytical SOS W-Optimization:
    Measures exact lambda_eff reduction with (S0, beta1_0) strictly FIXED!

  Stage 3 — + Givens-Tree & Angle-Entropy Co-Optimization:
    Compares naive chain vs affinity-chain (100% 75/75 MSB elimination!) vs affinity-balanced
    BFS/DFS trees + Gauge-Sign optimization (u -> +-u) + Adaptive Non-Uniform Per-Edge Bit
    Allocation + Post-Quantization Weight Refit + Physics-Invariant Address Permutation!

  Stage 4 — + Verified `kickmix` `.kmb` Super-QROAM Compilation (`Q <= 128`, ZERO `Z_POW`):
    Sweeps J in [3, 4, 5, 6, 7, 8], compiles EVERY batch `Angles_k` to actual `.kmb` binaries,
    runs EXHAUSTIVE 64-shot FORWARD & REVERSE `kickmix.Simulator` verification on EVERY address,
    DECODES ALL VECTORS DIRECTLY FROM THE SIMULATED `.kmb` CIRCUITS, re-evaluates exact physics
    (eps_1, eps_2, Lambda, E_gap, lambda_eff), and writes `results_dfthcsos_sos.json`!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from hamiltonian_femoco import (
    ElectronicStructureHamiltonian,
    generate_femoco_76_hamiltonian,
    load_kaggle_femoco_tensors,
)
from sos_optimizer import (
    apply_oc_factor_rotations,
    compute_exact_df_lambda_for_shift,
    evaluate_dfthcsos_physics,
    fit_dfthc_factorization,
    optimize_bliss_shift,
    optimize_sos_and_factor_rotation,
)
from givens_coopt import (
    allocate_adaptive_edge_bits,
    build_affinity_balanced_tree,
    build_affinity_chain_tree,
    build_chain_tree,
    build_xor_differential_batches,
    collect_all_vectors,
    compute_angle_entropy_stats,
    decode_and_evaluate_with_bits,
    decode_givens_batch,
    optimize_address_ordering,
    unpack_words_from_xor_batches,
)
from kmb_compiler import (
    compile_optimal_angle_oracle,
    compile_unary_baseline,
    decode_diff_batches_from_circuits,
    evaluate_full_dfthcsos_score,
    verify_angle_circuit,
)


ARENA_DIR = Path(__file__).resolve().parent


def run_stage0_bliss_ablation(ham: ElectronicStructureHamiltonian) -> dict:
    """Stage 0: Quantifies N, N^2, and full symmetric S0 BLISS reductions on Lambda & lambda_eff."""
    print("\n" + "=" * 78)
    print("STAGE 0: BLOCK-INVARIANT SYMMETRY SHIFT (BLISS) ABLATION (N, N^2, Full S0)")
    print("=" * 78, flush=True)

    results = {}
    # 0a. Raw unshifted
    r_raw = compute_exact_df_lambda_for_shift(ham, np.zeros((ham.N, ham.N)), 0.0)
    results["unshifted"] = r_raw

    # 0b. N-shift only (beta1)
    _, b_n, r_n = optimize_bliss_shift(ham, mode="N_only")
    r_n["beta1"] = b_n
    results["N_shift_only"] = r_n

    # 0c. N + N^2 shift (S0 = alpha * I, beta1)
    S_n2, b_n2, r_n2 = optimize_bliss_shift(ham, mode="N_and_N2")
    r_n2["alpha_N2"] = float(S_n2[0, 0])
    r_n2["beta1"] = b_n2
    results["N_and_N2_shift"] = r_n2

    # 0d. Full closed-form trace-projecting BLISS (fixed benchmark shift S0, beta1_0)
    r_bliss = compute_exact_df_lambda_for_shift(ham, ham.S0, ham.beta1_0)
    r_bliss["beta1_0"] = ham.beta1_0
    results["full_bliss_S0"] = r_bliss

    for label in ("unshifted", "N_shift_only", "N_and_N2_shift", "full_bliss_S0"):
        r = results[label]
        print(
            f"  {label:16s}: Lambda={r['Lambda']:7.2f} Ha (L1={r['lambda_1']:6.2f}, L2={r['lambda_2']:6.2f}) | "
            f"E_gap={r['E_gap']:7.3f} Ha | lambda_eff={r['lambda_eff']:6.2f} Ha | neg_psd={r['neg_psd_residual']:.6f}",
            flush=True,
        )

    results["bliss_lambda_reduction_factor"] = r_raw["Lambda"] / r_bliss["Lambda"]
    results["bliss_lambda_eff_reduction_factor"] = r_raw["lambda_eff"] / r_bliss["lambda_eff"]
    print(
        f"  --> BLISS Reduction: Lambda {results['bliss_lambda_reduction_factor']:.2f}x, "
        f"lambda_eff {results['bliss_lambda_eff_reduction_factor']:.2f}x!",
        flush=True,
    )
    return results


def run_full_benchmark(
    ham: ElectronicStructureHamiltonian,
    verify_shots: int = 64,
    save_kmb: bool = True,
) -> dict:
    t_start = time.time()
    h2_nsq = ham.h2_shifted_frobenius_norm_sq()
    print(
        f"System: {ham.name} | N={ham.N} orbitals, eta={ham.eta} electrons, "
        f"M_chol={ham.M_chol}, E_upper={ham.E_upper:.5f} Ha",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STAGE 0: BLISS Symmetry-Shift Study (before freezing S0, beta1_0)
    # -----------------------------------------------------------------------
    stage0 = run_stage0_bliss_ablation(ham)

    # -----------------------------------------------------------------------
    # STAGE 1: Baseline (Fixed BLISS shift, Unlocalized DF-THC, Chain Tree, Uniform beta=12, Unary QROM)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STAGE 1: COMPETITION-STRICT BASELINE (Fixed BLISS, Unlocalized DF-THC, Chain b=12, Unary QROM)")
    print("=" * 78, flush=True)
    t1 = time.time()
    # Unlocalized DF-THC baseline (24, 104, 5) — minimum feasible rank without localization!
    fac_base_raw = fit_dfthc_factorization(ham, R=24, B=104, C=5, als_iters=2, grouping="affinity_no_loc")
    chain_base = build_chain_tree(ham.N)
    J_base = 4
    beta_base = 12
    # Quantize baseline on naive chain, NO gauge signs, NO post-quant refit
    fac_base_dec, words_base, _, m_base_dict = decode_and_evaluate_with_bits(
        ham,
        fac_base_raw,
        chain_base,
        beta=beta_base,
        J=J_base,
        edge_bits=None,
        use_gauge_signs=False,
        refit_post_quant=False,
        h2_norm_sq=h2_nsq,
    )
    # If unrefitted chain beta=12 drifts slightly over 0.020 on eps_2, bump beta_base -> 13 for strict feasibility!
    if not m_base_dict["feasible"]:
        beta_base = 13
        fac_base_dec, words_base, _, m_base_dict = decode_and_evaluate_with_bits(
            ham,
            fac_base_raw,
            chain_base,
            beta=beta_base,
            J=J_base,
            edge_bits=None,
            use_gauge_signs=False,
            refit_post_quant=False,
            h2_norm_sq=h2_nsq,
        )
    assert m_base_dict["feasible"], f"Baseline must be feasible: {m_base_dict}"
    ent_base = compute_angle_entropy_stats(words_base, J=J_base, beta=beta_base)
    diff_base = build_xor_differential_batches(words_base, J=J_base, beta=beta_base)
    A_base = len(diff_base[0])
    sel_base = (A_base - 1).bit_length()
    base_circs_stats = [
        compile_unary_baseline(diff_base[k], sel_base, J_base, beta_base, k)
        for k in range(len(diff_base))
    ]
    base_stats = [st for _, st in base_circs_stats]
    m_base_obj = evaluate_dfthcsos_physics(ham, fac_base_dec, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)
    score_base = evaluate_full_dfthcsos_score(
        ham, fac_base_dec, m_base_obj, base_stats, J=J_base, beta=beta_base
    )
    print(
        f"  Baseline ({fac_base_raw.R},{fac_base_raw.B},{fac_base_raw.C}) A={A_base} J={J_base} beta={beta_base} "
        f"({time.time()-t1:.1f}s):",
        flush=True,
    )
    print(
        f"    Physics : eps_1={m_base_obj.eps_1:.5f} eps_2={m_base_obj.eps_2:.5f} | "
        f"Lambda={m_base_obj.Lambda:.2f} E_gap={m_base_obj.E_gap:.3f} lambda_eff={m_base_obj.lambda_eff:.2f}",
        flush=True,
    )
    print(
        f"    Angles  : entropy={ent_base['mean_edge_entropy_bits']:.2f}b msb0={ent_base['msb_zero_edges']}/75 "
        f"W_eff={ent_base['mean_active_cols_per_batch']:.1f}/{ent_base['nominal_cols_per_batch']}",
        flush=True,
    )
    print(
        f"    Circuit : T_ang={score_base['T_ang']:,} C_fixed={score_base['C_fixed']:,} "
        f"T_tot={score_base['T_tot']:,} Q_tot={score_base['Q_tot']} max_q={score_base['max_oracle_qubits']} "
        f"S={score_base['S_total']:.4e}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STAGE 2: Global O(K) Quartimax + Rank Compression + Scout 2's O(C) + SOS W-Opt
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STAGE 2: GLOBAL O(K) QUARTIMAX + RANK COMPRESSION + SCOUT 2 O(C) + SOS W-OPT")
    print("=" * 78, flush=True)
    t2 = time.time()
    fac_qmax = fit_dfthc_factorization(ham, R=24, B=96, C=5, als_iters=2, grouping="affinity")
    m_qmax = evaluate_dfthcsos_physics(ham, fac_qmax, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)

    # Also measure standalone Scout 2 O(C) improvement on unlocalized vs localized!
    fac_base_oc, base_oc_saved = apply_oc_factor_rotations(fac_base_raw, max_sweeps=15, n_restarts=1)
    m_base_oc = evaluate_dfthcsos_physics(ham, fac_base_oc, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)
    print(
        f"  [Ablation] Scout 2 O(C) on unlocalized (24,104,5): Lambda {m_base_obj.Lambda:.2f} -> "
        f"{m_base_oc.Lambda:.2f} (saved {base_oc_saved:.2f} Ha, exact eps_2 invariant!)",
        flush=True,
    )
    print(
        f"  [Ablation] Global O(K) Quartimax + Rank Compression (24,96,5): eps_2={m_qmax.eps_2:.5f} | "
        f"Lambda={m_qmax.Lambda:.2f} E_gap={m_qmax.E_gap:.3f} lambda_eff={m_qmax.lambda_eff:.2f}",
        flush=True,
    )

    fac_sos, sos_info = optimize_sos_and_factor_rotation(ham, fac_qmax, n_alternations=3, oc_sweeps=15)
    m_sos = evaluate_dfthcsos_physics(ham, fac_sos, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)
    assert m_sos.feasible, f"Stage 2 SOS failed guards: {m_sos.guard_failures}"
    print(
        f"  [Stage 2 Winner] + Alternating SOS W-Opt + Scout 2 O(C) ({time.time()-t2:.1f}s): "
        f"eps_2={m_sos.eps_2:.5f} | Lambda={m_sos.Lambda:.2f} E_gap={m_sos.E_gap:.3f} "
        f"lambda_eff={m_sos.lambda_eff:.2f} ({m_base_obj.lambda_eff / m_sos.lambda_eff:.2f}x reduction!)",
        flush=True,
    )

    # Evaluate Stage 2 with baseline chain + unary compilation to isolate pure physics speedup
    fac_s2_dec, words_s2, _, _ = decode_and_evaluate_with_bits(
        ham, fac_sos, chain_base, beta=beta_base, J=J_base,
        use_gauge_signs=False, refit_post_quant=False, h2_norm_sq=h2_nsq,
    )
    m_s2_dec = evaluate_dfthcsos_physics(ham, fac_s2_dec, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)
    diff_s2 = build_xor_differential_batches(words_s2, J=J_base, beta=beta_base)
    A_s2 = len(diff_s2[0])
    sel_s2 = (A_s2 - 1).bit_length()
    stats_s2 = [compile_unary_baseline(diff_s2[k], sel_s2, J_base, beta_base, k)[1] for k in range(len(diff_s2))]
    score_stage2 = evaluate_full_dfthcsos_score(ham, fac_s2_dec, m_s2_dec, stats_s2, J=J_base, beta=beta_base)
    print(
        f"    Stage 2 Score (baseline Unary QROM): S={score_stage2['S_total']:.4e} "
        f"({score_base['S_total'] / score_stage2['S_total']:.2f}x vs Stage 1)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STAGE 3: Givens-Tree Co-Optimization + Gauge-Sign MSB Elimination + Adaptive Bits + Refit
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STAGE 3: GIVENS-TREE + GAUGE-SIGN + ADAPTIVE BIT ALLOCATION + POST-QUANT REFIT")
    print("=" * 78, flush=True)
    t3 = time.time()
    all_vecs, _ = collect_all_vectors(ham, fac_sos)

    tree_candidates = [
        ("affinity_chain", build_affinity_chain_tree(all_vecs)),
        ("affinity_bal_bfs", build_affinity_balanced_tree(all_vecs, order_mode="bfs")),
        ("affinity_bal_dfs", build_affinity_balanced_tree(all_vecs, order_mode="dfs")),
    ]

    stage3_comparison = {}
    best_stage4_bundle = None

    for tname, tree in tree_candidates:
        eb, beta_ad, fac_ad, words_ad, m_ad = allocate_adaptive_edge_bits(
            ham,
            fac_sos,
            tree,
            J=4,
            beta_max=12,
            b_min=5,
            eps1_target=0.0185,
            eps2_target=0.0185,
            use_gauge_signs=True,
            refit_post_quant=True,
        )
        # Also test capped beta_max = 11 for tighter W = J*beta!
        eb11, beta11, fac11, words11, m11 = allocate_adaptive_edge_bits(
            ham,
            fac_sos,
            tree,
            J=4,
            beta_max=11,
            b_min=5,
            eps1_target=0.0190,
            eps2_target=0.0190,
            use_gauge_signs=True,
            refit_post_quant=True,
        )
        candidates_for_tree = [(eb, beta_ad, fac_ad, words_ad, m_ad)]
        if m11["feasible"] and m11["eps_1"] <= 0.0195 and m11["eps_2"] <= 0.0195:
            candidates_for_tree.append((eb11, beta11, fac11, words11, m11))

        for eb_c, beta_c, fac_c, words_c, m_c in candidates_for_tree:
            if not m_c["feasible"]:
                continue
            fac_ord, words_ord = optimize_address_ordering(fac_c, words_c, J=4, beta=beta_c)
            ent_c = compute_angle_entropy_stats(words_ord, J=4, beta=beta_c)
            m_obj_c = evaluate_dfthcsos_physics(ham, fac_ord, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)

            tag = f"{tname}_b{beta_c}"
            print(
                f"  Tree {tag:22s}: beta={beta_c} mean_b={eb_c.mean():.2f} (range {eb_c.min()}..{eb_c.max()}) | "
                f"eps1={m_obj_c.eps_1:.5f} eps2={m_obj_c.eps_2:.5f} leff={m_obj_c.lambda_eff:.2f} | "
                f"ent={ent_c['mean_edge_entropy_bits']:.2f}b msb0={ent_c['msb_zero_edges']}/75 "
                f"W_eff={ent_c['mean_active_cols_per_batch']:.1f}/{ent_c['nominal_cols_per_batch']}",
                flush=True,
            )

            # Sweep J in [3, 4, 5, 6, 7, 8, 9] with our optimal Super-QROAM / In-Place / Sparse compiler!
            j_results = {}
            for J_try in [3, 4, 5, 6, 7, 8, 9]:
                A_c = fac_ord.num_addresses
                sel_c = (A_c - 1).bit_length()
                if sel_c + J_try * beta_c + sel_c > 128:
                    continue
                diff_b = build_xor_differential_batches(words_ord, J=J_try, beta=beta_c)
                compiled = [
                    compile_optimal_angle_oracle(diff_b[k], sel_c, J_try, beta_c, k)
                    for k in range(len(diff_b))
                ]
                circs_j = [c for c, _ in compiled]
                stats_j = [st for _, st in compiled]
                sc_j = evaluate_full_dfthcsos_score(
                    ham, fac_ord, m_obj_c, stats_j, J=J_try, beta=beta_c, edge_bits=eb_c
                )
                j_results[str(J_try)] = sc_j
                strats = sorted(set(s.strategy for s in stats_j))
                print(
                    f"      J={J_try} (K={len(diff_b):2d}): T_ang={sc_j['T_ang']:,} C_fix={sc_j['C_fixed']:,} "
                    f"T_tot={sc_j['T_tot']:,} Q_tot={sc_j['Q_tot']} max_q={sc_j['max_oracle_qubits']} "
                    f"S={sc_j['S_total']:.4e} | {strats}",
                    flush=True,
                )
                if best_stage4_bundle is None or sc_j["S_total"] < best_stage4_bundle["score"]["S_total"]:
                    best_stage4_bundle = {
                        "tag": tag,
                        "tree": tree,
                        "edge_bits": eb_c,
                        "beta": beta_c,
                        "J": J_try,
                        "fac": fac_ord,
                        "words": words_ord,
                        "diff_batches": diff_b,
                        "circuits": circs_j,
                        "oracle_stats": stats_j,
                        "entropy": ent_c,
                        "physics": m_obj_c,
                        "score": sc_j,
                    }

            stage3_comparison[tag] = {
                "beta": beta_c,
                "mean_edge_bits": float(eb_c.mean()),
                "min_edge_bits": int(eb_c.min()),
                "max_edge_bits": int(eb_c.max()),
                "physics": m_obj_c.to_dict(),
                "entropy": ent_c,
                "J_sweep": j_results,
            }

    assert best_stage4_bundle is not None
    print(f"  Stage 3+4 search finished in {time.time()-t3:.1f}s", flush=True)

    # Also compute Stage 3 isolated score (winning tree + adaptive bits + gauge signs, BEFORE Super-QROAM, i.e., Unary QROM!)
    win = best_stage4_bundle
    A_w = len(win["diff_batches"][0])
    sel_w = (A_w - 1).bit_length()
    s3_unary_stats = [
        compile_unary_baseline(win["diff_batches"][k], sel_w, win["J"], win["beta"], k)[1]
        for k in range(len(win["diff_batches"]))
    ]
    score_stage3 = evaluate_full_dfthcsos_score(
        ham, win["fac"], win["physics"], s3_unary_stats, J=win["J"], beta=win["beta"], edge_bits=win["edge_bits"]
    )

    # -----------------------------------------------------------------------
    # STAGE 4: EXHAUSTIVE 64-SHOT FORWARD+REVERSE `.kmb` VERIFICATION & END-TO-END DECODING!
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(
        f"STAGE 4: EXHAUSTIVE {verify_shots}-SHOT FORWARD+REVERSE `.kmb` VERIFICATION "
        f"(Winner: {win['tag']}, J={win['J']}, K={len(win['circuits'])})"
    )
    print("=" * 78, flush=True)
    t4 = time.time()
    kmb_dir = ARENA_DIR / "kmb_circuits"
    verification_reports = []
    for k, (circ, st, expected_tbl) in enumerate(
        zip(win["circuits"], win["oracle_stats"], win["diff_batches"])
    ):
        kmb_file = (kmb_dir / f"Angles_{k}.kmb") if save_kmb else None
        vrep = verify_angle_circuit(
            circ,
            expected_tbl,
            J=win["J"],
            beta=win["beta"],
            shots_per_address=verify_shots,
            seed=20261225 + k * 997,
            kmb_path=kmb_file,
        )
        st.kmb_bytes = vrep["kmb_bytes"]
        st.kmb_sha256 = vrep["kmb_sha256"]
        verification_reports.append(vrep)
        print(
            f"  Angles_{k:02d}.kmb [{st.strategy:22s}]: {st.num_toffolis:4d} Tof, {st.num_qubits:3d}q (<=128), "
            f"Z_POW={st.num_z_pow}, W_eff={st.effective_width:2d}/{st.nominal_width:2d}, "
            f"{vrep['total_forward_and_reverse_shots']:,} shots PASSED! sha256={st.kmb_sha256[:12]}",
            flush=True,
        )

    # END-TO-END CIRCUIT-TO-PHYSICS REPLAY: decode ALL vectors directly from simulated `.kmb` circuits!
    sim_diff_batches = decode_diff_batches_from_circuits(
        win["circuits"], A=A_w, J=win["J"], beta=win["beta"], seed=20261225
    )
    sim_words = unpack_words_from_xor_batches(sim_diff_batches, M=ham.N - 1, J=win["J"], beta=win["beta"])
    assert np.array_equal(sim_words, win["words"]), "Simulated .kmb words != expected words!"
    sim_vecs = decode_givens_batch(win["tree"], sim_words, beta=win["beta"])
    fac_sim = win["fac"].copy()
    fac_sim.v_onebody = sim_vecs[: ham.N]
    fac_sim.u = sim_vecs[ham.N :].reshape(fac_sim.R, fac_sim.B, ham.N)
    m_sim = evaluate_dfthcsos_physics(ham, fac_sim, h2_shifted_norm_sq=h2_nsq, enforce_floors=True)
    assert m_sim.feasible, f"End-to-end simulated .kmb physics failed: {m_sim.guard_failures}"
    score_final = evaluate_full_dfthcsos_score(
        ham, fac_sim, m_sim, win["oracle_stats"], J=win["J"], beta=win["beta"], edge_bits=win["edge_bits"]
    )
    print(f"  Verified ALL {len(win['circuits'])} `.kmb` circuits + end-to-end replay in {time.time()-t4:.1f}s!", flush=True)
    print(
        f"  END-TO-END SIMULATED PHYSICS: eps_1={m_sim.eps_1:.5f} (<=0.020), eps_2={m_sim.eps_2:.5f} (<=0.020), "
        f"Lambda={m_sim.Lambda:.2f} (>49.0), E_gap={m_sim.E_gap:.3f} (>3.914898), lambda_eff={m_sim.lambda_eff:.2f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # SUMMARY FACTOR REDUCTIONS
    # -----------------------------------------------------------------------
    red_leff_vs_base = score_base["lambda_eff"] / score_final["lambda_eff"]
    red_leff_vs_raw = stage0["unshifted"]["lambda_eff"] / score_final["lambda_eff"]
    red_Tang = score_base["T_ang"] / score_final["T_ang"]
    red_Ttot = score_base["T_tot"] / score_final["T_tot"]
    red_Qtot = score_base["Q_tot"] / score_final["Q_tot"]
    red_S_fixed_shift = score_base["S_total"] / score_final["S_total"]
    red_S_including_bliss = (
        stage0["unshifted"]["lambda_eff"] * score_base["T_tot"] * score_base["Q_tot"]
    ) / score_final["S_total"]

    summary = {
        "lambda_eff_reduction_vs_fixed_bliss_baseline": red_leff_vs_base,
        "lambda_eff_reduction_vs_raw_unshifted": red_leff_vs_raw,
        "T_ang_reduction_vs_baseline": red_Tang,
        "T_tot_reduction_vs_baseline": red_Ttot,
        "Q_tot_reduction_vs_baseline": red_Qtot,
        "combined_S_reduction_fixed_shift": red_S_fixed_shift,
        "combined_S_reduction_including_bliss": red_S_including_bliss,
        "total_shots_verified": sum(v["total_forward_and_reverse_shots"] for v in verification_reports),
        "all_oracles_le_128_qubits": all(st.num_qubits <= 128 for st in win["oracle_stats"]),
        "zero_z_pow_all_oracles": all(st.num_z_pow == 0 for st in win["oracle_stats"]),
        "end_to_end_physics_feasible": m_sim.feasible,
        "wall_time_seconds": time.time() - t_start,
    }

    print("\n" + "=" * 78)
    print("FINAL VERIFIED DF-THC-SOS REDUCTION SUMMARY (FeMoCo N=76, eta=113)")
    print("=" * 78)
    print(f"  Stage 1 Baseline (Fixed BLISS, Unary QROM) : leff={score_base['lambda_eff']:.2f} | T_ang={score_base['T_ang']:,} | T_tot={score_base['T_tot']:,} | Q_tot={score_base['Q_tot']} | S={score_base['S_total']:.4e}")
    print(f"  Stage 2 (+Quartimax +O(C) +W-Opt)          : leff={score_stage2['lambda_eff']:.2f} | T_ang={score_stage2['T_ang']:,} | T_tot={score_stage2['T_tot']:,} | Q_tot={score_stage2['Q_tot']} | S={score_stage2['S_total']:.4e}")
    print(f"  Stage 3 (+Givens +Gauge +Adaptive Bits)    : leff={score_stage3['lambda_eff']:.2f} | T_ang={score_stage3['T_ang']:,} | T_tot={score_stage3['T_tot']:,} | Q_tot={score_stage3['Q_tot']} | S={score_stage3['S_total']:.4e}")
    print(f"  Stage 4 (+Super-QROAM .kmb Verified!)      : leff={score_final['lambda_eff']:.2f} | T_ang={score_final['T_ang']:,} | T_tot={score_final['T_tot']:,} | Q_tot={score_final['Q_tot']} | S={score_final['S_total']:.4e}")
    print("-" * 78)
    print(f"  lambda_eff reduction (fixed BLISS)         : {red_leff_vs_base:.3f}x  (with BLISS vs raw: {red_leff_vs_raw:.2f}x)")
    print(f"  Angles_k Toffoli reduction (T_ang)         : {red_Tang:.3f}x")
    print(f"  Total Toffoli reduction (T_tot)            : {red_Ttot:.3f}x")
    print(f"  Qubit ratio (Q_base / Q_final)             : {red_Qtot:.3f}x")
    print(f"  COMBINED SCORE S REDUCTION (fixed shift)   : {red_S_fixed_shift:.3f}x  (with BLISS: {red_S_including_bliss:.2f}x)")
    print("=" * 78, flush=True)

    return {
        "system": {
            "name": ham.name,
            "N": ham.N,
            "eta": ham.eta,
            "M_chol": ham.M_chol,
            "E_core": ham.E_core,
            "E_upper": ham.E_upper,
            "beta1_0": ham.beta1_0,
        },
        "stage0_bliss_ablation": stage0,
        "stage1_baseline": {
            "ranks": {"R": fac_base_raw.R, "B": fac_base_raw.B, "C": fac_base_raw.C},
            "tree": chain_base.name,
            "J": J_base,
            "beta": beta_base,
            "physics": m_base_obj.to_dict(),
            "entropy": ent_base,
            "score": score_base,
        },
        "stage2_sos_and_oc_rotation": {
            "ranks": {"R": fac_sos.R, "B": fac_sos.B, "C": fac_sos.C},
            "scout2_oc_on_unlocalized_lambda_saved": base_oc_saved,
            "scout2_oc_on_unlocalized_lambda_after": m_base_oc.Lambda,
            "quartimax_lambda_before_w_opt": m_qmax.Lambda,
            "quartimax_lambda_eff_before_w_opt": m_qmax.lambda_eff,
            "physics_unquantized": m_sos.to_dict(),
            "sos_history": sos_info,
            "score_with_baseline_qrom": score_stage2,
        },
        "stage3_givens_coopt": {
            "winning_config": win["tag"],
            "tree_comparison": stage3_comparison,
            "score_with_unary_qrom": score_stage3,
        },
        "stage4_verified_kmb_winner": {
            "config_tag": win["tag"],
            "ranks": {"R": fac_sim.R, "B": fac_sim.B, "C": fac_sim.C},
            "tree_name": win["tree"].name,
            "J": win["J"],
            "beta": win["beta"],
            "edge_bits": [int(b) for b in win["edge_bits"]],
            "entropy": win["entropy"],
            "physics_end_to_end_simulated": m_sim.to_dict(),
            "score": score_final,
            "oracles": [st.to_dict() for st in win["oracle_stats"]],
            "verification": verification_reports,
        },
        "summary_reductions": summary,
    }


def main():
    parser = argparse.ArgumentParser(description="DF-THC-SOS VQCC Benchmark III Optimizer & Verifier")
    parser.add_argument("--kaggle-npz", type=str, default=None, help="Optional official Kaggle FeMoCo .npz path")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shots", type=int, default=64, help="Verification shots per address (official = 64)")
    parser.add_argument("--out", type=str, default=str(ARENA_DIR / "results_dfthcsos_sos.json"))
    args = parser.parse_args()

    if args.kaggle_npz:
        ham = load_kaggle_femoco_tensors(args.kaggle_npz)
    else:
        ham = generate_femoco_76_hamiltonian(seed=args.seed)

    results = run_full_benchmark(ham, verify_shots=args.shots, save_kmb=True)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified results JSON to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
