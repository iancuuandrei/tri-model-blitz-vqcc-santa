"""Compile, exhaustively verify, export (JSON + .kmb), and benchmark all VQCC invsqrt circuits.

Usage:
    python -m src.run_benchmarks
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np

from src.baseline_invsqrt import build_baseline_qrom_newton
from src.circuit_ir import CircuitIR, ProblemSpecInvSqrt
from src.kaggle_adapter import (
    export_kmb,
    inspect_kaggle_data_dir,
    verify_with_kickmix,
)
from src.optimized_invsqrt import (
    build_opt_piecewise_linear_clz,
    build_opt_quadratic_karatsuba,
)
from src.qualtran_bloqs import (
    BaselineQromNewtonInvSqrtBloq,
    OptPiecewiseLinearCLZInvSqrtBloq,
    OptQuadraticKaratsubaInvSqrtBloq,
    probe_builtin_qualtran_invsqrt_bloqs,
    qualtran_resource_report,
)
from src.referee import build_stratified_sample, verify_circuit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CIRCUITS_DIR = PROJECT_ROOT / "results" / "circuits"
EXPERIMENTS_PATH = PROJECT_ROOT / "results" / "experiments.json"

GOOGLE_REF_NP10 = {
    "source": "Khattar et al. (Google Quantum AI), arXiv:2610.23832v2",
    "Q_peak": 260,
    "N_Toffoli": 7735,
    "N_T_direct": 1,
    "N_rot_finer": 37,
    "C_toffoli_eq": 7987.59,
    "C_fusion": 2076774.0,
    "max_rel_err": 2.84e-8,
}

LONGONI_TABU_NP10 = {
    "source": "Longoni, arXiv:2612.20052v1 (Tabu champion)",
    "Q_peak": 251,
    "N_Toffoli": 6989,
    "C_fusion": 1819124.0,
    "max_err_over_tol": 0.952,
}


def run_all_benchmarks(exhaustive_np10: bool = True) -> Dict[str, Any]:
    t_start = time.perf_counter()
    CIRCUITS_DIR.mkdir(parents=True, exist_ok=True)

    builders = [
        ("baseline_qrom_newton", build_baseline_qrom_newton, BaselineQromNewtonInvSqrtBloq),
        ("opt_piecewise_linear_clz", build_opt_piecewise_linear_clz, OptPiecewiseLinearCLZInvSqrtBloq),
        ("opt_quadratic_karatsuba", build_opt_quadratic_karatsuba, OptQuadraticKaratsubaInvSqrtBloq),
    ]

    results: Dict[str, Any] = {
        "schema_version": "vqcc-experiments-v1",
        "published_references": {
            "google_official_np10": GOOGLE_REF_NP10,
            "longoni_tabu_np10": LONGONI_TABU_NP10,
        },
        "kaggle_data_status": inspect_kaggle_data_dir(PROJECT_ROOT / "data"),
        "qualtran_builtin_invsqrt_probe": probe_builtin_qualtran_invsqrt_bloqs(10),
        "benchmarks": {},
    }

    # Benchmark matrix:
    # - np=4: 10-bit input (ALL 2^10 - 1 = 1023 nonzero 10-bit states + official [1, 588])
    # - np=6: 14-bit input (EXHAUSTIVE all 11,532 states)
    # - np=10: 22-bit official competition scale (EXHAUSTIVE all 3,133,452 states!)
    # - np=12: 26-bit higher-n_p scaling check (stratified 8,192 sample)
    np_configs = [
        (4, "exhaustive_10bit_all_1023"),
        (6, "exhaustive_all_11532"),
        (10, "exhaustive_all_3133452" if exhaustive_np10 else "stratified_16384"),
        (12, "stratified_8192"),
    ]

    for n_p, mode in np_configs:
        spec = ProblemSpecInvSqrt.for_n_p(n_p)
        np_key = f"np{n_p}"
        results["benchmarks"][np_key] = {
            "problem": spec.to_dict(),
            "verification_mode": mode,
            "circuits": {},
        }
        print(f"\n================ n_p = {n_p} ({spec.input_bits}-bit, mode={mode}) ================")

        for algo_name, builder_fn, bloq_cls in builders:
            circuit: CircuitIR = builder_fn(spec)

            if n_p == 4:
                # Verify EVERY nonzero 10-bit input 1..1023 (covers both [1, 588] and full 2^10 - 1!)
                x_vals = np.arange(1, 1 << spec.input_bits, dtype=np.uint64)
            elif n_p == 6:
                x_vals = None  # Exhaustive [1, 11532]
            elif n_p == 10:
                x_vals = None if exhaustive_np10 else build_stratified_sample(spec, 16384)
            else:
                x_vals = build_stratified_sample(spec, 8192)

            ver = verify_circuit(circuit, x_values=x_vals, batch_size=65536)
            assert ver.clean_uncompute, f"{circuit.name} failed clean_uncompute!"
            assert ver.passed, (
                f"{circuit.name} failed accuracy: max_rel={ver.max_rel_err:.3e}, "
                f"eot={ver.max_err_over_tol:.4f}, worst_x={ver.worst_x}"
            )

            # Export JSON gate-list & official kickmix .kmb for np=4, 6, 10
            json_path = None
            kmb_path = None
            kmb_sha256 = None
            if n_p in (4, 6, 10):
                jp = circuit.save_json(
                    CIRCUITS_DIR / f"{circuit.name}.json",
                    min_margin_turns=ver.min_margin_turns,
                )
                json_path = str(jp.relative_to(PROJECT_ROOT)).replace("\\", "/")
                kp, kmb_sha256 = export_kmb(circuit, CIRCUITS_DIR / f"{circuit.name}.kmb")
                kmb_path = str(kp.relative_to(PROJECT_ROOT)).replace("\\", "/")

            # Cross-verify in Google's C++20 SIMD kickmix simulator (64 randomized HMR shots per x!)
            km_xs = (
                np.arange(1, spec.x_max + 1, dtype=np.uint64)
                if n_p == 4
                else build_stratified_sample(spec, 1024 if n_p <= 10 else 256)
            )
            km_ver = verify_with_kickmix(circuit, x_values=km_xs, shots_per_x=64, batch_inputs=64)
            assert km_ver.get("passed", False), f"kickmix 64-shot verification failed for {circuit.name}: {km_ver}"

            # Qualtran Bloq call-graph resource report
            eps_rot = (
                (np.pi * ver.min_margin_turns / max(1, ver.N_rot_finer))
                if ver.min_margin_turns > 0
                else None
            )
            bloq = bloq_cls(n_p=n_p, beta=spec.beta, eps_per_rot=eps_rot)
            qlt_rep = qualtran_resource_report(bloq)

            entry = {
                "name": circuit.name,
                "algorithm": algo_name,
                "json_circuit_path": json_path,
                "kmb_circuit_path": kmb_path,
                "kmb_sha256": kmb_sha256,
                "Q_peak": ver.Q_peak,
                "N_Toffoli": ver.N_Toffoli,
                "N_CCX": ver.N_CCX,
                "N_AND": ver.N_AND,
                "N_AND_DAG": ver.N_AND_DAG,
                "N_T_direct": ver.N_T_direct,
                "N_rot_finer": ver.N_rot_finer,
                "N_T_synth": ver.N_T_synth,
                "N_T": ver.N_T,
                "C_toffoli_eq": ver.C_toffoli_eq,
                "C_fusion": ver.C_fusion,
                "C_fusion_direct_only": ver.C_fusion_direct_only,
                "max_err": ver.max_rel_err,
                "rms_err": ver.rms_rel_err,
                "max_abs_err_turns": ver.max_abs_err,
                "rms_abs_err_turns": ver.rms_abs_err,
                "max_err_over_tol": ver.max_err_over_tol,
                "min_margin_turns": ver.min_margin_turns,
                "worst_x": ver.worst_x,
                "clean_uncompute": ver.clean_uncompute,
                "passed": ver.passed,
                "num_inputs_tested": ver.num_inputs_tested,
                "exhaustive": ver.exhaustive,
                "verify_elapsed_sec": ver.elapsed_sec,
                "kickmix_64shot_verification": km_ver,
                "qualtran_bloq_report": qlt_rep,
                "metadata": circuit.metadata,
            }
            results["benchmarks"][np_key]["circuits"][algo_name] = entry

            print(
                f"  {algo_name:26s} | Q={ver.Q_peak:3d} | Toff={ver.N_Toffoli:4d} | N_T={ver.N_T:6.1f} "
                f"| C_eq={ver.C_toffoli_eq:6.1f} | C_fus={ver.C_fusion:9.1f} "
                f"| max_rel={ver.max_rel_err:.3e} (eot={ver.max_err_over_tol:.4f}) "
                f"| clean={ver.clean_uncompute} | km64={km_ver['passed']}({km_ver['total_shots']}sh) "
                f"| t={ver.elapsed_sec:.2f}s"
            )

        # Compute speedups vs baseline (and vs Google ref at np=10)
        base_cf = results["benchmarks"][np_key]["circuits"]["baseline_qrom_newton"]["C_fusion"]
        for algo_name, entry in results["benchmarks"][np_key]["circuits"].items():
            entry["speedup_vs_baseline"] = round(base_cf / entry["C_fusion"], 4)
            if n_p == 10:
                entry["speedup_vs_google_ref"] = round(GOOGLE_REF_NP10["C_fusion"] / entry["C_fusion"], 4)
                entry["speedup_vs_longoni_tabu"] = round(LONGONI_TABU_NP10["C_fusion"] / entry["C_fusion"], 4)

    results["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    EXPERIMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXPERIMENTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark results to {EXPERIMENTS_PATH} in {results['total_elapsed_sec']}s")
    return results


if __name__ == "__main__":
    run_all_benchmarks(exhaustive_np10=True)
