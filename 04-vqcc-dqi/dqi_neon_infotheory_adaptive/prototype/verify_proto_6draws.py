#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""6-draw kickmix-engine verification + exact fixed-seed paired delta vs qv2_m4_baseline.kmb."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "3"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
BASE_KMB = OUT / "baseline/qv2_m4_baseline.kmb"

ap = argparse.ArgumentParser()
ap.add_argument("--kmb", type=Path, default=OUT / "prototype/qv2_neon_mbu_q889.kmb")
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()
PROTO_KMB = args.kmb
OUT_JSON = args.out or PROTO_KMB.with_name(PROTO_KMB.stem + "_6draws.json")

sys.path[:0] = [
    str(OUT / "kme_py"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]
os.environ["KICKMIX_ENGINE_VERIFIERS"] = str(PROJ / "data/official/verifiers")

from kickmix_engine import dqi as kme_dqi

vpath = str(PROJ / "data/official/verifiers/dqi/verify_submission_dqi.py")
base_draws = json.loads((OUT / "experiments/qv2_baseline_6draws.json").read_text())

print(f"Loading {PROTO_KMB} into kickmix-engine v0.6.0 (threads=3)...", flush=True)
task = kme_dqi.DQITask(str(PROTO_KMB), verifier_path=vpath)
task.prepare()
print(f"  Loaded: Q={task.prog.num_qubits}, bits={task.prog.orig_num_bits}, ops={task.prog.num_ops:,}, "
      f"compile_s={task.t_prepare:.1f}s", flush=True)

salts = ["", "dqi_draw_1", "dqi_draw_2", "dqi_draw_3", "dqi_draw_4", "dqi_draw_5"]
draws = []
for idx, s in enumerate(salts):
    ts = time.time()
    # Self-check 2 batches against official Python sampler on default salt!
    r = task.verify(salt=s, threads=3, self_check=(2 if idx == 0 else 0))
    label = "<default>" if s == "" else s
    print(f"  [{idx+1}/6] salt={label:12s} ({time.time()-ts:5.1f}s): Q={r['num_qubits']}, "
          f"T_stat={r['max_toffoli_count']}, T_mean={r['toffoli_count']:.3f}, "
          f"val_err={r['value_errors']}, phase_err={r['phase_errors']}, "
          f"R={r['repetition_factor']:.6f}, score={r['score']:,.2f}", flush=True)
    draws.append({
        "salt": label,
        "status": r["status"],
        "score": r["score"],
        "num_qubits": r["num_qubits"],
        "max_toffoli_count": r["max_toffoli_count"],
        "toffoli_count": r["toffoli_count"],
        "value_errors": r["value_errors"],
        "phase_errors": r["phase_errors"],
        "repetition_factor": r["repetition_factor"],
        "shot_operation_counts": r["shot_operation_counts"],
    })

# Paired fixed-seed diagnostic on baseline's exact default seed (102,400 identical shots!)
print("=== Paired Fixed-Seed Diagnostic (exact baseline default-salt seed, 102,400 shots) ===", flush=True)
base_seed = task.v._initial_seed(base_draws["sha256"], "")
ts = time.time()
r_paired = task.verify(seed=base_seed, threads=3)
base_def = base_draws["draws"][0]
delta_t_paired = r_paired["toffoli_count"] - base_def["toffoli_count"]
print(f"  Paired ({time.time()-ts:.1f}s): proto T_mean={r_paired['toffoli_count']:.3f} vs base={base_def['toffoli_count']:.3f} "
      f"(Delta_T = {delta_t_paired:+.3f}), proto_err=({r_paired['value_errors']},{r_paired['phase_errors']}) "
      f"vs base_err=({base_def['value_errors']},{base_def['phase_errors']})", flush=True)

tot_val = sum(d["value_errors"] for d in draws)
tot_ph = sum(d["phase_errors"] for d in draws)
mean_t = float(np.mean([d["toffoli_count"] for d in draws]))
mean_score = float(np.mean([d["score"] for d in draws]))
nq = draws[0]["num_qubits"]
clean_score = 1.1912604648115832 * (nq ** 2) * mean_t

summary = {
    "kmb": str(PROTO_KMB),
    "sha256": task.circuit_hash,
    "num_qubits": nq,
    "num_bits": task.prog.orig_num_bits,
    "num_ops": task.prog.num_ops,
    "max_toffoli_count": draws[0]["max_toffoli_count"],
    "reaction_depth": int(task.prog.reaction_depth),
    "num_draws": len(draws),
    "total_shots": len(draws) * 102400,
    "total_val_errors": tot_val,
    "total_phase_errors": tot_ph,
    "mean_errors_per_draw": (tot_val + tot_ph) / len(draws),
    "mean_toffoli_count_6draws": mean_t,
    "mean_score_6draws": mean_score,
    "clean_0err_score": clean_score,
    "baseline_6draws_comparison": {
        "base_sha256": base_draws["sha256"],
        "base_Q": 889,
        "base_max_toffoli": 333684,
        "base_mean_toffoli_6draws": base_draws["mean_toffoli_count"],
        "base_mean_score_6draws": base_draws["mean_score_6draws"],
        "base_clean_0err_score": base_draws["clean_0err_score"],
        "delta_static_T": draws[0]["max_toffoli_count"] - 333684,
        "delta_mean_T_6draws": mean_t - base_draws["mean_toffoli_count"],
        "delta_clean_0err_score": clean_score - base_draws["clean_0err_score"],
        "delta_mean_score_6draws": mean_score - base_draws["mean_score_6draws"],
        "paired_same_seed_delta_T": delta_t_paired,
        "paired_proto_val_err": r_paired["value_errors"],
        "paired_base_val_err": base_def["value_errors"],
    },
    "draws": draws,
}
OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
print(f"=== 6-DRAW SUMMARY SAVED TO {OUT_JSON} ===", flush=True)
print(json.dumps({k: v for k, v in summary.items() if k != "draws"}, indent=2), flush=True)
