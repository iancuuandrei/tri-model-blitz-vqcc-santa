"""Multi-salt kickmix-engine audit + exact failing-shot root-cause anatomy for qv2_m4_baseline.kmb."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "3"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
KMB = OUT / "baseline/qv2_m4_baseline.kmb"

sys.path[:0] = [
    str(OUT / "kme_py"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]
os.environ["KICKMIX_ENGINE_VERIFIERS"] = str(PROJ / "data/official/verifiers")

import numpy as np
import kickmix_engine as kme
from kickmix_engine import dqi as kme_dqi

vpath = str(PROJ / "data/official/verifiers/dqi/verify_submission_dqi.py")
task = kme_dqi.DQITask(str(KMB), verifier_path=vpath)
task.prepare()
print(f"Loaded {KMB.name} into Rust engine (Q={task.prog.num_qubits}, bits={task.prog.orig_num_bits}, ops={task.prog.num_ops})", flush=True)

# 1. Run default salt and extract exact failing batch/shot indices from task.per_batch!
print("=== 1. Default salt + 5 additional salts (614,400 shots total) ===", flush=True)
t0 = time.time()
res_def = task.verify(salt="", threads=3)
def_per_batch = list(task.per_batch)
print(f"  default ({time.time()-t0:.1f}s): score={res_def['score']:,.2f}, T_mean={res_def['toffoli_count']:.3f}, "
      f"val_err={res_def['value_errors']}, phase_err={res_def['phase_errors']}, R={res_def['repetition_factor']:.6f}", flush=True)

# Extract failing shots on default salt + their exact Hamming weight k and syndrome/error structure!
failing_shots = []
def_tasks = task.tasks(salt="")
v = task.v
spec = task.spec
tables = v.FieldTables(v.km.GF2Field(spec.degree))
wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
for b_info in def_per_batch:
    if b_info["val"] > 0 or b_info["phase"] > 0:
        bi = b_info["index"]
        rng = np.random.default_rng(def_tasks[bi][1])
        syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
        for kind, slist in [("value", b_info["val_shots"]), ("phase", b_info["phase_shots"])]:
            for si in slist:
                e_vec = mbuc[si]
                nz = np.flatnonzero(e_vec)
                failing_shots.append({
                    "kind": kind,
                    "batch": bi,
                    "shot": int(si),
                    "weight": int(len(nz)),
                    "num_nonzero_syns": int(np.count_nonzero(syn[si])),
                    "first_5_err_pos": nz[:5].tolist(),
                })
print(f"  Default-salt failing shots ({len(failing_shots)}): {failing_shots}", flush=True)

# Now run 5 additional salts to measure true expected failure rate (614,400 shots total!)
salts = ["", "dqi_draw_1", "dqi_draw_2", "dqi_draw_3", "dqi_draw_4", "dqi_draw_5"]
draws = [{"salt": "<default>", "result": res_def}]
all_fail_weights = [f["weight"] for f in failing_shots]
for s in salts[1:]:
    ts = time.time()
    r = task.verify(salt=s, threads=3)
    s_pb = list(task.per_batch)
    s_tasks = task.tasks(salt=s)
    s_weights = []
    for b_info in s_pb:
        if b_info["val"] > 0 or b_info["phase"] > 0:
            bi = b_info["index"]
            rng = np.random.default_rng(s_tasks[bi][1])
            syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
            for si in b_info["val_shots"] + b_info["phase_shots"]:
                w = int(np.count_nonzero(mbuc[si]))
                s_weights.append(w)
                all_fail_weights.append(w)
    print(f"  salt={s:12s} ({time.time()-ts:5.1f}s): score={r['score']:,.2f}, T_mean={r['toffoli_count']:.3f}, "
          f"val_err={r['value_errors']}, phase_err={r['phase_errors']}, R={r['repetition_factor']:.6f}, fail_weights={s_weights}", flush=True)
    draws.append({"salt": s, "result": r, "fail_weights": s_weights})

tot_val = sum(d["result"]["value_errors"] for d in draws)
tot_ph = sum(d["result"]["phase_errors"] for d in draws)
mean_score = float(np.mean([d["result"]["score"] for d in draws]))
mean_t = float(np.mean([d["result"]["toffoli_count"] for d in draws]))
summary = {
    "kmb": str(KMB),
    "sha256": res_def["circuit_sha256"],
    "num_draws": len(draws),
    "total_shots": len(draws) * 102400,
    "total_val_errors": tot_val,
    "total_phase_errors": tot_ph,
    "mean_errors_per_draw": (tot_val + tot_ph) / len(draws),
    "mean_toffoli_count": mean_t,
    "mean_score_6draws": mean_score,
    "clean_0err_score": 1.1912604648115832 * (889 ** 2) * mean_t,
    "all_fail_weights": all_fail_weights,
    "failing_shots_default": failing_shots,
    "draws": [{
        "salt": d["salt"],
        "score": d["result"]["score"],
        "toffoli_count": d["result"]["toffoli_count"],
        "value_errors": d["result"]["value_errors"],
        "phase_errors": d["result"]["phase_errors"],
        "repetition_factor": d["result"]["repetition_factor"],
        "fail_weights": d.get("fail_weights", [f["weight"] for f in failing_shots]),
    } for d in draws],
}
print("=== 6-DRAW SUMMARY ===", flush=True)
print(json.dumps({k: v for k, v in summary.items() if k != "draws"}, indent=2), flush=True)
(OUT / "experiments/qv2_baseline_6draws.json").write_text(json.dumps(summary, indent=2) + "\n")
