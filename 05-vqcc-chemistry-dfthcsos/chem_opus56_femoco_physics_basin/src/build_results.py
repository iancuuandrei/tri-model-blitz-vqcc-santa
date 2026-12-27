# SPDX-License-Identifier: Apache-2.0
"""Collect every stored measurement into RESULTS.json (no new computation except table hashes)."""
import guard

import csv
import hashlib
import json
import time

W, ROOT = guard.WORK, guard.ROOT


def num(x):
    try:
        v = float(x)
        return int(v) if v == int(v) and "." not in str(x) and "e" not in str(x).lower() else round(v, 6)
    except ValueError:
        return x


rows = lambda name: [{k: num(v) for k, v in r.items()} for r in csv.DictReader(open(W / name))]
lines = lambda name: [json.loads(x) for x in open(W / name)] if (W / name).exists() else []
load = lambda p: json.loads(p.read_text()) if p.exists() else None
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
mha = lambda v: round(1e3 * v, 3)

named = [r for r in rows("named_shapes.csv") if r["J"] == 5 and r["brot"] in (6, 7)]
best = [r for r in rows("pareto_best.csv") if r["gate"] != "none"]
wide = rows("pareto_wide.csv")
cmp_ = load(W / "compare.json")
relax = load(W / "relax.json")
offs = load(W / "offsets.json")
trees = load(W / "trees.json")
tables = {}
for tag, run in (("r15_cpu", "r15-cpu"), ("r11_cpu", "r11-soft"), ("r11_cpu_three_passes", "r11-pass3"), ("dry_run", "dry-final")):
    rep = load(ROOT / "runs" / run / "report.json")
    if rep:
        tables[tag] = {**rep, "folder": f"runs/{run}", "sha256": sha(ROOT / "runs" / run / "submission.npz")}

out = dict(
    title="FeMoCo76o113e tensor factorization for VQCC Task 3 (dfthcsos): measurements and models",
    written=time.strftime("%Y-%m-%d %H:%M"),
    scope="CPU only, at most 2.5 GiB per process, no GPU run, nothing uploaded. Energies in Hartree unless a name says mHa.",
    official_sha256=guard.OFFICIAL_SHA,
    verdict=load(W / "verdict.json"),
    cost_landscape=dict(
        method="unmodified SpinFreeData_V1 called at every grid point: brot 5-8, J 4-10, R 1-24, B 31-255, C 15-80",
        points=9979200, regression_values_matched="23 of 23",
        named_shapes_J5=named,
        model=dict(floor="error^2 = EckartYoung(RC)^2 + (exp(20.620) R^-1.940 B^-1.941 C^-1.121 mHa)^2; within 3.1% of 14 measured fits, 6.3% on the 15th",
                   rounding="measured 7-bit rounding part ~ (R B)^-0.85 from three short locking runs; long = multi-pass factor from (11,127,37)",
                   loader="efficiency x counting bound per five-angle batch; 1.2 = public planted table, 1.5 = best unplanted loaders seen",
                   lambda_eff=46.87),
        best_shapes_model=best, best_shapes_wide_model=wide, smallest_model_error_below_a_score=load(W / "below200.json"), best_model_score_by_J=load(W / "by_j.json"), counting_floors=rows("rate_floor.csv")),
    guarded_against_cold43=dict(
        split_mHa={k: dict(stored=mha(v["e2_stored"]), continuous=mha(v["e2_continuous"]), rounding_part=mha(v["quantization_part"])) for k, v in relax.items()},
        better_cold43_continuous_mHa=13.130,
        distance_of_the_relaxed_optimum_from_the_grid_in_steps={k: {f"{r['rank'][0]}-{r['rank'][1]}": round(r["rms_steps"], 4) for r in v} for k, v in offs.items()},
        statistics={k: dict(split_depth=v["split_depth_weighted"], participation=v["participation"]["s2_weighted"], log2_mean_stiffness=v["log2_mean_stiffness"],
                            top_1pct_sensitivity=v["sensitivity"]["share_top_1pct"], trace_H=v["sensitivity"]["trace_H"], group_norm=v["copies"]["group_norm"],
                            angles_below_2pct_amplitude=v["angles"]["below_2pct_amplitude"], weights=v["weights"]) for k, v in cmp_.items()},
        weight_signs=load(W / "weight_signs.json"), sign_gauge=load(W / "regauge.json")),
    givens_tree=dict(
        ratios_to_starter={k: {t: dict(naive=round(x["naive_amplitude_vs_starter"], 4), ideal=round(x["ideal_amplitude_vs_starter"], 4)) for t, x in v.items()} for k, v in trees.items()},
        transfer_of_one_tree=rows("tree_transfer.csv"),
        default_tree=[list(map(int, e)) for e in __import__("numpy").load(W / "tree-final.npy")],
        joint_two_and_one_body_trees=load(W / "tree_joint.json"),
        one_body_on_candidates_exact_target=lines("tree_candidates.jsonl"), one_body_on_other_targets=lines("onebody_trees.jsonl")),
    locking_runs=[{k: (mha(v) if k in ("continuous", "e2", "quantization_part", "start") else v) for k, v in r.items()} for r in lines("progressive.jsonl") + lines("relock.jsonl")],
    locking_runs_unit="continuous, e2, quantization_part and start in mHa",
    continuous_forecast_by_shape=rows("shape_forecast.csv"),
    one_body=dict(softened_offsets=lines("onebody_soft.jsonl"), order_tests=lines("onebody_order.jsonl"), offsets_tests=lines("onebody_absorb.jsonl"), pull_tests=lines("onebody_pull.jsonl"), relock_tests=lines("onebody_lns.jsonl"),
                  first_order_forecast=load(W / "onebody_forecast.json")),
    cold_fit_26_63_26=lines("coldfit.jsonl"),
    metric_check=load(W / "metric_check.json"),
    tables=tables,
    script=dict(path="train_femoco_sub190m.py", sha256=sha(ROOT / "train_femoco_sub190m.py"), tests=load(W / "tests.json")),
)
(ROOT / "RESULTS.json").write_text(json.dumps(out, indent=1))
print("written", ROOT / "RESULTS.json", (ROOT / "RESULTS.json").stat().st_size, "bytes")
