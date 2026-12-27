"""Baseline kickmix-engine multi-salt verification + manwithacat-tools MBU/census/retain-hops audit."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "3"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
TOOLS = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts")
KMB = Path("/tmp/dqi_neon_m4/build/dqi.kmb")
if not KMB.exists():
    KMB = OUT / "baseline/qv2_m4_baseline.kmb"

sys.path[:0] = [
    str(OUT / "kme_py"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
    str(TOOLS),
]
os.environ["KICKMIX_ENGINE_VERIFIERS"] = str(PROJ / "data/official/verifiers")

from kickmix_engine import dqi as kme_dqi
import qhdl_measure_first as MF
import qhdl_census as CEN

report = {"kmb": str(KMB)}
t0 = time.time()

print("=== 1. kickmix-engine verify dqi (default + 7 extra salts, threads=2) ===", flush=True)
t_load = time.time()
task = kme_dqi.DQITask(str(KMB), verifier_path=str(PROJ / "data/official/verifiers/dqi/verify_submission_dqi.py"))
print(f"  Loaded KMB into Rust engine in {time.time() - t_load:.2f}s (info={task.load_info})", flush=True)

ver_results = []
salts = ["", "neon_salt_1", "neon_salt_2", "neon_salt_3"]
for salt in salts:
    ts = time.time()
    r = task.verify(salt=salt, threads=2)
    dt = round(time.time() - ts, 2)
    print(f"  salt={salt or '<default>':12s} ({dt:5.2f}s): {json.dumps(r)}", flush=True)
    ver_results.append({"salt": salt or "<default>", "seconds": dt, "result": r})
report["verify_4draws"] = ver_results
del task

print("=== 2. qhdl_measure_first (unconditioned + conditioned) ===", flush=True)
mf0 = MF.scan(KMB, width=True, conditioned=False)
mf1 = MF.scan(KMB, width=True, conditioned=True)
for tag, mf in [("uncond", mf0), ("cond", mf1)]:
    s = {k_: v for k_, v in mf.items() if k_ != "rows"}
    print(f"  measure-first ({tag}): {json.dumps(s)}", flush=True)
report["measure_first_uncond"] = {k_: v for k_, v in mf0.items() if k_ != "rows"}
report["measure_first_cond"] = {k_: v for k_, v in mf1.items() if k_ != "rows"}

print("=== 3. qhdl_census (proof='local', sampled=0) ===", flush=True)
cen = CEN.census(str(KMB), proof="local", sampled=0)
cen_sum = {k_: v for k_, v in cen.items() if k_ != "sites"}
sites = cen.get("sites", [])
saving_by_kind = Counter()
for s in sites:
    key = f"{s.get('kind')}|{s.get('zero')}|{s.get('best')}|n={len(s.get('controls', []))}"
    saving_by_kind[key] += s.get("saving", 0)
print(f"  census summary: {json.dumps(cen_sum)}", flush=True)
print(f"  sites={len(sites)}, top saving_by_kind={saving_by_kind.most_common(15)}", flush=True)
report["census_summary"] = cen_sum
report["census_total_sites"] = len(sites)
report["census_saving_by_kind"] = dict(saving_by_kind.most_common(30))
report["census_top_sites"] = sorted(sites, key=lambda s: -s.get("saving", 0))[:25]

out_json = OUT / "experiments/baseline_audit_mbu.json"
out_json.write_text(json.dumps(report, indent=2, default=str) + "\n")
print(f"Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
