"""Pure Python+NumPy native-Windows MBU / measure-first / retain / measure-out / census audit on qv2_m4_baseline.kmb."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
OUT = PROJ / r"sota_strike\dqi_neon_infotheory_adaptive"
TOOLS = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
KMB = OUT / r"baseline\qv2_m4_baseline.kmb"

sys.path.insert(0, str(TOOLS))

import qhdl_kmb as K
import qhdl_measure_first as MF
import qhdl_retain as RT
import qhdl_measure_out as MO
import qhdl_census as CEN

report = {"kmb": str(KMB)}
t0 = time.time()

print("=== 1. qhdl_measure_first (unconditioned & conditioned) ===", flush=True)
mf0 = MF.scan(KMB, width=True, conditioned=False)
mf1 = MF.scan(KMB, width=True, conditioned=True)
for tag, mf in [("uncond", mf0), ("cond", mf1)]:
    s = {k_: v for k_, v in mf.items() if k_ != "rows"}
    print(f"  measure-first ({tag}): {json.dumps(s)}", flush=True)
report["measure_first_uncond"] = {k_: v for k_, v in mf0.items() if k_ != "rows"}
report["measure_first_cond"] = {k_: v for k_, v in mf1.items() if k_ != "rows"}
report["measure_first_top_rows"] = sorted(mf1.get("rows", []), key=lambda r: -r.get("ccx", 0))[:20]

print("=== 2. qhdl_retain + qhdl_measure_out (whole circuit) ===", flush=True)
ts = time.time()
k = K.read(str(KMB))
n_ops = int(len(k.op_types))
rt_res = RT.analyse(k, 0, n_ops)
rt_counts = rt_res.get("counts", {})
rt_sites = rt_res.get("sites", [])
by_kind = Counter((s.get("kind"), s.get("free"), s.get("pure", None)) for s in rt_sites)
print(f"  retain.analyse ({time.time() - ts:.1f}s): counts={json.dumps(dict(rt_counts))}", flush=True)
print(f"  retain sites={len(rt_sites)}, breakdown={dict(by_kind)}", flush=True)
chosen_mo, skipped_mo = MO.select(k, rt_sites)
print(f"  measure-out select: chosen={len(chosen_mo)} (pure={sum(1 for s in chosen_mo if s['_spare'] is None)}, "
      f"spare={sum(1 for s in chosen_mo if s['_spare'] is not None)}), skipped={dict(skipped_mo)}", flush=True)
report["retain"] = {
    "counts": dict(rt_counts),
    "total_sites": len(rt_sites),
    "breakdown": {str(kk): vv for kk, vv in by_kind.items()},
    "measure_out_chosen": len(chosen_mo),
    "measure_out_pure": sum(1 for s in chosen_mo if s["_spare"] is None),
    "measure_out_spare": sum(1 for s in chosen_mo if s["_spare"] is not None),
    "measure_out_skipped": dict(skipped_mo),
    "sample_chosen_mo": [
        {kk: vv for kk, vv in s.items() if not kk.startswith("_") or kk == "_spare"}
        for s in chosen_mo[:30]
    ],
    "sample_copy": [s for s in rt_sites if s.get("kind") == "copy"][:20],
}
del k, rt_res, rt_sites, chosen_mo

print("=== 3. qhdl_census (proof='local', sampled=0) ===", flush=True)
ts = time.time()
cen = CEN.census(str(KMB), proof="local", sampled=0)
cen_sum = {k_: v for k_, v in cen.items() if k_ != "sites"}
sites = cen.get("sites", [])
saving_by_kind = Counter()
count_by_kind = Counter()
for s in sites:
    key = f"{s.get('kind')}|{s.get('zero')}|{s.get('best')}|n={len(s.get('controls', []))}"
    saving_by_kind[key] += s.get("saving", 0)
    count_by_kind[key] += 1
print(f"  census ({time.time() - ts:.1f}s) summary: {json.dumps(cen_sum)}", flush=True)
print(f"  sites={len(sites)}, top saving_by_kind={saving_by_kind.most_common(15)}", flush=True)
print(f"  count_by_kind={count_by_kind.most_common(15)}", flush=True)
report["census_summary"] = cen_sum
report["census_total_sites"] = len(sites)
report["census_saving_by_kind"] = dict(saving_by_kind.most_common(30))
report["census_count_by_kind"] = dict(count_by_kind.most_common(30))
report["census_top_sites"] = sorted(sites, key=lambda s: -s.get("saving", 0))[:30]

out_json = OUT / r"experiments\win_mbu_audit.json"
out_json.write_text(json.dumps(report, indent=2, default=str) + "\n")
print(f"ALL DONE in {time.time() - t0:.1f}s -> {out_json}", flush=True)
