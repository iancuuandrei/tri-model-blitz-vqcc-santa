# SPDX-License-Identifier: Apache-2.0
"""Replay a council check in a fresh, CPU-only, capped Windows process."""
import hashlib, json, os, runpy, sys, time, io, contextlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
assert all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
import psutil
ps=psutil.Process()
ps.cpu_affinity(ps.cpu_affinity()[:1])
root=Path(__file__).resolve().parents[1]
job=runpy.run_path(str(root/'chair'/'limit.py'))['limit_this_process']()
programs={"fable":"zero_error_budget.py","astra":"check.py","neon_phase":"verify_cartier_phase.py",
          "neon_geometry":"verify_wildcard_bridges.py","neon_reversible":"verify_reversible_schedules.py",
          "neon_moments":"verify_moments_conjectures.py"}
name=sys.argv[1]
s=root/name/programs[name]
sys.argv=[str(s)]
if name=="fable":
    sys.argv.append(str(root.parent.parent/'dqi_astra76_grandfusion_q889'/'RESULTS.json'))
buf=io.StringIO()
t=time.monotonic()
with contextlib.redirect_stdout(buf):
    runpy.run_path(str(s),run_name='__main__')
record={"VERIFIED":{"check":s.relative_to(root).as_posix(),"source_sha256":hashlib.sha256(s.read_bytes()).hexdigest(),
   "seconds":round(time.monotonic()-t,3),"peak_RSS_bytes":ps.memory_info().peak_wset,
   "scope":"author script ran to completion under the chair's guard. Claims in stdout retain their own scope.",
   "stdout_lines":buf.getvalue().splitlines()}}
assert record["VERIFIED"]["peak_RSS_bytes"]<400000000
(root/"receipts"/(name+".json")).write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print("VERIFIED replay",name,record["VERIFIED"]["seconds"],"s",record["VERIFIED"]["peak_RSS_bytes"],"bytes peak RSS",flush=True)
