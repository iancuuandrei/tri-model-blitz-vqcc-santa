# SPDX-License-Identifier: Apache-2.0
"""Run only an allow-listed word or phase test in the dedicated CPU environment."""
import os,runpy,sys,json,time,hashlib
from pathlib import Path
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):assert os.environ[k]=="1"
import psutil
proc=psutil.Process()
proc.cpu_affinity(proc.cpu_affinity()[:1])
assert len(proc.cpu_affinity())==1
ROOT=Path(__file__).resolve().parents[1]
ALLOW={"audit/intake.py","audit/phase.py","audit/budget.py","council/astra/cut.py","council/chair/aligned.py","council/chair/front.py","council/chair/projective.py","council/chair/join.py","council/chair/stress.py","council/chair/review_neon.py","council/chair/moments.py","council/chair/carry.py"}
fn=sys.argv[1]
assert fn in ALLOW and not sys.flags.optimize and sys.dont_write_bytecode
path=ROOT/fn
assert path.resolve().is_relative_to(ROOT)
os.chdir(path.parent)
start=time.monotonic()
sys.argv=[str(path)]
runpy.run_path(str(path),run_name='__main__')
proc=psutil.Process()
peak=proc.memory_info().peak_wset
assert peak<=400_000_000,peak
row={"path":fn,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"status":"PASS","peak_RSS_bytes":peak,"seconds":round(time.monotonic()-start,3),"cpu_affinity":proc.cpu_affinity(),"num_threads_including_Windows_helpers":proc.num_threads(),"threads_with_100ms_CPU":sum(t.user_time+t.system_time>.1 for t in proc.threads())}
with (ROOT/'tests/latest.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
print(json.dumps(row))
