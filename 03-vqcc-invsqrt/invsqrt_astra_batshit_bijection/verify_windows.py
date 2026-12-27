# SPDX-License-Identifier: Apache-2.0
"""Run the two measurement checks sequentially on native Windows."""
import os,subprocess,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
tools=Path(os.environ.get("QHDL_SCRIPTS",ROOT.parents[2]/"00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"))
assert (tools/"qhdl_alloutcome.py").is_file()
out=ROOT/"output"
tmp=ROOT/"tmp"
tmp.mkdir(exist_ok=True)
os.environ.setdefault("QHDL_OFFICIAL_ROOT",str(ROOT.parents[1]/"data/official"))
os.environ.setdefault("QHDL_DATASET",str(tmp/"dataset_not_read_by_kmx"))
os.environ.setdefault("QHDL_OUTPUTS",str(tmp/"qhdl_outputs"))
os.environ.setdefault("PYTHONUTF8","1")
os.environ.update(QHDL_WORK=str(tmp/"qhdl"),QHDL_SCRIPTS=str(tools),QHDL_INVSQRT_REF_CACHE=str(tmp/"reference.npz"),TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
raw=out/"parent.kmx"
final=out/"invsqrt.kmx"
with (out/"alloutcome.json").open("wb") as fd,(out/"qhdl.log").open("wb") as err:
    subprocess.run([sys.executable,"-B",str(tools/"qhdl_alloutcome.py"),str(raw),str(final),"--out",str(tmp/"qhdl"),"--json"],check=True,stdout=fd,stderr=err)
r=json.loads((out/"alloutcome.json").read_bytes())
assert r["n_rows"]==3_133_452 and r["verdict"]=="EQUIVALENT_ON_ACTIVATING_SAMPLES"
assert not r["targets_skipped"] and not r["uncovered_targets"]
assert r["parent"]==sha(raw)[:12] and r["child"]==sha(final)[:12]
print(r["verdict"], r["n_rows"],flush=True)
subprocess.run([sys.executable,"-B","branches.py",str(final)],check=True)
p=json.loads((out/"measurement_proof.json").read_bytes())
assert p["domain"]==3_133_452 and p["kmx_sha256"]==sha(final)
print("Measurement branch check passed",p["measurements"],flush=True)
