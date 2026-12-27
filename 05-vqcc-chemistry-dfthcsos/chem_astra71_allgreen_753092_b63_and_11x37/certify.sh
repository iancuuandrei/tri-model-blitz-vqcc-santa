#!/usr/bin/env bash
# CPU-only wrapper. The pinned verify.py accepts --salt and has no --threads.
set -euo pipefail
[[ "${1:-}" == "--threads" && "${2:-}" == "2" ]] || { echo "usage: bash certify.sh --threads 2 [archive] [output]" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
b="${VQCC_ROOT:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
py="$b/.venv/bin/python"
v="$b/data/official/verifiers/dfthcsos"
archive="${3:-release/best.zip}"
log="${4:-logs/verify}"
mkdir -p "$log"
ulimit -v 2540000
export LC_ALL=C
(
  cd "$v"
  sha256sum --check <<'HASH'
0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d  verify.py
ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8  scoreinfra/dfthc_math.py
fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c  scoreinfra/circuits.py
7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da  scoreinfra/costs_prepare.py
a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39  scoreinfra/reference.py
7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87  FeMoCo76o113e.fixed_shifts.npz
e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd  FeMoCo76o113e.fcidump
HASH
) > "$log/inputs.txt"
tmpdir="$(mktemp -d "$PWD/check71.XXXXXXXX")"
trap 'rm -f -- "$tmpdir"/angle_k_*.kmb "$tmpdir/submission.npz"; rmdir "$tmpdir"' EXIT
taskset -c 4,5 "$py" -B - "$archive" "$tmpdir" <<'PY'
import sys,zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    assert sorted(z.namelist())==sorted(["submission.npz"]+[f"angle_k_{i}.kmb" for i in range(15)])
    z.extractall(sys.argv[2])
PY
fingerprint(){ (cd "$tmpdir" && sha256sum submission.npz angle_k_*.kmb); sha256sum "$archive"; }
fingerprint > "$log/before.sha256"
for salt in Astra71-sun-4731 Astra71-ice-9082 Astra71-birch-1663;do
   /usr/bin/time -v taskset -c 4,5 "$py" -B -u "$v/verify.py" "$tmpdir" --salt "$salt" > "$log/$salt.json" 2> "$log/$salt.time"
   grep -E '"(status|score|verified_shots|submission_sha256)"' "$log/$salt.json"
   grep -E 'Maximum resident|wall clock' "$log/$salt.time"
done
fingerprint > "$log/after.sha256"
diff -u "$log/before.sha256" "$log/after.sha256"
taskset -c 4,5 "$py" -B - "$log" "$v" <<'PY'
import json,sys,pathlib
sys.path.insert(0,str(pathlib.Path(sys.argv[2]).parent))
from dfthcsos.scoreinfra.circuits import initial_seed
ps=sorted(pathlib.Path(sys.argv[1]).glob('Astra71-*.json'))
data=[json.loads(p.read_bytes()) for p in ps]
assert len(data)==3 and all(x['status']=='PASS' for x in data)
assert all(x==data[0] for x in data)
seeds={p.stem:str(initial_seed(data[0]['submission_sha256'],p.stem)) for p in ps}
assert len(set(seeds.values()))==3
(pathlib.Path(sys.argv[1])/'seeds.json').write_text(json.dumps(seeds,indent=2)+'\n')
PY
