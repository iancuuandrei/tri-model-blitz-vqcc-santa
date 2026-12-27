#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# verify.py lacks thread switches. This launcher consumes --threads 2.
set -euo pipefail
[[ "$1" == --threads && "$2" == 2 && "$#" == 3 ]]
name="$3"
[[ "$name" =~ ^[a-zA-Z0-9_]+$ ]]
root=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$root/.venv/bin/python"
base="$root/data/official"
verify="$base/verifiers/dfthcsos/verify.py"
dest="$PWD/receipts/$name"
mkdir -p "$dest" .cache
export CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 RAYON_NUM_THREADS=2 KICKMIX_NUM_THREADS=2
export PYTHONPATH="$base/kickmix:$base/verifiers" LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
taskset -pc 0,1 "$BASHPID" > "$dest/affinity.log"
ulimit -v 3145728
manifest="$PWD/official.sha256"
(cd "$base" && sha256sum --check "$manifest") > "$dest/official-before.log"
(cd "$name" && sha256sum *.kmb submission.npz) > "$dest/before.sha256"
"$py" -B - "$name" <<'PY'
import os,json,sys,hashlib,zipfile
from pathlib import Path
name=sys.argv[1]
proof=json.loads(Path(name+'.proof.json').read_text())
N=len(proof['loaders'])
assert N in (13,15)
cc=sum(x['ccx'] for x in proof['loaders'])
assert proof['ccx_per_pass']==cc and cc < (4677 if N==13 else 3448)
assert max(x['qubits']for x in proof['loaders'])<=128
assert all(x['phase_coefficients_zero'] and x['z_pow']==x['word_controls']==0 for x in proof['loaders'])
assert (proof['negative_rejections'] if N==13 else json.loads(Path(name+'.negative.json').read_text())['mutations_rejected'])>=240
with zipfile.ZipFile(name+'.zip')as f:
    assert len(f.namelist())==N+1
    for p in Path(name).iterdir():assert p.read_bytes()==f.read(('' if N==13 else 'dfthcsos/')+p.name)
assert hashlib.sha256(Path(os.environ["PYTHONPATH"].split(':')[-1],"dfthcsos","verify.py").read_bytes()).hexdigest()=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
print('admitted',name,N,cc)
PY
for salt in '' tensor-2026-x tensor-2026-y;do
    out="$dest/${salt:-default}"
    echo "$name '${salt}' $(date -u +%FT%TZ)"
    /usr/bin/time -v -o "$out.rss" "$py" -B -u "$verify" "$PWD/$name" --salt "$salt" > "$out.json" 2> "$out.stderr"
    "$py" -B - "$out" "$salt" "$name" "$verify" <<'PY'
import os,json,sys,hashlib
from pathlib import Path
out,salt,name,verify=sys.argv[1:]
from dfthcsos.scoreinfra.circuits import initial_seed
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
r=json.loads(Path(out+'.json').read_text())
proof=json.loads(Path(name+'.proof.json').read_text())
N=len(proof['loaders'])
if N==13:assert sha(Path(name)/'submission.npz')==proof['submission_npz_sha256']
else:assert sha(Path(name)/'submission.npz')==json.loads(Path(name+'.audit.json').read_text())['submission_sha256']
assert all(sha(Path(name)/f'angle_k_{i}.kmb')==row['sha256'] for i,row in enumerate(proof['loaders']))
assert r['verified_shots']==64*(1237 if N==13 else 1219)
assert r['status']=='PASS' and r['num_circuits']==N and r['batch_size']==(6 if N==13 else 5)
assert r['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
assert r['resources']['angles_qubits']==max(x['qubits']for x in proof['loaders'])<=128
assert r['score']<(340382000 if N==13 else 252764000)
assert max(r['metrics']['error_1'],r['metrics']['error_2'])<.020
assert r['score']==r['num_qubits']*r['lambda_eff']*r['toffoli_count'] or abs(r['score']-r['num_qubits']*r['lambda_eff']*r['toffoli_count'])<1e-5
rss=int(next(x.split()[-1] for x in Path(out+'.rss').read_text().splitlines() if 'Maximum resident set size' in x))
assert 0<rss<4194304
run=dict(threads=2,cores=sorted(os.sched_getaffinity(0)),address_limit_KiB=3145728,salt=salt,derived_seed=initial_seed(r['submission_sha256'],salt),peak_rss_KiB=rss,verify_sha256=sha(verify),receipt_sha256=sha(out+'.json'))
assert run['cores']==[0,1] and run['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
Path(out+'.run.json').write_text(json.dumps(run,indent=2))
print(r['status'],r['score'],r['metrics'],rss)
PY
done
(cd "$base" && sha256sum --check "$manifest") > "$dest/official-after.log"
(cd "$name" && sha256sum *.kmb submission.npz) > "$dest/after.sha256"
cmp "$dest/before.sha256" "$dest/after.sha256"
cmp "$dest/official-before.log" "$dest/official-after.log"
echo "verified $name"
