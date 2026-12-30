#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" QHDL_WORK="$PWD/tmp/qhdl" QHDL_INVSQRT_REF_CACHE="$PWD/tmp/reference.npz"
ulimit -v 983040
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
arena="$(dirname "$prj")/00-alphaevolve-arena"
export PYTHONPATH="$prj/data/official/kickmix"
py="$prj/.venv/bin/python"
kit="$arena/sota_infra/bin/vqk"
tools="$arena/research/sota_repos/manwithacat-tools/scripts"
f="${1:-output}"
mkdir -p tmp "$f"
"$py" -B - "$f" <<'PY'
import os,json,sys,hashlib
from pathlib import Path
import kickmix
p=Path(sys.argv[1])
def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
assert sha(kickmix.__file__)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
d=json.loads((p/'build.json').read_text())
assert d['kmx_sha256']==sha(p/'invsqrt.kmx')
c=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=p/'invsqrt.kmb'
assert b.exists() and sha(b)==d['kmb_sha256']
portable=b.read_bytes()
c.to_file(str(b),format='kmb')
assert b.read_bytes()==portable
assert c==kickmix.Circuit.from_file(str(b),format='kmb')
assert c.num_qubits==d['peak'] and c.num_qubits==36
d.update(kmb_sha256=sha(b),Q=c.num_qubits)
(p/'build.json').write_text(json.dumps(d,indent=2)+'\n')
print(sha(b),c.num_qubits,len(c))
PY
/usr/bin/time -v -o "$f/native_usage.txt" "$kit" verify invsqrt "$f/invsqrt.kmb" --threads 2 --shots-per-x 1 --repro-out "$f/repro.json" | tee "$f/vqk.json"
if [[ "${2:-}" == all ]]; then
    "$py" -B activation.py "$tools" "$f" 2> "$f/qhdl.log"
    "$py" -B -c "import json; d=json.load(open('$f/alloutcome.json'));print(d['verdict'], d['n_rows'])"
fi
