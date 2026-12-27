#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" PYTHONNOUSERSITE=1
ulimit -v 3000000
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
arena="$(dirname "$prj")/00-alphaevolve-arena"
export PYTHONPATH="$prj/data/official/kickmix"
py="$prj/.venv/bin/python"
kit="$arena/sota_infra/bin/vqk"
f="${1:-output}"
"$py" -B - "$f" <<'PY'
import os,json,sys,hashlib
from pathlib import Path
import kickmix
p=Path(sys.argv[1])
assert p.resolve().is_relative_to(Path.cwd())
def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
assert sha(kickmix.__file__)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
d=json.loads((p/'build.json').read_text())
assert d['kmx_sha256']==sha(p/'invsqrt.kmx')
c=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=p/'invsqrt.kmb'
c.to_file(str(b),format='kmb')
assert c==kickmix.Circuit.from_file(str(b),format='kmb')
assert c.num_qubits==d['peak']
d.update(kmb_sha256=sha(b),Q=c.num_qubits)
(p/'build.json').write_text(json.dumps(d,indent=2)+'\n')
print(sha(b),c.num_qubits,len(c))
PY
if [[ "$f" == "output" ]]; then
    "$kit" verify invsqrt "$f/invsqrt.kmb" --threads 2 --shots-per-x 1 --repro-out "$f/repro.json" | tee "$f/vqk.json"
fi
