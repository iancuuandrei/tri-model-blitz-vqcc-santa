#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp"
ulimit -v 2936012
base="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
arena="$(dirname "$base")/00-alphaevolve-arena"
export PYTHONPATH="$base/data/official/kickmix"
py="$base/.venv/bin/python"
kit="$arena/sota_infra/bin/vqk"
for f in "$@"; do
"$py" -B - "$f" <<'PY'
import os,json,sys,hashlib
from pathlib import Path
import kickmix
p=Path(sys.argv[1])
def sha(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
d=json.loads((p/'build.json').read_text())
assert d['kmx_sha256']==sha(p/'invsqrt.kmx')
c=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=p/'invsqrt.kmb'
independent=p/'kickmix-reference.kmb'
c.to_file(str(independent),format='kmb')
assert independent.read_bytes()==b.read_bytes()
independent.unlink()
assert c==kickmix.Circuit.from_file(str(b),format='kmb')
assert c.num_qubits==d['peak'] and c.num_qubits in (34,35)
d.update(kmb_sha256=sha(b),Q=c.num_qubits,kickmix_sha256=sha(kickmix.__file__))
(p/'build.json').write_text(json.dumps(d,indent=2)+'\n')
print(sha(b),c.num_qubits,len(c))
PY
"$kit" verify invsqrt "$f/invsqrt.kmb" --threads 2 --shots-per-x 1 --repro-out "$f/repro.json" | tee "$f/vqk.json"
done
