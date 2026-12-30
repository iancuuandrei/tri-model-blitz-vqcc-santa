#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${VQCC_BASE:=/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
: "${VQK_BINARY:=$(dirname "$VQCC_BASE")/00-alphaevolve-arena/sota_infra/bin/vqk}"
export PYTHONPATH="$VQCC_BASE/data/official/kickmix"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$VQCC_BASE/.venv/bin/python"
official="$VQCC_BASE/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
for name in "$@"; do
  test -s "$name/invsqrt.kmb"
  "$py" -B - "$name" <<'PY'
import sys,json,kickmix,tempfile
from pathlib import Path
p=Path(sys.argv[1])
a=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=kickmix.Circuit.from_file(str(p/'invsqrt.kmb'),format='kmb')
assert a==b and b.num_qubits==36
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'copy.kmb'
    a.to_file(str(f),format='kmb')
    assert f.read_bytes()==(p/'invsqrt.kmb').read_bytes()
assert len(a)==json.loads((p/'cost.json').read_text())['operations']
print(p,'Kickmix roundtrip ok',len(a),flush=True)
PY
  if [[ "${REVERIFY:-0}" == 1 || ! -s "$name/google1.json" ]]; then
    "$py" -B "$official" "$name/invsqrt.kmb" --shots-per-x 1 --batch-size 2044 --max-workers 4 > "$name/google1.tmp"
    mv "$name/google1.tmp" "$name/google1.json"
  fi
  cat "$name/google1.json"
  if [[ "${REVERIFY:-0}" == 1 || ! -s "$name/vqk.json" ]]; then
    "$VQK_BINARY" verify invsqrt "$name/invsqrt.kmb" --threads 3 --shots-per-x 1 > "$name/vqk.tmp"
    mv "$name/vqk.tmp" "$name/vqk.json"
  fi
  grep -E 'status|score|min_margin_units|circuit_sha256' "$name/vqk.json"
  "$py" -B - "$name" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
sha=hashlib.sha256((p/'invsqrt.kmb').read_bytes()).hexdigest()
for n in ('google1','vqk'):
    row=json.loads((p/(n+'.json')).read_bytes())
    assert row['circuit_sha256']==sha and row['status']=='PASS' and row['verified_shots']==3133452
PY
done
