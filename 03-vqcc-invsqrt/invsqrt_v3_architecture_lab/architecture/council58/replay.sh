#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Re-evaluate untouched KMB bytes. The local verification helpers are external.
set -euo pipefail
cd "$(dirname "$0")"
: "${VQCC_BASE:=/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
: "${VQK_BINARY:=$(dirname "$VQCC_BASE")/00-alphaevolve-arena/sota_infra/bin/vqk}"
export PYTHONPATH="$VQCC_BASE/data/official/kickmix"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$VQCC_BASE/.venv/bin/python"
official="$VQCC_BASE/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
workers="${WORKERS:-3}"
shots="${SHOTS:-1}"
for folder in "$@"; do
  test -s "$folder/invsqrt.kmb"
  "$py" -B - "$folder" <<'PY'
import sys,json,kickmix,tempfile
from pathlib import Path
p=Path(sys.argv[1])
a=kickmix.Circuit.from_file(str(p/'invsqrt.kmx'),format='kmx')
b=kickmix.Circuit.from_file(str(p/'invsqrt.kmb'),format='kmb')
assert a==b
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'copy.kmb'
    a.to_file(str(f),format='kmb')
    assert f.read_bytes()==(p/'invsqrt.kmb').read_bytes()
print(p,'Kickmix roundtrip',b.num_qubits,len(b),flush=True)
PY
  gp="$folder/google$shots.json"
  net="$folder/vqk.json"
  if [[ ! -s "$net" ]]; then
    "$VQK_BINARY" verify invsqrt "$folder/invsqrt.kmb" --threads "$workers" --shots-per-x 1 > "$net.tmp"
    mv "$net.tmp" "$net"
  fi
  if [[ ! -s "$gp" ]]; then
    "$py" -B "$official" "$folder/invsqrt.kmb" --shots-per-x "$shots" --batch-size 2044 --max-workers "$workers" > "$gp.tmp"
    mv "$gp.tmp" "$gp"
  fi
  "$py" -B - "$folder" "$gp" "$net" "$shots" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);sha=hashlib.sha256((p/'invsqrt.kmb').read_bytes()).hexdigest()
for n,k in [(sys.argv[2],int(sys.argv[4])),(sys.argv[3],1)]:
    row=json.loads(Path(n).read_bytes())
    print(n,row['status'],row['score'],row['verified_shots'],sha,flush=True)
    assert row['circuit_sha256']==sha and row['status']=='PASS' and row['verified_shots']==k*3133452
PY
done
