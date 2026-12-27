#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Windows builds all instructions and performs all numerical and Boolean searches.
# Linux is used only for the competition runtime, serialization and verification.
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$base/.venv/bin/python"
vqk=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
verifier="$base/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
export PYTHONPATH="$base/data/official/kickmix"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TEMP="$PWD/work" TMP="$PWD/work" TMPDIR="$PWD/work"
mkdir -p work
ulimit -v 990000
f="${1:-output}"
mkdir -p "$f/official"
"$py" -B - "$f" "$verifier" <<'PY'
from pathlib import Path
import kickmix,sys,hashlib,json
folder=Path(sys.argv[1])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(sys.argv[2])=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
assert sha(kickmix.__file__)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
x=folder/'invsqrt.kmx'
b=folder/'invsqrt.kmb'
d=json.loads((folder/'build.json').read_text())
assert sha(x)==d['kmx_sha256']
c=kickmix.Circuit.from_file(str(x),format='kmx')
assert c.num_qubits==d['peak']<=36
c.to_file(str(b),format='kmb')
assert c==kickmix.Circuit.from_file(str(b),format='kmb')
print(c.num_qubits,len(c),sha(b))
(folder/'kmb.sha256').write_text(sha(b)+'  invsqrt.kmb\n')
PY
b="$f/invsqrt.kmb"
"$vqk" verify invsqrt "$b" --threads 2 --shots-per-x 1 --repro-out "$f/repro.json" | tee "$f/vqk.json"
if [ "${2:-}" != full ]; then exit 0; fi
grep -q 'PASS' "$f/vqk.json"
sha=$(sha256sum "$b" | cut -d' ' -f1)
for draw in atlas quartz birch; do
  salt="inv-blitz-20261226-$draw"
  file="$f/official/$draw"
  if [ -f "$file.json" ] && grep -q "$sha" "$file.json" && grep -q 'PASS' "$file.json"; then continue; fi
  date -u '+%F %T UTC' | tee "$file.begin"
  test "$sha" = "$(sha256sum "$b" | cut -d' ' -f1)"
  args=("$py" -B "$verifier" "$b" --n-p 10 --shots-per-x 64 --max-workers 2 --batch-size 5376 --salt "$salt")
  printf '%q ' "${args[@]}" > "$file.cmd"
  "${args[@]}" > "$file.tmp" 2> "$file.stderr"
  test "$sha" = "$(sha256sum "$b" | cut -d' ' -f1)"
  grep -q "$sha" "$file.tmp"
  grep -q 'PASS' "$file.tmp"
  mv "$file.tmp" "$file.json"
  date -u '+%F %T UTC' | tee "$file.end"
  cat "$file.json"
done

