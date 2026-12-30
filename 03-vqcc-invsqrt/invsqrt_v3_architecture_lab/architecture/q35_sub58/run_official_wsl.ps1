# SPDX-License-Identifier: Apache-2.0
# Wrapper to verify any KMX/KMB folder via WSL vqk + official Google verifier.
param(
    [Parameter(Mandatory=$true)][string]$Folder,
    [int]$Shots = 1,
    [int]$Workers = 3
)
$ErrorActionPreference = "Stop"
$abs = (Resolve-Path $Folder).Path
$wslPath = ($abs -replace '\\','/' -replace '^([A-Za-z]):', { '/mnt/' + $_.Groups[1].Value.ToLower() })
$cmd = @"
set -euo pipefail
VQCC_BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
VQK_BIN=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
export PYTHONPATH="`$VQCC_BASE/data/official/kickmix"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="`$VQCC_BASE/.venv/bin/python"
official="`$VQCC_BASE/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
dir="$wslPath"
test -s "`$dir/invsqrt.kmb"
"`$py" -B - "`$dir" <<'PY'
import sys, kickmix, tempfile
from pathlib import Path
p = Path(sys.argv[1])
a = kickmix.Circuit.from_file(str(p/'invsqrt.kmx'), format='kmx')
b = kickmix.Circuit.from_file(str(p/'invsqrt.kmb'), format='kmb')
assert a == b
with tempfile.TemporaryDirectory() as d:
    f = Path(d)/'copy.kmb'
    a.to_file(str(f), format='kmb')
    assert f.read_bytes() == (p/'invsqrt.kmb').read_bytes()
print("Kickmix roundtrip PASS:", b.num_qubits, "qubits,", len(b), "ops", flush=True)
PY
"`$VQK_BIN" verify invsqrt "`$dir/invsqrt.kmb" --threads $Workers --shots-per-x 1 > "`$dir/vqk.json.tmp"
mv "`$dir/vqk.json.tmp" "`$dir/vqk.json"
cat "`$dir/vqk.json"
"`$py" -B "`$official" "`$dir/invsqrt.kmb" --shots-per-x $Shots --batch-size 2044 --max-workers $Workers > "`$dir/google$Shots.json.tmp"
mv "`$dir/google$Shots.json.tmp" "`$dir/google$Shots.json"
cat "`$dir/google$Shots.json"
"@
wsl -e bash -lc $cmd
