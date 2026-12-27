#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/source.zip
rm -rf /tmp/isolated_wsl_lane1
mkdir -p /tmp/isolated_wsl_lane1
cd /tmp/isolated_wsl_lane1
"$PY" -B -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$SRC"
"$PY" -B rebuild.py manifest
"$PY" -B verify_logic.py
"$PY" -B build.py --folder output
"$PY" -B ledger.py output
"$PY" -B rebuild.py
echo "=== WSL LINUX ISOLATED REBUILD BYTE-IDENTICAL ==="
rm -rf /tmp/isolated_wsl_lane1
