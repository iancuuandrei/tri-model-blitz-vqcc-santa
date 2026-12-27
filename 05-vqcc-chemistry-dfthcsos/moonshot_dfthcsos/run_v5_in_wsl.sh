#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

BASE="/mnt/d/tri-model-blitz/04-google-quantum-vqcc"
PY="$BASE/.venv/bin/python"
export PYTHONPATH="$BASE/data/official/kickmix:$BASE/data/official/verifiers"

echo "=== Running Moonshot Research Lab #3 (v5 QAT-Givens) on cached FeMoCo ==="
"$PY" "$BASE/moonshot_dfthcsos/build_moonshot_v5_qat_givens.py"

echo ""
echo "=== Standalone Zero-Trust Official CLI Verification ==="
"$PY" "$BASE/data/official/verifiers/dfthcsos/verify.py" "$BASE/moonshot_dfthcsos/submission_moonshot_v5"
