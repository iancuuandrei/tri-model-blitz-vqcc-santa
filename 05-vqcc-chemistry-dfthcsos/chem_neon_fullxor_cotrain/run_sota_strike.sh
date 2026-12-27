#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export MKL_NUM_THREADS=3
export NUMEXPR_NUM_THREADS=3

PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
export PYTHONPATH="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix:/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers:/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_fullxor_cotrain"
DIR="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_fullxor_cotrain"

cd "$DIR"
echo "=== ENV PROBE ==="
"$PY" -c "import numpy, scipy, kickmix; print('np/sp/km OK')
try:
 import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
except ImportError:
 print('torch: NOT INSTALLED (using fast NumPy/SciPy path)')"

echo "=== STEP 1: FULL-XOR 4|7 COMPILER SELF-TEST (A=1092, H=69, 35-BIT SYMBOLIC PROOF) ==="
"$PY" -u fullxor_compiler.py --self-test

echo "=== STEP 2: CHAMPION A (8,127,54) CO-TRAINING + 100% FULL-XOR CERTIFICATION ==="
"$PY" -u cotrain_femoco_sota.py --shape 8,127,54 --cont-steps 4000 --lm-steps 8 --schedules taper_chainbreak,taper_sota,taper_lite,zero
