#!/usr/bin/env bash
set -e
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_m7_u19
KMPY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
VQK=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

echo "=== 1. stage_ho_c18.py ==="
$KMPY stage_ho_c18.py

echo "=== 2. stage_end.py ==="
$KMPY stage_end.py

echo "=== 3. build_d36_c18.py ==="
$KMPY build_d36_c18.py

echo "=== 4. vqk verify (ALL 3,133,452 inputs!) + vqk cost + vqk profile ==="
$VQK cost circuits/d36_c18_q36.kmb
$VQK verify invsqrt circuits/d36_c18_q36.kmb --shots-per-x 1 --threads 3
$VQK profile circuits/d36_c18_q36.kmb --threads 3
