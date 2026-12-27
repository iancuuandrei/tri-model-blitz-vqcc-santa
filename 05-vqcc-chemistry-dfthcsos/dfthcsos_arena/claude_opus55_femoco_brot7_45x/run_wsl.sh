#!/usr/bin/env bash
# Run a python script in the fast native WSL venv with the official verifier on the path.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=/home/andrei/opus55_kickmix:/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x
exec /home/andrei/opus55_venv/bin/python "$@"
