#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -Sv 983040
ulimit -Hv 983040
export TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD"
py=${PY70:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python}
g++ -std=c++20 -O3 -fPIC -shared sweep.cpp -o libsweep70.so
"$py" -B -u rebuild70.py "$@"

