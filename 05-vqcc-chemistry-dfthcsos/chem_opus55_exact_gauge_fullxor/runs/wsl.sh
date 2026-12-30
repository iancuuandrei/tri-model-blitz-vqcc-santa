#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run a command inside WSL from base/, pinned to 3 cores, single-threaded numerics.
set -euo pipefail
cd "$(dirname "$0")/../base"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/../runs/tmp" XDG_CACHE_HOME="$PWD/../runs/tmp"
mkdir -p "$TMPDIR"
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export PYTHONPATH="$ROOT/data/official/verifiers:$ROOT/data/official/kickmix:$PWD"
export VQ_PYTHON=${VQ_PYTHON:-$HOME/opus55_venv/bin/python}
exec taskset -c "${CPUS:-20-22}" "$@"
