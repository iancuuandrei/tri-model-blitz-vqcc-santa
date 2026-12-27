#!/usr/bin/env bash
set -euo pipefail
export ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export A=$ROOT/dfthcsos_arena
export W=$A/island_astra_v2_sparseframe
cd "$W"
mkdir -p .tmp .cache .home tests
export HOME=$W/.home XDG_CACHE_HOME=$W/.cache TMPDIR=$W/.tmp TEMP=$W/.tmp TMP=$W/.tmp
export V=$ROOT/data/official/verifiers/dfthcsos
export PYTHONPATH=$ROOT/data/official/kickmix:$ROOT/data/official/verifiers:$W
export PATH="$ROOT/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 BLIS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
