#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export BASE="$(realpath ../..)" OUT="$PWD"
export PREV="$BASE/sota_strike/chem_astra_8_127_50" VER="$BASE/data/official/verifiers" REPOS="$(realpath "$BASE/../00-alphaevolve-arena/research/sota_repos")"
export GPU=/home/andrei/opus55_venv/bin/python PY="$BASE/.venv/bin/python"
export PYTHONPATH="$VER:$BASE/data/official/kickmix" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CUDA_MODULE_LOADING=LAZY TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/.torch" VQ_DFTHC_CACHE="$PWD/.ref"
taskset -pc 21-23 $$ >/dev/null
