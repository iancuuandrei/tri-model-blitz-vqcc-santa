#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Source after cd to the run folder. Override PROJECT when replaying elsewhere.
export PROJECT="${PROJECT:-$(cd ../.. && pwd)}"
if [[ ! -d "$PROJECT/data/official" ]]; then PROJECT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc; fi
export VQ_PYTHON="${VQ_PYTHON:-$PROJECT/.venv/bin/python}"
export PATH="$(dirname "$VQ_PYTHON"):$PROJECT/.venv/bin:$PATH"
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/data/official/kickmix:$PROJECT/data/official/verifiers"
export KICKMIX_ENGINE_VERIFIERS="$PROJECT/data/official/verifiers" KICKMIX_ENGINE_CACHE="$PWD/.cache/engine"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export CUDA_CACHE_PATH="$PWD/.cuda"
mkdir -p .cache .cuda
