#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PROJECT="${PROJECT:-$(cd ../.. && pwd)}"
export VQ_PYTHON="${VQ_PYTHON:-$PROJECT/.venv/bin/python}"
export TMPDIR="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/data/official/kickmix:$PROJECT/data/official/verifiers"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache"

