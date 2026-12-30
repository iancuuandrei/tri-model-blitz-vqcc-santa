#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ -z "${PROJECT:-}" ]]; then
    PROJECT="$PWD"
    while [[ "$PROJECT" != / && ! -f "$PROJECT/data/official/verifiers/dfthcsos/verify.py" ]]; do
        PROJECT="$(dirname "$PROJECT")"
    done
    export PROJECT
fi
export VQ_PYTHON="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
if ! test -x "$VQ_PYTHON"; then export VQ_PYTHON="$PROJECT/.venv/bin/python"; fi
test -x "$VQ_PYTHON"
test -f "$PROJECT/data/official/verifiers/dfthcsos/verify.py"
export TMPDIR="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/data/official/kickmix:$PROJECT/data/official/verifiers"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache"

