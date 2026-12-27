#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cuda"
export PYTHONPATH="$PWD/../../data/official/verifiers:$PWD/../../data/official/kickmix"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PATH="$PWD/../../.venv/bin:$HOME/.local/bin:$PATH"
mkdir -p .cache/torch/kernels .cuda
case "${CPUS:-10-12}" in 10|11|12|10-12) ;; *) echo "Use a core in 10-12" >&2; exit 2 ;; esac
exec taskset -c "${CPUS:-10-12}" "$@"
