#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ "$1" == --threads && "$2" == 2 && "$#" -ge 4 ]]
shift 2
root=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
base="$root/data/official"
cd "$(dirname "$0")/../work"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$PWD" XDG_CACHE_HOME="$PWD" TMPDIR="$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 RAYON_NUM_THREADS=2 KICKMIX_NUM_THREADS=2
export PYTHONPATH="$base/kickmix:$base/verifiers" LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
ulimit -v 3145728
exec taskset -c 0,1 "$root/.venv/bin/python" -B -u ../src/chemical.py "$@"
