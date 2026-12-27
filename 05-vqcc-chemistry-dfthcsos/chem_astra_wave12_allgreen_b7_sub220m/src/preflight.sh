#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ "$1" == --threads && "$2" == 2 && "$#" == 2 ]]
ulimit -v 3145728
taskset -pc 0,1 "$BASHPID"
export HOME="$PWD/work" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$PWD/work"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 KICKMIX_NUM_THREADS=2
root=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
"$root/.venv/bin/python" -B --version
m="$PWD/src/official.sha256"
cd "$root/data/official"
sha256sum --check "$m"
