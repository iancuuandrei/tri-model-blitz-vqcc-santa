#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
# One wrapper and the verifier with its two forked workers. Each process
# has a virtual address ceiling. 3*960 MiB and the small driver fit 3 GiB.
ulimit -v 983040
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export PYTHONPATH="$prj/data/official/kickmix"
exec "$prj/.venv/bin/python" -B certify.py "$@"
