#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export VQCC_BASE="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export VQCC_REBUILD="${VQCC_REBUILD:-$(realpath ../isolated/output)}"
export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 983040
exec taskset -c "${VQCC_CPUS:-10,12}" "$VQCC_BASE/.venv/bin/python" -B -u certify.py
