#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run a command in the project WSL venv with kickmix + official verifiers on the path (3 threads).
set -euo pipefail
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
cd "$ROOT/sota_strike/chem_opus55_new_factor"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers:$PWD"
exec taskset -c 0-2 "$ROOT/.venv/bin/python" "$@"
