#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers"
py="$ROOT/.venv/bin/python"
case "$1" in
  score) exec "$py" "$ROOT/data/official/verifiers/dfthcsos/verify.py" "$2" ;;
  *) exec "$py" -B -u "$@" ;;
esac
