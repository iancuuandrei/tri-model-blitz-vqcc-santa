#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -eu
cd -- "$(dirname -- "$0")"
export BASE="$(cd ../.. && pwd)" HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp"
export OFFICIAL="$BASE/data/official"
export VERIFY="$OFFICIAL/verifiers/dfthcsos/verify.py"
export PYTHONPATH="$OFFICIAL/kickmix:$OFFICIAL/verifiers:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS="${BLAS:-4}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
mkdir -p .tmp .cache
PY="$BASE/.venv/bin/python"
case "$1" in
  score) exec "$PY" -B "$VERIFY" "$2" > "$3" ;;
  *) exec "$PY" -B -u "$@" ;;
esac
