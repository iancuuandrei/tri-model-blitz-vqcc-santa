#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -eu
cd -- "$(dirname -- "$0")"
export BASE="$(cd ../.. && pwd)" ISLAND="$PWD"
export OFFICIAL="$BASE/data/official"
export SAMPLE="$OFFICIAL/sample_submission/dfthcsos"
export VERIFY="$OFFICIAL/verifiers/dfthcsos/verify.py"
export PYTHONPATH="$OFFICIAL/kickmix:$OFFICIAL/verifiers:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp"
export OPENBLAS_NUM_THREADS="${WORKERS:-2}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p .tmp .cache
export PY="$BASE/.venv/bin/python"
case "$1" in
  baseline) exec "$PY" -B "$VERIFY" "$SAMPLE" > baseline.json ;;
  score) exec "$PY" -B "$VERIFY" "$2" > "$3" ;;
  *) exec "$PY" -B -u "$@" ;;
esac
