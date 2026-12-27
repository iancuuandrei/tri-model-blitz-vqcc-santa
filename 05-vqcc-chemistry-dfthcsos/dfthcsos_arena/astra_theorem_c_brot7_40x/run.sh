#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers"
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
PY="$ROOT/.venv/bin/python"
case "${1:-}" in
  score)
    "$PY" "$ROOT/data/official/verifiers/dfthcsos/verify.py" "$2" | tee "$3"
    ;;
  test)
    "$PY" -m unittest discover -s tests -v
    ;;
  *)
    exec "$PY" -u "$@"
    ;;
esac
