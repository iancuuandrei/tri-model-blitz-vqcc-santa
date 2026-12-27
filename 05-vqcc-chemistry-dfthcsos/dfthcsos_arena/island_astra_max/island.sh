#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
mkdir -p .tmp
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" PYTHONPATH="$PWD/.deps" PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec ../../.venv/bin/python "$@"
