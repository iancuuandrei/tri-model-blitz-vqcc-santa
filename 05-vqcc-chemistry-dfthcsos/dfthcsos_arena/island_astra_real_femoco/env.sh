#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export ISLAND="$ROOT/dfthcsos_arena/island_astra_real_femoco"
export OFFICIAL="$ROOT/data/official"
export VERIFY="$OFFICIAL/verifiers/dfthcsos/verify.py"
export SAMPLE="$OFFICIAL/sample_submission/dfthcsos"
export PYTHONPATH="$OFFICIAL/kickmix:$OFFICIAL/verifiers:$ISLAND"
export PATH="$ROOT/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TMPDIR="$ISLAND/.tmp" XDG_CACHE_HOME="$ISLAND/.cache" HOME="$ISLAND/.home"
cd "$ISLAND"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HOME" runs tests
