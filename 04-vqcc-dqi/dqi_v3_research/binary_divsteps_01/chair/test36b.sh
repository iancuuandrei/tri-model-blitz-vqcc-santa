#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One interrupted official check for R36b. Original CLI, no injected library.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=28,30 PATH="$HOME/.cargo/bin:$PATH"
cd candidate
test -s receipts/008850d0c956783f/engine.json
test ! -e official3g.log
test ! -e receipts/008850d0c956783f/official.json
test ! -e receipts/008850d0c956783f/official-0.json
test ! -e receipts/008850d0c956783f/official-0.partial
bash ../chair/scope36b.sh official "$PY" -uB ../chair/official3g.py official dqi.kmb --threads 2 > official3g.log 2>&1 || { tail -32 official3g.log; exit 2; }
tail -10 official3g.log
