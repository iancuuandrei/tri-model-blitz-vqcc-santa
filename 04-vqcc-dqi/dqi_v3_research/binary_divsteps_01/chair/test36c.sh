#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
set -euo pipefail
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=28,30 PATH="$HOME/.cargo/bin:$PATH"
test -s cmain/dqi.kmb
test -s crepro/dqi.kmb
test ! -e cmain/native36c-retry.log
test ! -e cmain/official36c.log
cd cmain
{
bash ../chair/scope36c.sh native "$PY" -uB replay11.py dqi.kmb receipts
bash ../chair/scope36c.sh native "$PY" -uB ../chair/regress36c.py
bash ../chair/scope36c.sh native "$PY" -uB ../chair/native36c.py engine dqi.kmb --threads 2
} > native36c-retry.log 2>&1
tail -10 native36c-retry.log
if [[ "${1:-}" = native ]]; then exit 0; fi
bash ../chair/scope36c.sh official "$PY" -uB ../chair/official3g.py official dqi.kmb --threads 2 > official36c.log 2>&1 || { tail -32 official36c.log; exit 2; }
tail -10 official36c.log
