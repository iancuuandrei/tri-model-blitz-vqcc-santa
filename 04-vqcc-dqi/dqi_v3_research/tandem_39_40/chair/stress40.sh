#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=4,6
cd candidate
test -s tmp/heap76.so && test -s dqi.kmb && test ! -e stress40.log && test ! -e receipts/stress36.json
bash run76.sh native bash -ec 'export LD_PRELOAD="$TMPDIR/heap76.so"; exec "$PY" -uB ../chair/stress40.py' >stress40.log 2>&1
tail -14 stress40.log
