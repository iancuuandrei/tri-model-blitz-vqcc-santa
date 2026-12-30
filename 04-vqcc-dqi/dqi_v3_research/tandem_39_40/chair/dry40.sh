#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=4
[[ "$1" =~ ^check[0-9]+$ ]]
cd "tmp/$1"
test -x "$PY" && test -f "$OFFICIAL/kickmix/kickmix.so"
test ! -e ledger40.log && test ! -e stack/conf_build
mkdir -p tmp
(
    bash run76.sh build "$PY" -uB inputs.py
    bash run76.sh build "$PY" -uB provision.py "$OFFICIAL"
    bash run76.sh build bash -ec '
        g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -o "$TMPDIR/dry.so" arena76.cpp
        export LD_PRELOAD="$TMPDIR/dry.so"
        "$PY" -uB "$PWD/stack/code/component.py" --src "$PWD/stack/conf_build" --official "$OFFICIAL" --out "$PWD/stack" fullnp
    '
    test -s stack/summary40.json && test ! -e stack/full.kmb && test ! -e dqi.kmb
) >ledger40.log 2>&1
tail -15 ledger40.log
