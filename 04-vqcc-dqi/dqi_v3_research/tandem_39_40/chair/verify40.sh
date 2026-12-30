#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=4,6
export PATH="$HOME/.cargo/bin:$PATH"
test -x "$PY" && test -f "$OFFICIAL/kickmix/kickmix.so"
cd candidate
test -s dqi.kmb && test -s receipts/resources55.json
case "$1" in
native|official)
    log="$1-40.log"
    test ! -e "$log"
    (
        date -Is
        bash run76.sh "$1" bash check76.sh "$1"
        date -Is
    ) >"$log" 2>&1
    tail -14 "$log"
    ;;
reconcile)
    test ! -e reconcile40.log
    bash run76.sh build bash reconcile76.sh >reconcile40.log 2>&1
    tail -18 reconcile40.log
    ;;
repro)
    cd ../repro
    test ! -e build40.log && test ! -e dqi.kmb
    bash rebuild76.sh >build40.log 2>&1
    cmp ../candidate/dqi.kmb dqi.kmb
    sha256sum ../candidate/dqi.kmb dqi.kmb >compare40.txt
    cat compare40.txt
    ;;
*) exit 2 ;;
esac
