#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=4,6
export PATH="$HOME/.cargo/bin:$PATH"
test -x "$PY" && test -f "$OFFICIAL/kickmix/kickmix.so"
command -v rustc
[[ "$1" = candidate || "$1" = repro ]]
cd "$1"
test ! -e build40.log && test ! -e stack/conf_build && test ! -e dqi.kmb
(
    date -Is
    bash run76.sh build "$PY" -uB inputs.py
    bash run76.sh build "$PY" -uB provision.py "$OFFICIAL"
    bash run76.sh build bash generate76.sh
    bash run76.sh lower bash lower76.sh
    if [[ "$1" = candidate ]]; then
        bash run76.sh build "$PY" -uB select76.py --measure
    else
        bash run76.sh build "$PY" -uB select76.py
    fi
    date -Is
) >build40.log 2>&1
tail -15 build40.log
