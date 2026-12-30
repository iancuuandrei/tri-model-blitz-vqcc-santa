#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH="$HOME/.cargo/bin:$PATH"
export PY="$(realpath -s "$PY")" OFFICIAL="$(realpath "$OFFICIAL")" CPUS="${CPUS:-28,30}"
test -f "$OFFICIAL/kickmix/kickmix.so"
test ! -e dqi.kmb
test ! -e stack/full.kmb
test ! -d stack/conf_build
mkdir -p tmp
bash run76.sh build "$PY" -uB inputs.py
bash run76.sh build "$PY" -uB provision.py "$OFFICIAL"
bash run76.sh build bash generate76.sh
bash run76.sh lower bash lower76.sh
bash run76.sh build "$PY" -uB select76.py --measure
