#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build the allocation helpers and run the actual Google CLI in series.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY="$(realpath -s ../../../.venv/bin/python)" OFFICIAL="$(realpath ../../../data/official)" CPUS=28,30 PATH="$HOME/.cargo/bin:$PATH"
case "$1" in
 c) work=cmain; stem=e1dee6e5f47112a9 ;;
 b) work=candidate; stem=008850d0c956783f ;;
 *) exit 2 ;;
esac
test -s "$work/receipts/$stem/engine.json"
test ! -e "$work/officialpaged.log"
test ! -e "$work/receipts/$stem/official.json"
test ! -e "$work/receipts/$stem/official-0.json"
test ! -e "$work/receipts/$stem/official-0.partial"
test ! -e "$work/tmp/large_new36.so"
test ! -e "$work/tmp/large_heap36.so"
bash "chair/scope36$1.sh" official bash ../chair/large36.sh > "$work/officialpaged.log" 2>&1 || { tail -18 "$work/officialpaged.log"; exit 2; }
tail -10 "$work/officialpaged.log"
