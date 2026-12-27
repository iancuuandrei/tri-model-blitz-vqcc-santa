#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
python -c 'from build import build,words; words("guarded.npz"); build()'
export VQ_E38_PEEL=1 VQ_E38_BUDGET=17 VQ_E38_ANCHORS=3
for sz in 27 23 30 18; do
  dir=initial38_$sz
  VQ_E38_EARLY=$sz build/plan words.npy "$dir" --no-wires --qubits 127 --engine 38 --k 0,1,5,7,11 > "$dir.json" 2> "$dir.log"
  cat "$dir.log"
done
