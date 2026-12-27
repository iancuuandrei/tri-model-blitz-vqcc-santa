#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a fresh copy under the same VQCC root to retain immutable receipts.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p .cache/torch/kernels
case "${1:-all}" in
  all)
    for part in prepare train code finish loaders verify neighbors control; do bash replay.sh "$part";done
    ;;
  prepare)
    "$GPU" -u seed.py
    "$GPU" -u build.py
    ;;
  train)
    "$GPU" -u positive.py
    ;;
  code)
    "$GPU" -u stable.py cone54.npz round54 --kind heavy --steps 86 --cg 38
    ;;
  finish)
    "$GPU" -u finalize.py round54 --quick
    ;;
  loaders)
    build/fastplan round54.npy heavy_plans --no-wires --engine 47 --group 6 --tries 1 >heavy_plans.json
    "$GPU" -u emit.py round54.npz h69 heavy_plans
    ;;
  verify)
    "$GPU" -u evaluate.py h69
    ;;
  neighbors)
    "$GPU" -u neighbors.py
    ;;
  control)
    build/fastplan exact_gauge.npy gauge1 --no-wires --engine 47 --group 6 --tries 1 >gauge1.json
    "$GPU" -u emit.py exact_gauge.npz signed_control gauge1
    "$GPU" -u qualify.py signed_control
    ;;
  *) echo "Unknown stage $1" >&2; exit 2 ;;
esac
