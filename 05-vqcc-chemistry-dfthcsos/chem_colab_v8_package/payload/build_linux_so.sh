#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
for src in *.cpp; do
    name=$(basename "$src" .cpp)
    if [[ "$name" == bank_solver82 ]]; then name=bank_solver82_v2; fi
    echo "Building $name.so"
    g++ -std=c++20 -O3 -march=native -shared -fPIC -pthread --param ggc-min-expand=25 --param ggc-min-heapsize=16384 "$src" -o "$name.so.tmp"
    mv "$name.so.tmp" "$name.so"
done
