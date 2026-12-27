#!/usr/bin/env bash
# Build all engines into ./bin (run inside WSL). Vendor sources are read from the zikuanqi repo (Apache-2.0), never modified.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor
B="$ROOT/bin"
mkdir -p "$B"
g++ -std=c++20 -O3 -march=native -Wall -Wno-misleading-indentation -o "$B/xcone" "$ROOT/src/xcone.cpp" 2>&1 | head -20
if [ "${1:-}" = "all" ]; then
  g++ -O3 -march=native -std=c++20 -o "$B/triwalk" "$V/triwalk/triwalk.cpp" 2>&1 | head -5
  g++ -O3 -march=native -std=c++20 -pthread -o "$B/hyperwalk" "$V/hyperwalk/hyperwalk.cpp" 2>&1 | head -5
  (cd "$V/slow_cooling" && g++ -O3 -march=native -std=c++20 -pthread gcg.cpp -o "$B/anneal" 2>&1 | head -5)
fi
ls -la "$B"
