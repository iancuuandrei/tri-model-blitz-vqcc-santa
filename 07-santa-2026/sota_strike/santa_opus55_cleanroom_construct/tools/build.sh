#!/usr/bin/env bash
# Build our engines into ./bin (run inside WSL). Vendor sources (Apache-2.0) are read in place and never modified.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor
B="$ROOT/bin"; mkdir -p "$B"
what="${1:-cool}"
if [ "$what" = "cool" ] || [ "$what" = "all" ]; then
  g++ -std=c++20 -O3 -march=native -pthread -w -I"$V/slow_cooling" -I"$ROOT/src" -o "$B/cool" "$ROOT/src/cool.cpp" 2>&1 | head -30
fi
if [ "$what" = "construct" ] || [ "$what" = "all" ]; then
  g++ -std=c++20 -O3 -march=native -pthread -Wall -Wno-misleading-indentation -I"$ROOT/src" -o "$B/construct" "$ROOT/src/construct.cpp" 2>&1 | head -30
fi
if [ "$what" = "xcone" ] || [ "$what" = "all" ]; then
  g++ -std=c++20 -O3 -march=native -Wall -Wno-misleading-indentation -I"$ROOT/src" -o "$B/xcone" "$ROOT/src/xcone.cpp" 2>&1 | head -30
fi
if [ "$what" = "rtest" ]; then
  g++ -std=c++20 -O2 -march=native -Wall -I"$ROOT/src" -o "$B/rtest" "$ROOT/src/rtest.cpp" 2>&1 | head -30
fi
ls -la "$B"
