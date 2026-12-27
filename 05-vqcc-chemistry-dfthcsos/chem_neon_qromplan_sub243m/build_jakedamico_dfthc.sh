#!/usr/bin/env bash
set -euo pipefail
SRC="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc"
BLD="$SRC/build/clang-release"
OUT="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/bin"
mkdir -p "$OUT"

# Check if static libs exist or obj files exist
ls -la "$BLD" || true
KM_INC="$SRC/vendor/qualtran/kickmix/src"
LIBS="$BLD/libvqkit.a $BLD/libkickmix.a"

for name in compile prove point_stage six_onebody_sa piggy_price; do
  echo "Building gen_dfthcsos_${name}..."
  clang++ -std=c++20 -O3 -march=native -fno-strict-aliasing -pthread \
    -I"$SRC" -I"$SRC/gen/dfthcsos" -I"$KM_INC" \
    "$SRC/gen/dfthcsos/${name}.cc" $LIBS -o "$OUT/gen_dfthcsos_${name}"
done
ls -lh "$OUT"/gen_dfthcsos_*
