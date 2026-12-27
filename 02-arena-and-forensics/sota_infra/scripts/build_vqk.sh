#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc"
QUALTRAN="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran"
OFFICIAL="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official"
BIN_DIR="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin"
BUILD_DIR="$REPO/build/clang-release"
OBJ_DIR="$BUILD_DIR/obj"

mkdir -p "$BIN_DIR" "$REPO/vendor" "$OBJ_DIR/km" "$OBJ_DIR/kit" "$OBJ_DIR/bin"
rm -rf "$BUILD_DIR/CMakeFiles" "$BUILD_DIR/CMakeCache.txt"

# Symlink vendor/qualtran and data without duplicating gigabytes
[ -e "$REPO/vendor/qualtran" ] || ln -s "$QUALTRAN" "$REPO/vendor/qualtran"
[ -e "$REPO/data" ] || ln -s "$OFFICIAL" "$REPO/data"

KM="$REPO/vendor/qualtran/kickmix"
CXXFLAGS="-std=c++20 -O3 -march=native -fno-strict-aliasing -fPIC -pthread"
export CXXFLAGS REPO KM OBJ_DIR

echo "=== [1/4] Collecting kickmix & vqkit sources ==="
KM_SRCS=$(find "$KM/src" -name '*.cc' \
  ! -name '*.test.cc' ! -name '*.perf.cc' ! -name '*.pybind.cc' ! -name 'main.cc' | sort)
KIT_SRCS=$(ls "$REPO"/kit/*.cc | sort)

echo "kickmix TUs: $(echo "$KM_SRCS" | wc -l), vqkit TUs: $(echo "$KIT_SRCS" | wc -l)"

T0=$(date +%s)

echo "=== [2/4] Compiling kickmix + vqkit with clang++ -O3 -march=native (-j4) ==="
{
  for f in $KM_SRCS; do
    base=$(basename "$f" .cc)
    rel=$(echo "${f#$KM/src/}" | tr '/' '_')
    echo "KM|$f|$OBJ_DIR/km/${rel%.cc}.o"
  done
  for f in $KIT_SRCS; do
    base=$(basename "$f" .cc)
    echo "KIT|$f|$OBJ_DIR/kit/${base}.o"
  done
  echo "KIT|$REPO/tools/vqk.cc|$OBJ_DIR/bin/vqk.o"
  echo "KM|$KM/src/kickmix/main.cc|$OBJ_DIR/bin/kickmix_main.o"
  echo "KIT|$REPO/bench/wide.cc|$OBJ_DIR/bin/wide.o"
  echo "KIT|$REPO/bench/count.cc|$OBJ_DIR/bin/count.o"
} | xargs -P 4 -I{} bash -c '
  IFS="|" read -r kind src obj <<< "{}"
  if [ "$obj" -nt "$src" ]; then exit 0; fi
  if [ "$kind" = "KM" ]; then
    clang++ $CXXFLAGS -isystem "$KM/src" -I"$KM/src/kickmix" -c "$src" -o "$obj"
  else
    clang++ $CXXFLAGS -Wall -Wextra -Wno-unused-parameter -I"$REPO" -isystem "$KM/src" -c "$src" -o "$obj"
  fi
'

echo "=== [3/4] Archiving libkickmix.a & libvqkit.a ==="
ar rcs "$BUILD_DIR/libkickmix.a" "$OBJ_DIR"/km/*.o
ar rcs "$BUILD_DIR/libvqkit.a" "$OBJ_DIR"/kit/*.o

echo "=== [4/4] Linking vqk, kickmix, spinwide, spincount ==="
clang++ $CXXFLAGS "$OBJ_DIR/bin/vqk.o" "$BUILD_DIR/libvqkit.a" "$BUILD_DIR/libkickmix.a" -o "$BUILD_DIR/vqk" &
P1=$!
clang++ $CXXFLAGS "$OBJ_DIR/bin/kickmix_main.o" "$BUILD_DIR/libkickmix.a" -o "$BUILD_DIR/kickmix" &
P2=$!
clang++ $CXXFLAGS "$OBJ_DIR/bin/wide.o" "$BUILD_DIR/libkickmix.a" -o "$BUILD_DIR/spinwide" &
P3=$!
clang++ $CXXFLAGS "$OBJ_DIR/bin/count.o" "$BUILD_DIR/libvqkit.a" "$BUILD_DIR/libkickmix.a" -o "$BUILD_DIR/spincount" &
P4=$!
wait $P1 $P2 $P3 $P4

T1=$(date +%s)
echo "=== Built vqk + kit in $((T1 - T0))s ==="

ln -sf "$BUILD_DIR/vqk" "$BIN_DIR/vqk"
ln -sf "$BUILD_DIR/kickmix" "$BIN_DIR/kickmix"
ls -lh "$BUILD_DIR/vqk" "$BUILD_DIR/kickmix" "$BUILD_DIR/spinwide" "$BUILD_DIR/spincount" "$BUILD_DIR/libvqkit.a" "$BUILD_DIR/libkickmix.a"
