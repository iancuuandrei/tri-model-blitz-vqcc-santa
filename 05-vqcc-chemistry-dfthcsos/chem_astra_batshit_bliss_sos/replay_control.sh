#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PROJECT="$(cd ../.. && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -v 2936012
g++ -std=c++20 -O3 -march=native -shared -fPIC neon/src/fast_meet.cc -o fast_meet.so
cd strict
sed '/^  g++ .*erase.cc/d' rebuild.sh > local-rebuild.sh
bash local-rebuild.sh strict
