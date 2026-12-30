#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# R36: use source-local backing for very large arrays. The verifier is unchanged.
set -euo pipefail
test -z "$CUDA_VISIBLE_DEVICES"
test -z "${LD_PRELOAD:-}"
test "$SCOPE_KIND" = official
test "$TMPDIR" = "$PWD/tmp"
test ! -e "$TMPDIR/large_new36.so"
test ! -e "$TMPDIR/large_heap36.so"
sed 's/512ULL << 20/768ULL << 20/g' paged_new.cpp > "$TMPDIR/large_new36.cpp"
sed 's/64ULL<<20/768ULL<<20/g' arena76.cpp > "$TMPDIR/large_heap36.cpp"
test "$(grep -c 768ULL "$TMPDIR/large_new36.cpp")" = 1
test "$(grep -c 768ULL "$TMPDIR/large_heap36.cpp")" = 2
g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -DMAP_HEAP76 -DCLI76 -o "$TMPDIR/large_heap36.so" "$TMPDIR/large_heap36.cpp"
g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -o "$TMPDIR/large_new36.so" "$TMPDIR/large_new36.cpp"
exec "$PY" -uB ../chair/officialpaged.py official dqi.kmb --threads 2
