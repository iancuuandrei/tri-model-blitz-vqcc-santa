#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run only from a new candidate directory under run76.sh official.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
test "$SCOPE_KIND" = official
g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -DMAP_HEAP76 -DCLI76 -o "$TMPDIR/cli256.so" ../chair/cli256.cpp
if test ! -f "$TMPDIR/paged_new.so";then
    g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -o "$TMPDIR/paged_new.so" paged_new.cpp
fi
exec "$PY" -uB ../chair/official36.py official dqi.kmb --threads 2
