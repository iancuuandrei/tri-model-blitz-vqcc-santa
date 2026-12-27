#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -o "$TMPDIR/paged_new.so" paged_new.cpp
# Only this Python process. Both Google files remain byte-for-byte unchanged.
exec env LD_PRELOAD="$TMPDIR/paged_new.so" "$PY" -uB "$@"
