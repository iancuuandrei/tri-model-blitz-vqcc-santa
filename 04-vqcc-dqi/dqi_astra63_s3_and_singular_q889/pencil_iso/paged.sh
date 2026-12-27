#!/bin/bash
# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
g++ -std=c++17 -O2 -Wall -fPIC -shared -pthread -o "$TMPDIR/paged_new.so" paged_new.cpp
# Only this verification process tree. Both Google files remain unchanged.
exec env LD_PRELOAD="$TMPDIR/paged_new.so" "$PY" -uB "$@"
