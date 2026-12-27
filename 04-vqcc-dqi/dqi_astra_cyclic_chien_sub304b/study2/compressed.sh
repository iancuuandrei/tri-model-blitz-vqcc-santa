# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp
lib=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
test -f "$lib"
cc -std=c11 -O2 -Wall -Wextra -msse4.2 -fPIC -shared compressed.c -o tmp/compressed.so -pthread "$lib" -l:libzstd.so.1
ulimit -c 0
export MALLOC_CONF='narenas:1,oversize_threshold:0,retain:false,dirty_decay_ms:0,muzzy_decay_ms:0,background_thread:false'
export LD_PRELOAD="$lib:$PWD/tmp/compressed.so"
exec "$@"
