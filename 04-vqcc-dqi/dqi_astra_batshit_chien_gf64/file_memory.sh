# SPDX-License-Identifier: Apache-2.0
# Run only under limit.sh. Keep all temporary mappings on the named project drive.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp/large
lib=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
test -f "$lib"
cc -std=c11 -O2 -Wall -Wextra -fPIC -shared extent.c -o tmp/extent.so "$lib"
ulimit -c 0
export WORKSPACE_PAGING_DIRECTORY="${WORKSPACE_PAGING_DIRECTORY:-$PWD/tmp/large}"
export MALLOC_CONF='narenas:1,oversize_threshold:0,retain:false,dirty_decay_ms:0,muzzy_decay_ms:0,background_thread:false'
export LD_PRELOAD="$lib:$PWD/tmp/extent.so"
exec "$@"
