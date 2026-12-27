#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export MALLOC_CONF=narenas:1,oversize_threshold:0,retain:false,dirty_decay_ms:0,muzzy_decay_ms:0,background_thread:false
test "$(findmnt -n -o FSTYPE -T /var/tmp)" = ext4
# This Ubuntu virtual disk is on D:. The OS creates no directory entries.
export DQI_EXTENTS=/var/tmp
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libjemalloc.so.2:$PWD/tmp/extent.so"
exec "$@"
