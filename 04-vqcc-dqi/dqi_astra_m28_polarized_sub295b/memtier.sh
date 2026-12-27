#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standard memkind tiers. Only very large requests use workspace disk space.
set -euo pipefail
lib="${MEMTIER_LIB_DIR:-$PWD/tmp/deps/extract/usr/lib/x86_64-linux-gnu}"
mkdir -p tmp/scratch
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MEMKIND_MEM_TIERS="KIND:DRAM,RATIO:1;KIND:FS_DAX,PATH:$PWD/tmp/scratch,RATIO:1;POLICY:DYNAMIC_THRESHOLD"
export MEMKIND_MEM_THRESHOLDS="INIT_VAL:1700000000,MIN_VAL:1600000000,MAX_VAL:1800000000"
exec env LD_PRELOAD="$lib/libmemtier.so.0" "$@"
