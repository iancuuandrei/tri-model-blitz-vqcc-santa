#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
export OFFICIAL="${OFFICIAL:?pass the official data path}"
export PY="${PY:?pass the Linux Python executable}"
export TMPDIR="$root/tmp" KICKMIX_ENGINE_CACHE="$root/tmp/engine-cache" KICKMIX_ENGINE_VERIFIERS="$OFFICIAL/verifiers"
export PYTHONPATH="$OFFICIAL/kickmix:$OFFICIAL/verifiers:$root/vendor/scripts:$root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONNOUSERSITE=1 LC_ALL=C.UTF-8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=2 POLARS_MAX_THREADS=1 MALLOC_ARENA_MAX=2
mkdir -p tmp receipts jet
if [[ "${SCOPE_KIND:-build}" = official ]]; then high=2624M; max=3520M; else high=1580M; max=1840M; fi
export SCOPE_KIND="${SCOPE_KIND:-build}"
exec systemd-run --user --scope -q -p MemoryHigh=$high -p MemoryMax=$max -p MemorySwapMax=0 -p CPUQuota=200% taskset -c "${CPUS:-16,18}" bash -ec 'd="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"; echo "cgroup=$d"; echo "Maximum $(cat "$d/memory.max")"; trap '\''echo "Memory peak bytes $(cat "$d/memory.peak")"; cat "$d/memory.events"'\'' EXIT; "$@"' -- "$@"
