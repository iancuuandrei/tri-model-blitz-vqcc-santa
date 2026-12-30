# R36 DQI research. Modified #76 source, see NOTICE.
#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only scopes, with anonymous file-backed storage for large C++ vectors.
set -euo pipefail
cd "$(dirname "$0")/../cmain"
export PY="$(realpath -s "$PY")"
export OFFICIAL="$(realpath "$OFFICIAL")"
export SCAN55=Full WIDTH=889 DQI_BASE=0 DQI_TRACE=1 MODE_SCAN=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONNOUSERSITE=1 LC_ALL=C.UTF-8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=2 POLARS_MAX_THREADS=1 MALLOC_ARENA_MAX=2
export TMPDIR="$PWD/tmp" KICKMIX_ENGINE_CACHE="$PWD/tmp/engine-cache" KICKMIX_ENGINE_VERIFIERS="$OFFICIAL/verifiers"
export PYTHONPATH="$OFFICIAL/kickmix:$OFFICIAL/verifiers:$PWD/vendor/scripts:$PWD"
mkdir -p tmp receipts jet stack/local
if [[ "$1" == native ]];then
    high=944M; max=1024M
elif [[ "$1" == official ]];then
    high=2944M; max=3072M
else
    exit 2
fi
export SCOPE_KIND="$1"
shift
exec systemd-run --user --scope -q -p MemoryHigh=$high -p MemoryMax=$max -p MemorySwapMax=0 -p CPUQuota=200% taskset -c "$CPUS" bash -ec 'd="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"; echo "cgroup=$d"; echo "Maximum $(cat "$d/memory.max")"; trap '\''echo "Memory peak bytes $(cat "$d/memory.peak")"; cat "$d/memory.events"'\'' EXIT; test -z "$CUDA_VISIBLE_DEVICES"; /usr/bin/time -f "Elapsed %e seconds, max RSS %M KiB" "$@"' -- "$@"
