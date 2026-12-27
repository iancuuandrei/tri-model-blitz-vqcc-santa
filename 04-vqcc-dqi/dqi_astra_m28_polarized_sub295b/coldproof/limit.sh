#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
mkdir -p tmp receipts
if [[ "${1:-}" != --inside ]]; then
    exec systemd-run --user --scope -p MemoryMax=3456M -p MemoryHigh=3328M -p MemorySwapMax=3G -p CPUQuota=200% bash "$PWD/limit.sh" --inside "$@"
fi
shift
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
test "$(cat "$cg/memory.max")" = 3623878656
export VQCC_OFFICIAL="${VQCC_OFFICIAL:-$(realpath ../../data/official)}"
export PATH="${VQCC_VENV:-$(realpath ../../.venv)}/bin:$PATH"
export HOME="$PWD" XDG_CACHE_HOME="$PWD/tmp" TMPDIR="$PWD/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONHASHSEED=0 WIDTH=889
export PYTHONPATH="$VQCC_OFFICIAL/kickmix:$VQCC_OFFICIAL/verifiers:$PWD/vendor/manwithacat-tools/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2 LC_ALL=C.UTF-8
export KICKMIX_ENGINE_CACHE="$PWD/tmp/engine-cache" KICKMIX_ENGINE_VERIFIERS="$VQCC_OFFICIAL/verifiers"
export QHDL_WORK="$PWD/tmp" QHDL_OUTPUTS="$PWD/receipts" QHDL_OFFICIAL_ROOT="$VQCC_OFFICIAL"
cores="$(python -B -c 'import os; a=sorted(os.sched_getaffinity(0));print(",".join(map(str, [8,19] if {8,19}<=set(a) else a[:2])))')"
taskset -cp "$cores" $$ >/dev/null
echo "cpu=$cores memory.max=$(cat "$cg/memory.max")"
trap 'echo "memory.peak=$(cat "$cg/memory.peak")"; echo "swap.peak=$(cat "$cg/memory.swap.peak")"; cat "$cg/memory.events"' EXIT
"$@"
