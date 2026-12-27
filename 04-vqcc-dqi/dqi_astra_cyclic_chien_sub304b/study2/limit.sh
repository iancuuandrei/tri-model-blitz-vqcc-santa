# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export RAYON_NUM_THREADS=2 WIDTH=889 MKL_DYNAMIC=FALSE OMP_THREAD_LIMIT=1
cores="$(python -B -c 'import os; cpus=sorted(os.sched_getaffinity(0)); print(",".join(map(str,[6,29] if {6,29}<=set(cpus) else cpus[::max(1,len(cpus)//2)][:2])))')"
exec systemd-run --user -q --scope -p MemoryMax=3552M -p MemorySwapMax=0 taskset -c "$cores" bash -ec 'scope="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"; echo "scope $scope limit $(cat "$scope/memory.max")" >&2; test "$(cat "$scope/memory.max")" = 3724541952; trap '\''echo "cgroup peak $(cat "$scope/memory.peak") swap peak $(cat "$scope/memory.swap.peak")" >&2'\'' EXIT; "$@"' wrapped "$@"
