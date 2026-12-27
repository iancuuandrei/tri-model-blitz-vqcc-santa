# SPDX-License-Identifier: Apache-2.0
# A transient WSL job can continue through a terminal disconnection.
set -euo pipefail
cd "$(dirname "$0")/clean"
source env.sh
export RAYON_NUM_THREADS=2 WIDTH=889 MKL_DYNAMIC=FALSE OMP_THREAD_LIMIT=1
scope="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
function report_end(){
    rc=$?
    echo "$rc" > receipts/emission.exit
    echo "cgroup peak $(cat "$scope/memory.peak") swap peak $(cat "$scope/memory.swap.peak")" >> receipts/build.log
}
trap report_end EXIT
echo "scope $scope limit $(cat "$scope/memory.max")" > receipts/build.log
test "$(cat "$scope/memory.max")" = 3724541952
python -uB jet_macros.py > receipts/jet.log 2>&1
python -uB stack/run.py >> receipts/build.log 2>&1
