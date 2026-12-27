# SPDX-License-Identifier: Apache-2.0
# Run only from this experiment's folder under the source tree.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
ulimit -v 11010048
cores="$(python -B -c 'import os; a=sorted(os.sched_getaffinity(0)); print(",".join(map(str,[12,16,24] if {12,16,24}<=set(a) else a[:3])))')"
taskset -cp "$cores" $$ >/dev/null
export WIDTH=889
export MKL_DYNAMIC=FALSE OMP_THREAD_LIMIT=1
exec "$@"
