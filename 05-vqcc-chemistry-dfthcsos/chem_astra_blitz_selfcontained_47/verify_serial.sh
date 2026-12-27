#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export RAYON_NUM_THREADS=2
# The Python verifier has no --threads switch. Run one salt at a time
# under two-CPU affinity, a 2.75 GiB address-space cap and a 256 MiB tmpfs.
ulimit -v 2883584
cpu="$("$VQ_PYTHON" -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')"
exec taskset -c "$cpu" bash fast_verify.sh "$@"
