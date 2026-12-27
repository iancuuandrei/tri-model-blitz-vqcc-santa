#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export RAYON_NUM_THREADS=2
ulimit -v 2883584
d=$1
"$VQ_PYTHON" -u emit.py "$2/factor.npz" "$d" "$2" "$3" > "$d.emit.log" 2>&1
"$VQ_PYTHON" -u dump_kmb.py "$d"
bash verify_serial.sh qualify.py "$d" > "$d.verify.log" 2>&1
"$VQ_PYTHON" -u verify_all.py "$d" > "$d.negative.log" 2>&1
tail -n 10 "$d.verify.log"
tail -n 2 "$d.negative.log"
