#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
taskset -cp 6 $$ >/dev/null
python -B -u test_pair.py > pair.log 2>&1 || { tail -14 pair.log; exit 1; }
time python -B -u validate.py smoke fusion/width_merged/q895.kmb receipts/wide --threads 1 > wide.log 2>&1 || { tail -14 wide.log; exit 1; }
tail -1 wide.log
