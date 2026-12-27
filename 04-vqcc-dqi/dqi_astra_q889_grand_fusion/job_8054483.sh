#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
for j in {1..120}; do if test -s receipts/wide/smoke.json; then break; fi; sleep 2; done
test -s receipts/wide/smoke.json
time python -uB validate.py sweep fusion/width_final/q889.kmb receipts/measured --threads 1 --strict-default > measure_sweep.log 2>&1 || { tail -16 measure_sweep.log; exit 1; }
tail -3 measure_sweep.log
