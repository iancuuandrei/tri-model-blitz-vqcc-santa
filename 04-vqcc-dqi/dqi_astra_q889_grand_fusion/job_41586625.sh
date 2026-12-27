#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
for j in {1..120}; do if test -s receipts/measured/engine-0.json; then break; fi; sleep 3; done
test -s receipts/measured/engine-0.json
if grep -q '"value_errors": 0,' receipts/measured/engine-0.json && grep -q '"phase_errors": 0,' receipts/measured/engine-0.json; then
   time python -B -u validate.py official fusion/width_final/q889.kmb receipts/measured --threads 2 --draws 0 > check_second.log 2>&1 || { tail -16 check_second.log; exit 1; }
else
   time python -B -u validate.py official fusion/width_merged/q889.kmb receipts/fusion59 --threads 2 --draws 1 > check_second.log 2>&1 || { tail -16 check_second.log; exit 1; }
fi
tail -3 check_second.log
