#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
for j in {1..100}; do if test -s fusion/width_merged/q889.resources.json; then break; fi; sleep 2;done
test -s fusion/width_merged/q889.resources.json
time python -uB validate.py both fusion/width_merged/q889.kmb receipts/fusion59 --threads 2 --draws 0 > qualify.log 2>&1 || { tail -18 qualify.log; exit 1; }
if ! test -s receipts/fusion59/official-0.json; then
  time python -uB validate.py both fusion/post_0_8/merged.kmb receipts/fusion61 --threads 2 --draws 0 > qualify61.log 2>&1 || { tail -16 qualify61.log; exit 1; }
  tail -4 qualify61.log
fi
tail -4 qualify.log
