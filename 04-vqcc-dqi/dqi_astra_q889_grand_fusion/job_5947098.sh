#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
for j in {1..200}; do if test -f fusion/wires.json; then break; fi; if grep -q '^Traceback' fusion/generator.log; then tail -30 fusion/generator.log; exit 1;fi; sleep 4; done
test -s fusion/wires.json
free -h
time python -B -u validate.py smoke fusion/full.kmb receipts/raw --threads 1 > smoke.log 2>&1 || { tail -20 smoke.log; exit 1; }
tail -1 smoke.log
