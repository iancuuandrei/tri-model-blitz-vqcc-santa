#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
python -uB test_arithmetic.py > leaf.log 2>&1 || { tail -25 leaf.log; exit 1; }; cat leaf.log
