#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
python -uB compile_macros.py > macros.log 2>&1 || { tail -25 macros.log; exit 1; }; tail -1 macros.log
