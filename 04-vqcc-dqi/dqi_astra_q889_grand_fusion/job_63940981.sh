#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
taskset -c 6 python -B -u -c 'import test_arithmetic,structured; structured.audit()' > structured.log 2>&1 || { tail -18 structured.log; exit 1; }
tail -1 structured.log
