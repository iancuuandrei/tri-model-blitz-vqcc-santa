#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
if test -x "$HOME/opus55_venv/bin/python"; then export VQ_PYTHON="$HOME/opus55_venv/bin/python"; fi
source env.sh
ulimit -v 2936012
echo "$VQ_PYTHON"
"$VQ_PYTHON" -u trygroup.py > trygroup.log 2>&1 || { tail trygroup.log;exit 1; }
tail trygroup.log
