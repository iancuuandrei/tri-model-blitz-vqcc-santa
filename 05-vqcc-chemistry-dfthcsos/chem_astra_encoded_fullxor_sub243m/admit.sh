#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run under bash run.sh. Re-read all serialized KMBs before official admission.
set -euo pipefail
name=$1; factor=$2; shift 2
P=${VQ_PYTHON:-$HOME/opus55_venv/bin/python}
"$P" -u emit.py "$factor" "$name" "$@" > "$name.emit.log"
"$P" -u negative.py "$name" > "$name.negative.log"
bash fast_verify.sh qualify.py "$name" > "$name.verify.log"
"$P" -u qhdl_screen.py "$name" > "$name.qhdl.log"
