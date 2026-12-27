#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=$1
"$VQ_PYTHON" -u negative.py "$d" > "$d.negative.log" 2>&1
kickmix-engine verify dfthcsos "$PWD/$d" --threads 1 --timing > "$d.engine.log" 2>&1
bash fast_verify.sh qualify.py "$d" > "$d.verify.log" 2>&1
tail -5 "$d.verify.log"
