#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
circuit=$("$PY" -B -c "import json;print(json.load(open('stack/lowering.json'))['selected'])")
test "$1" = official
    bash paged.sh validate.py official "$circuit" --threads 2

