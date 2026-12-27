#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
circuit=$("$PY" -B -c "import json;print(json.load(open('stack/lowering.json'))['selected'])")
if [[ ${1:-both} == both || ${1:-both} == official ]]; then
    bash paged.sh validate.py official "$circuit" --threads 2
fi
if [[ ${1:-both} == both || ${1:-both} == engine ]]; then
    "$PY" -uB validate.py engine "$circuit" --threads 2
fi
