#!/bin/bash
# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
circuit=dqi.kmb
if [[ ${1:-both} == both || ${1:-both} == official ]]; then
    bash paged.sh validate.py official "$circuit" --threads 2
fi
if [[ ${1:-both} == both || ${1:-both} == engine ]]; then
    "$PY" -uB replay11.py "$circuit" receipts
    "$PY" -uB validate.py engine "$circuit" --threads 2
fi
