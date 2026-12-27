#!/bin/bash
# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
circuit=dqi.kmb
if [[ ${1:-both} == both || ${1:-both} == official ]]; then
    bash paged.sh "$PWD/validate.py" official "$circuit" --threads 2
fi
if [[ ${1:-both} == both || ${1:-both} == engine ]]; then
    here="$PWD"
    "$PY" -uB "$here/replay11.py" "$circuit" receipts
    cd /
    cd "$here"
    "$PY" -uB "$here/validate.py" engine "$circuit" --threads 2
fi
