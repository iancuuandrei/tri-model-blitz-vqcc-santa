#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f official/pass2.json ]]; then
    echo "Receipt present"
    exit 0
fi
for p in $(pgrep -x python || true); do
    if grep -Fq "invsqrt_astra_reflection_inplace_sub48k/invsqrt.kmb" "/proc/$p/cmdline" 2>/dev/null; then
        echo "Verification already running as $p"
        exit 20
    fi
done
mkdir -p interrupted
if [[ -f official/cmd2.json ]]; then
    tag=$(date -u +%s)
    cp official/cmd2.json "interrupted/cmd2-$tag.json"
    cp salts.log "interrupted/salts-$tag.log"
fi
exec taskset -c 4,14 /bin/bash verify.sh salts-only
