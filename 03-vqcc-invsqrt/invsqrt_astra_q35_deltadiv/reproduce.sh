#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Invoke from a fresh extraction. All generated files go below this directory.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
if [ -z "${PINNED_DELTA_BUILD:-}" ]; then
    cpus=$(python -BS -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')
    export PINNED_DELTA_BUILD=1
    exec taskset -c "$cpus" bash "$PWD/reproduce.sh" "$@"
fi
mkdir -p tmp analysis
test -e "$VQCC_OFFICIAL/kickmix/kickmix.so"
test -e "$VQCC_OFFICIAL/verifiers/invsqrt/verify_submission_invsqrt.py"
test -f "$T/scripts/qhdl_alloutcome.py"
python -B generator.py --folder output > analysis/build.log
python -B generator.py --folder rebuild > analysis/rebuild.log
for m in 6 5; do
    cmp "output/m$m/invsqrt.kmb" "rebuild/m$m/invsqrt.kmb"
    cmp "output/m$m/invsqrt.kmx" "rebuild/m$m/invsqrt.kmx"
    sha256sum "output/m$m/invsqrt.kmb" "rebuild/m$m/invsqrt.kmb"
done | tee analysis/rebuild.sha256
python -B validate.py output 6 5
python -B branches.py output/m6/invsqrt.kmx output/m5/invsqrt.kmx
for m in 6 5; do
    python -B "$T/scripts/qhdl_alloutcome.py" "output/m$m/parent.kmx" "output/m$m/invsqrt.kmx" \
      --json --max-targets 10000 > "output/m$m/alloutcome.json" 2> "output/m$m/alloutcome.log"
done
if [[ " $* " == *" --refit "* ]]; then
    for m in 6 5; do
        python -B screen.py "$m" 3 2 1 .75
        python -B lpwords.py "analysis/words${m}32_1.npz"
    done
fi
if [[ " $* " == *" --audit "* ]]; then
    python -IB audit.py
    python -IB audit.py 'measure-out --out polish/{m}/invsqrt.kmb'
    python -B polish.py --compile
    python -B validate.py polish_text 6 5
    python -B branches.py polish_text/m6/invsqrt.kmx polish_text/m5/invsqrt.kmx
fi
if [[ " $* " == *" --official "* ]]; then
    python -B certify.py --m 6 5 --workers 3 | tee analysis/certify.log
fi
