#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a fresh source-kit extraction. Requires the competition data folder,
# Python 3.13 (NumPy and Cirq) in 04-google-quantum-vqcc/.venv, and the engine
# installed by get_engine.py. Run get_engine.py once before going offline.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -f "$OUT/engine/local/kickmix_engine/_engine.abi3.so"
test -f "$VER"
test -x "$PY"
python -B costs.py
python -B prepare.py hybrid
python -B prepare.py early --early
python -B test_pair.py
python -B test_post.py | tee test_post.log
for name in hybrid early; do
    python -I -B "$name/run.py" > "$name/build.log" 2>&1
    if [ "$name" = hybrid ]; then
        python -B process_build.py hybrid
        python -B post.py hybrid --sweep
        python -B post.py hybrid --screen hybrid/full.kmb > hybrid/screen.log
    else
        python -B reuse.py early
        python -B sweep_early.py
    fi
    member=$(cat "$name/post_0_8.done")
    python -B post.py "$name" --ledger "$member" > "$name/peak.log"
    if [ "$name" = hybrid ]; then
        python -B validate.py both "$member" "receipts/$name" --threads 2
        python -B meter.py "$member" "receipts/$name/stages.json" 400 2
    else
        python -B validate.py both "$member" "receipts/$name" --threads 2 --draws 0
    fi
done
python -B compare.py --threads 2 --draws 1 --n 32
python -B cross_draw.py
python -B expected.py
python -B chart.py
python -B report.py
python -B bundle.py
python -B finalize.py
python -B bundle.py --evidence
