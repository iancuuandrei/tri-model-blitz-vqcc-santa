#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Execute from a NEW extraction so that no source or earlier proof is overwritten.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
ulimit -v 11010048
if [[ -e fusion ]]; then
    echo "This copy already contains an emission. Extract source.zip in a fresh directory." >&2
    exit 1
fi
# All subprocesses inherit the CPU affinity and the numerical thread caps.
cores="$(python -B -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')"
taskset -cp "$cores" $$ >/dev/null
python -B get_engine.py
python -B prepare.py fusion --early
python -B bootstrap.py fusion
python -uB fusion/run.py > fusion/generator.log 2>&1
python -B test_arithmetic.py
python -B test_pair.py
python -B -c 'import test_arithmetic,structured;structured.audit()'
python -B hoist6.py
python -B compile_macros.py
python -B test_post.py
python -uB lower.py fusion > lower.log 2>&1
python -B specialize.py merged 889 895
python -B specialize.py final 889
python -B validate.py smoke fusion/width_merged/q895.kmb receipts/wide --threads 2
python -B validate.py both fusion/width_merged/q889.kmb receipts/fusion59 --threads 2 --draws 0
python -B validate.py sweep fusion/width_final/q889.kmb receipts/measured --threads 2 --strict-default
python -B width_study.py
python -B pick.py --verify-if-needed
python -B results.py
python -B bundle.py --evidence
