#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PROJECT="${PROJECT:-$(cd ../.. && pwd)}"
export VQ_PYTHON="${VQ_PYTHON:-$PROJECT/.venv/bin/python}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TEMP="$PWD" TMPDIR="$PWD" TMP="$PWD" HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache"
export PYTHONPATH="$PROJECT/data/official/verifiers:$PROJECT/data/official/kickmix"
ulimit -v 2936012
taskset -pc "${FE76_CPUS:-10,11}" $$ >/dev/null
if [[ "$1" == admit ]];then
    shift
    cp strict/fast_verify.sh ramcheck.sh
    exec /usr/bin/time -v bash ramcheck.sh admit.py "$@"
fi
if [[ "$1" == compile ]];then
    shift
    if [[ ! -e fast_meet.so || fast_meet.cc -nt fast_meet.so ]];then
        g++ -std=c++20 -O3 -march=native -shared -fPIC fast_meet.cc -o fast_meet.so
    fi
    "$VQ_PYTHON" -B make_emitter.py
    exec "$VQ_PYTHON" -B -u compile10.py "$@"
fi
exec "$VQ_PYTHON" -B -u "$@"

