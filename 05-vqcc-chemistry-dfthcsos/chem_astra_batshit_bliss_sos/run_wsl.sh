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
case "$1" in
verify)
    cp strict/fast_verify.sh ./ramcheck.sh
    exec /usr/bin/time -v bash ramcheck.sh admit.py "$2" ;;
emit)
    test -f fast_meet.so || g++ -std=c++20 -O3 -march=native -shared -fPIC neon/src/fast_meet.cc -o fast_meet.so
    exec "$VQ_PYTHON" -B -u generator.py "$2" "$3" "$4" ;;
control)
    "$VQ_PYTHON" -B -u strict/emit.py "$2" control strict/own strict/own-work/generic
    exec "$VQ_PYTHON" -B -u strict/negative.py control ;;
proof)
    shift
    exec "$VQ_PYTHON" -B -u independent.py "$@" ;;
plans)
    exec "$VQ_PYTHON" -B -u emit_fixed.py "$2" "$3" "$4" "$5" ;;
grid)
    exec "$VQ_PYTHON" -B -u gridscan.py ;;
esac
