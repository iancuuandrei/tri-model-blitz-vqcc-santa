#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
cd "$(dirname "$0")"
if [ "$1" != "--scoped" ]; then exec bash scope.sh bash rebuild.sh --scoped "$@"; fi
shift
test -x "$PY"
test -f "$VER"
test ! -e fusion || { echo "Use a fresh extraction. The existing build is preserved."; exit 1; }
export WIDTH=889
python -B prepare.py fusion --early
python -B bootstrap.py fusion
python -uB fusion/run.py 2>&1 | tee fusion/generator.log
g++ -std=c++17 -O3 -march=native -shared -fPIC -o scan.so scan.cpp
python -uB lower_exact.py | tee lowering.log
python -uB measure.py
python -B -c 'import json; assert json.load(open("dqi.resources.json"))["sha256"]=="cdc30ab7e47925db90437e71b0705589b3328ee0709efa940d22f1f35c693b3f"'
if [ "$1" = "--compile-only" ]; then exit 0; fi
python -B test_arithmetic.py
python -B check_phase.py
python -B -c "import test_arithmetic,structured;structured.audit()"
python -B hoist6.py
python -B validate.py both dqi.kmb receipts/candidate --count 6 --threads 3 | tee qualify.log
python -B orbits.py | tee orbits.log
python -B singular.py
python -B report.py
