#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp"
unset PYTHONPATH PYTHONHOME || true
ulimit -v 740000
py="$(realpath ../..)/.venv/bin/python"
"$py" -B -I - <<'PY'
from pathlib import Path
from zipfile import ZipFile
dest=Path("linux_clean")
assert not dest.exists()
with ZipFile("source.zip") as z:
    assert not z.testzip()
    z.extractall(dest)
PY
sha256sum source.zip
cd linux_clean
"$py" -B rebuild.py manifest
"$py" -B verify_logic.py
"$py" -B build.py --folder output
"$py" -B ledger.py output
"$py" -B rebuild.py
for file in invsqrt.kmb invsqrt.kmx parent.kmx stages.json
do
    cmp "output/$file" "../src/output/$file"
    sha256sum "output/$file"
done
printf 'PASS\n'
