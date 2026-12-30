#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Explicitly invoked, sequential local runs of the unmodified competition script.
set -euo pipefail
cd "$(dirname "$0")"
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export PYTHONPATH="$prj/data/official/kickmix"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -v 3145728
py="$prj/.venv/bin/python"
official="$prj/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
echo "ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a  $official" | sha256sum --check
sha256sum --check expected.sha256
for i in 1 2 3; do
    salt=$("$py" -B -c 'import secrets;print(secrets.token_hex(24))')
    printf '%s\n' "$salt" > "output/salt-$i.txt"
    "$py" -B "$official" output/invsqrt.kmb --n-p 10 --shots-per-x 64 --max-workers 2 --salt "$salt" | tee "output/official-$i.log"
done
