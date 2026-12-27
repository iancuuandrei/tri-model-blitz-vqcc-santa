#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD"
ulimit -v 950000
vqk=../../../00-alphaevolve-arena/sota_infra/bin/vqk
nice -n 12 "$vqk" verify invsqrt q36.kmb --threads 2 --shots-per-x 1 | tee q36_vqk.json
