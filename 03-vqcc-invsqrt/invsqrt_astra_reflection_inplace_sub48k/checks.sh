#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD" OMP_NUM_THREADS=1
ulimit -v 950000
vqk=../../../00-alphaevolve-arena/sota_infra/bin/vqk
for stem in lowtof front46 front48; do
    nice -n 12 "$vqk" verify invsqrt "$stem.kmb" --threads 2 --shots-per-x 1 | tee "$stem"_vqk.json
done
