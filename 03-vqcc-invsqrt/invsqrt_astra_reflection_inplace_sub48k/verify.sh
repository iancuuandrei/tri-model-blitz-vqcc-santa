#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export QHDL_WORK="$PWD/qhdl" TMPDIR="$PWD" TMP="$PWD" TEMP="$PWD"
export QHDL_INVSQRT_REF_CACHE="$PWD/reference.npz"
export PYTHONPATH="$PWD/../../data/official/kickmix:$PWD/../../data/official/verifiers"
ulimit -v 2936012
py=../../.venv/bin/python
vqk=../../../00-alphaevolve-arena/sota_infra/bin/vqk
tools=../../../00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts
if [[ "${1:-}" != "salts-only" ]]; then
"$py" -B pack.py invsqrt.kmx | tee pack.log
"$vqk" verify invsqrt invsqrt.kmb --threads 2 --shots-per-x 1 | tee vqk.json
"$py" -B "$tools/qhdl_alloutcome.py" route_control.kmx invsqrt.kmx --rand-runs 1 --max-targets 4 --kmx-dir "$PWD/qhdl/kmx" --json > qhdl.json 2>qhdl.log
cat qhdl.log
fi
if [[ "${1:-}" == "official" || "${1:-}" == "salts-only" ]]; then
    ulimit -v 1000000
    "$py" -B salts.py | tee salts.log
fi
