#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" QHDL_WORK="$PWD/tmp/qhdl" QHDL_INVSQRT_REF_CACHE="$PWD/tmp/reference.npz"
ulimit -v 2883584
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
arena="$(dirname "$prj")/00-alphaevolve-arena"
export PYTHONPATH="$prj/data/official/kickmix"
py="$prj/.venv/bin/python"
export QHDL_SCRIPTS="$arena/research/sota_repos/manwithacat-tools/scripts"
f="${1:-final35}"
mkdir -p tmp
"$py" -B "$QHDL_SCRIPTS/qhdl_alloutcome.py" "$f/parent.kmx" "$f/invsqrt.kmx" --json > "$f/alloutcome.json" 2> "$f/qhdl.log"
"$py" -B -c "import json; d=json.load(open('$f/alloutcome.json'));print(d['verdict'], d['n_rows']);assert d['n_rows']==3133452 and d['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not d['targets_skipped'] and not d['uncovered_targets']"
"$py" -B branches.py "$f/invsqrt.kmx"