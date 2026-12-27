# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" QHDL_WORK="$PWD/tmp/qhdl" QHDL_INVSQRT_REF_CACHE="$PWD/tmp/reference.npz"
ulimit -v 3840000
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
arena="$(dirname "$prj")/00-alphaevolve-arena"
export PYTHONPATH="$prj/data/official/kickmix"
py="$prj/.venv/bin/python"
export QHDL_SCRIPTS="$arena/research/sota_repos/manwithacat-tools/scripts"
allowed=$("$py" -B -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')
taskset -cp "$allowed" $$ >/dev/null
