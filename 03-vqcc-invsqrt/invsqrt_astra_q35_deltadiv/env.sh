# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp"
base="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export VQCC_OFFICIAL="${VQCC_OFFICIAL:-$base/data/official}"
export S="${S:-$(realpath "$base/../00-alphaevolve-arena/research/sota_repos")}"
export T="${T:-$S/manwithacat-tools}"
export QHDL_WORK="$PWD/tmp/qd" QHDL_OUTPUTS="$PWD/analysis" QHDL_OFFICIAL_ROOT="$VQCC_OFFICIAL" QHDL_INVSQRT_REF_CACHE="$PWD/analysis/reference.npz"
export PATH="$base/.venv/bin:$PATH"
export PYTHONPATH="$VQCC_OFFICIAL/kickmix:$PWD/vendor:$VQCC_OFFICIAL/verifiers:$T/scripts"
mkdir -p tmp analysis
export PYTHONUNBUFFERED=1
