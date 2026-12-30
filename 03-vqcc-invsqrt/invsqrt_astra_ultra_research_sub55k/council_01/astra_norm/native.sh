#!/bin/bash
set -euo pipefail
ulimit -v 983040
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$base" TMP="$base" TEMP="$base" XDG_CACHE_HOME="$base" OMP_THREAD_LIMIT=1
case "$1" in (tmp*[!a-zA-Z0-9_-]*|'') exit 1 ;; esac
tag=${2:-core28}
[[ "$tag" == joint || "$tag" == core28 ]] || exit 1
kit=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
/usr/bin/time -v "$kit" verify invsqrt "$1/output/invsqrt.kmb" --threads 1 --shots-per-x 1 >${tag}.native.json 2>${tag}.time.log
cat ${tag}.native.json
grep 'Maximum resident' ${tag}.time.log
