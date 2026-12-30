#!/bin/bash
set -euo pipefail
ulimit -v 983040
case "$1" in (*[!a-zA-Z0-9_-]*|'') exit 1 ;; esac
cd "$(dirname "$0")"
base=$PWD
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$base" TMP="$base" TEMP="$base" XDG_CACHE_HOME="$base"
kit=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
/usr/bin/time -v "$kit" verify invsqrt "$1/output/invsqrt.kmb" --threads 1 --shots-per-x 1 >"$1.native.json" 2>"$1.time.log"
cat "$1.native.json"
grep 'Maximum resident' "$1.time.log"
