#!/bin/bash
set -euo pipefail
ulimit -v 983040
cd "$(dirname "$0")"
case "$1" in (*[!a-zA-Z0-9_-]*|'') exit 1 ;; esac
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" TMP="$PWD" TEMP="$PWD" XDG_CACHE_HOME="$PWD"
export VQCC_BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
/usr/bin/time -v bash "./$1/check.sh" >"$1.roundtrip.log" 2>"$1.roundtrip.time.log"
head -n 2 "$1.roundtrip.log"
grep 'Maximum resident' "$1.roundtrip.time.log"
