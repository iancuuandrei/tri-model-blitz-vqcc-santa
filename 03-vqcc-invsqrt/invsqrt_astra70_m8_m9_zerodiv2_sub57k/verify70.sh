#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -Sv 983040
ulimit -Hv 983040
export TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD"
bin=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk
dest=$1
[[ "$dest" =~ ^[a-z0-9_]+$ ]] || exit 3
sha256sum "$bin" "$dest/invsqrt.kmb" > "$dest/verify_hashes.txt"
printf 'RLIMIT_AS_KiB=%s\n' "$(ulimit -v)" > "$dest/verify_env.txt"
/usr/bin/time -v -o "$dest/verify_time.txt" "$bin" verify invsqrt "$dest/invsqrt.kmb" --threads 2 --n-p 10 --shots-per-x 1 --repro-out "$dest/repro.json" > "$dest/vqk.json" 2> "$dest/vqk.stderr"
cat "$dest/vqk.json"
