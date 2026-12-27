#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -Sv 983040
ulimit -Hv 983040
export TMPDIR="$PWD" TEMP="$PWD" TMP="$PWD"
py=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
for f in "$@"; do
 /usr/bin/time -v -o "$f/proof_time.txt" "$py" -B -u proof70.py "$f" > "$f/proof.log" 2>&1 || { tail -20 "$f/proof.log"; exit 1; }
 tail -1 "$f/proof.log"
done

