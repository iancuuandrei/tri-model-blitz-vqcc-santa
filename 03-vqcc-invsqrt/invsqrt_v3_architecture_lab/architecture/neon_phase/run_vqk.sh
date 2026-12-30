#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -v 983040
dir="/mnt/c/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_phase/cand_r0j8/output"
rm -f "$dir"/vqk_local.json*
/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk verify invsqrt "$dir/invsqrt.kmb" --threads 1 --shots-per-x 1 > "$dir/vqk_local.json"
cat "$dir/vqk_local.json"
