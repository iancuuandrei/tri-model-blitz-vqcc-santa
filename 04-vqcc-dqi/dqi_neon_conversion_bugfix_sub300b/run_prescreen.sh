#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=2
export KICKMIX_ENGINE_VERIFIERS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers
export KICKMIX_ENGINE_CACHE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/kickmix-engine

ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_conversion_bugfix_sub300b
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
ENG=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine
KMB="${1:-$ROOT/build/local/out.kmb}"
OUT="${2:-$ROOT/receipts}"
mkdir -p "$OUT"

echo "=== STEP 1: Replay all 5 historical failing inputs from qv2_failure_census.json ==="
taskset -c 0-2 "$PY" -uB "$ROOT/verify_5_failures.py" "$KMB" "$OUT/replay_5_failures.json"

echo "=== STEP 2: 5-salt (512,000 shots) kickmix-engine v0.6.0 prescreen ==="
for S in "" "neon-proof-A" "neon-proof-B" "neon-proof-C" "neon-proof-D"; do
  TAG="${S:-default}"
  echo "--- kickmix-engine salt='$S' ($TAG) ---"
  taskset -c 0-2 "$ENG" dqi "$KMB" --threads 2 --self-check 2 --salt "$S" --json "$OUT/engine_${TAG}.json"
done
echo "=== ALL 5 ENGINE SALTS COMPLETE ==="
