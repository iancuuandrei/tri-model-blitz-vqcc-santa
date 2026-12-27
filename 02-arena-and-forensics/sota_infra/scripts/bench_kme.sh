#!/usr/bin/env bash
set -euo pipefail

INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"
INVSQRT="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_sub40k_v2/circuits/invsqrt.kmb"
OFFICIAL="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official"
DQI_SAMPLE="$OFFICIAL/sample_submission/dqi.kmb"
DFTHC_SAMPLE="$OFFICIAL/sample_submission/dfthcsos"
KME="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine"

export KICKMIX_ENGINE_VERIFIERS="$OFFICIAL/verifiers"
export KICKMIX_ENGINE_CACHE="$INFRA/cache/kickmix-engine"
mkdir -p "$KICKMIX_ENGINE_CACHE"

echo "=== 1. kickmix-engine verify invsqrt (--shots-per-x 64, --threads 4, full 200.5M shots) ==="
/usr/bin/time -f "ELAPSED_INVSQRT_64: %es" "$KME" verify invsqrt "$INVSQRT" --shots-per-x 64 --threads 4 --timing

echo "=== 2. kickmix-engine verify dqi sample_submission (102,400 shots, --threads 4, cold) ==="
/usr/bin/time -f "ELAPSED_DQI_COLD: %es" "$KME" verify dqi "$DQI_SAMPLE" --threads 4 --timing

echo "=== 3. kickmix-engine verify dqi sample_submission (102,400 shots, --threads 4, warm cache) ==="
/usr/bin/time -f "ELAPSED_DQI_WARM: %es" "$KME" verify dqi "$DQI_SAMPLE" --threads 4 --timing

echo "=== 4. kickmix-engine verify dfthcsos sample_submission (--threads 4, cold then warm) ==="
/usr/bin/time -f "ELAPSED_CHEM_COLD: %es" "$KME" verify dfthcsos "$DFTHC_SAMPLE" --threads 4 --timing
/usr/bin/time -f "ELAPSED_CHEM_WARM: %es" "$KME" verify dfthcsos "$DFTHC_SAMPLE" --threads 4 --timing

echo "=== 5. qrom-plan --help ==="
"$INFRA/bin/qrom-plan" --help 2>&1 || true
