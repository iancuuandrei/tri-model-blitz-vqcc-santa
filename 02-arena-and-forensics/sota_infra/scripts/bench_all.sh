#!/usr/bin/env bash
set -euo pipefail

INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"
VQK="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/build/clang-release/vqk"
INVSQRT="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_sub40k_v2/circuits/invsqrt.kmb"
OFFICIAL="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official"
DQI_SAMPLE="$OFFICIAL/sample_submission/dqi.kmb"
KME="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine"
VQCC_PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
TOOLS_REPO="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools"

export KICKMIX_ENGINE_VERIFIERS="$OFFICIAL/verifiers"
export KICKMIX_ENGINE_CACHE="$INFRA/cache/kickmix-engine"
export QHDL_OFFICIAL_ROOT="$OFFICIAL"
export QHDL_WORK="$INFRA/work/qhdl"
mkdir -p "$KICKMIX_ENGINE_CACHE" "$QHDL_WORK"

echo "=== 1. vqk cost (invsqrt) ==="
/usr/bin/time -f "ELAPSED: %es" "$VQK" cost "$INVSQRT"

echo "=== 2. vqk verify invsqrt --shots-per-x 1 --threads 4 ==="
/usr/bin/time -f "ELAPSED: %es" "$VQK" verify invsqrt "$INVSQRT" --shots-per-x 1 --threads 4

echo "=== 3. vqk verify invsqrt --shots-per-x 64 --threads 4 (full 200.5M shots) ==="
/usr/bin/time -f "ELAPSED: %es" "$VQK" verify invsqrt "$INVSQRT" --shots-per-x 64 --threads 4

echo "=== 4. vqk profile (invsqrt) ==="
/usr/bin/time -f "ELAPSED: %es" "$VQK" profile "$INVSQRT" --inputs invsqrt --depth 2

echo "=== 5. vqk trace (invsqrt --set x=123) ==="
/usr/bin/time -f "ELAPSED: %es" "$VQK" trace "$INVSQRT" --set x=123

echo "=== 6. kickmix-engine verify invsqrt --shots-per-x 1 --threads 4 ==="
/usr/bin/time -f "ELAPSED: %es" "$KME" verify invsqrt "$INVSQRT" --shots-per-x 1 --threads 4 --timing

echo "=== 7. kickmix-engine verify invsqrt --shots-per-x 64 --threads 4 (full 200.5M shots) ==="
/usr/bin/time -f "ELAPSED: %es" "$KME" verify invsqrt "$INVSQRT" --shots-per-x 64 --threads 4 --timing

echo "=== 8. kickmix-engine verify dqi sample_submission (102,400 shots, 4 threads, cold then warm) ==="
/usr/bin/time -f "ELAPSED_COLD: %es" "$KME" verify dqi "$DQI_SAMPLE" --threads 4 --timing
/usr/bin/time -f "ELAPSED_WARM: %es" "$KME" verify dqi "$DQI_SAMPLE" --threads 4 --timing

echo "=== 9. qrom-plan --help ==="
"$INFRA/bin/qrom-plan" --help 2>&1 | head -n 20 || true

echo "=== 10. Santa binary selftests ==="
"$INFRA/bin/dual" selftest
"$INFRA/bin/chain" selftest
