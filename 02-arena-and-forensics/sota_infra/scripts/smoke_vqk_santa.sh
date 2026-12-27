#!/usr/bin/env bash
set -euo pipefail

INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"
VQK="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/build/clang-release/vqk"
INVSQRT="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/competitors/astra_max_sub40k_v2/circuits/invsqrt.kmb"

echo "=== 1. vqk cost (invsqrt) ==="
/usr/bin/time -f "ELAPSED_COST: %es" "$VQK" cost "$INVSQRT"

echo "=== 2. vqk verify invsqrt --shots-per-x 1 --threads 4 ==="
/usr/bin/time -f "ELAPSED_VERIFY_1: %es" "$VQK" verify invsqrt "$INVSQRT" --shots-per-x 1 --threads 4

echo "=== 3. vqk verify invsqrt --shots-per-x 64 --threads 4 (full 200.5M shots) ==="
/usr/bin/time -f "ELAPSED_VERIFY_64_T4: %es" "$VQK" verify invsqrt "$INVSQRT" --shots-per-x 64 --threads 4

echo "=== 4. vqk profile (invsqrt) ==="
/usr/bin/time -f "ELAPSED_PROFILE: %es" "$VQK" profile "$INVSQRT" --inputs invsqrt --depth 2

echo "=== 5. vqk trace (invsqrt --set x=123) ==="
/usr/bin/time -f "ELAPSED_TRACE: %es" "$VQK" trace "$INVSQRT" --set x=123

echo "=== 6. Santa C++ engine selftests ==="
"$INFRA/bin/dual" selftest
"$INFRA/bin/chain" selftest
