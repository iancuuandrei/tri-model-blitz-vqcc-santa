#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the official CLI using its normal 64 shots per address, without --seed.
set -euo pipefail
cd "$(dirname "$0")"
folder="$1"
verifier=../../data/official/verifiers/dfthcsos/verify.py
for salt in default 'fe76-source-xor-a' 'fe76-source-xor-b'; do
    args=()
    if [ "$salt" != default ]; then args+=(--salt "$salt"); fi
    echo "$salt" "$(date -u +%T)"
    bash run.sh python "$verifier" "$folder" "${args[@]}" > "${folder}.${salt}.json"
    grep -E '"status"|"score"|submission_sha256|angles_toffoli_per_pass|"error_[12]"' "${folder}.${salt}.json"
done
