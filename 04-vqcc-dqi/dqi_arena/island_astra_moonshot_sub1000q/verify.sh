#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HOME="$PWD" XDG_CACHE_HOME="$PWD" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
p="${1:-dqi_moonshot_sub1000q}"
out="${2:-results_dqi_moonshot.json}"
times="${3:-verify.times}"
verifier="$B/data/official/verifiers/dqi/verify_submission_dqi.py"
sha256sum "$verifier" "$B/data/official/verifiers/dqi/dqi_reference_circuit.py" "$B/data/official/kickmix/kickmix.so" > official_sources.sha256
date -u +%FT%TZ > "$times"
"$B/.venv/bin/python" "$verifier" "$p.kmb" --max-workers 4 > "$out"
date -u +%FT%TZ >> "$times"
cat "$out"
