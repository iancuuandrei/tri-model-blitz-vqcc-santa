#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$B/.venv/bin/python"
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers"
export HOME="$PWD" XDG_CACHE_HOME="$PWD" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
verifier="$B/data/official/verifiers/dqi/verify_submission_dqi.py"
stem="${2:-dqi_hybrid_world_record}"
if [[ $1 == build || $1 == all ]]; then
    "$py" -u build.py --name "$stem" | tee "$stem.build.log"
fi
if [[ $1 == smoke || $1 == all ]]; then
    "$py" "$verifier" "$stem.kmb" --num-shots 2048 --max-workers 4 | tee "$stem.smoke.json"
fi
if [[ $1 == verify || $1 == all ]]; then
    sha256sum "$verifier" "$B/data/official/kickmix/kickmix.so" > "$stem.official.sha256"
    date -u +%FT%TZ > "$stem.times"
    "$py" "$verifier" "$stem.kmb" --max-workers 4 > "results_$stem.json"
    date -u +%FT%TZ >> "$stem.times"
    cat "results_$stem.json"
fi
if [[ $1 == test ]]; then
    "$py" -m unittest -v test_decoder
fi
